"""Label Studio Community views. All project selection is server-side."""
from functools import wraps

from data_export.serializers import BaseExportDataSerializer
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.core.signing import Signer
from django.db import transaction
from django.db.models import Prefetch
from django.http import Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_http_methods, require_POST
from organizations.models import Organization
from projects.models import Project
from tasks.models import Annotation, Prediction, Task

from ls_ext import demo_data as demo


def demo_view(view):
    @login_required
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        org = request.user.active_organization
        if not org or not org.has_permission(request.user):
            raise PermissionDenied
        if kwargs.get('slug', 'epp') not in demo.TITLES:
            raise Http404
        try:
            return view(request, *args, **kwargs)
        except demo.DemoError as exc:
            message = str(exc)
        except (Task.MultipleObjectsReturned, Prediction.MultipleObjectsReturned):
            message = 'Hay imágenes o versiones repetidas en Label Studio. Revisa el proyecto antes de continuar.'
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, OSError):
            message = 'Revisa el formato de los datos, las regiones y las dimensiones de la imagen.'
        return render(request, 'demos.html', {'error': message}, status=400)

    # Label Studio 1.23.2's DisableCSRF middleware otherwise exempts every view.
    wrapped._dont_enforce_csrf_checks = False
    return wrapped


def marker(project, slug):
    # Bind ownership to this exact project, even if someone copies the title and XML.
    signature = Signer(salt='ls_ext.samples').signature(f'{project.organization_id}:{project.pk}:{slug}')
    return f'<!-- samples:{slug}:{signature} -->'


def get_project(user, slug, *, create=False, lock=False):
    org = user.active_organization
    title = f'Demo · {demo.TITLES[slug]}'
    projects = Project.objects.filter(organization=org, title=title)
    if create:
        # Serialize first import too: Community doesn't enforce unique titles.
        Organization.objects.select_for_update().get(pk=org.pk)
    if create or lock:
        projects = projects.select_for_update()
    try:
        project = projects.get()
    except Project.MultipleObjectsReturned as exc:
        raise demo.DemoError('Hay dos proyectos con el mismo nombre. Revisa los proyectos de la demo.') from exc
    except Project.DoesNotExist:
        if not create:
            return None
        config = demo.label_config(slug)
        Project.validate_label_config(config)
        project = Project.objects.create(
            organization=org, title=title, label_config=config, created_by=user, is_published=True,
            show_collab_predictions=True, enable_empty_annotation=slug != 'referencias',
        )
        project.expert_instruction = marker(project, slug)
        project.save(update_fields=['expert_instruction'], recalc=False)
        project.add_collaborator(user)
    demo.require(project.expert_instruction == marker(project, slug) and project.label_config == demo.label_config(slug),
                 'Este proyecto no pertenece a la demo o cambió su configuración. No lo modifiqué.')
    return project


def tasks(project, slug):
    if not project:
        raise Http404
    return Task.objects.filter(project=project, meta__lote_samples=slug)


def reviewed(project):
    return Annotation.objects.filter(
        project=project, completed_by__isnull=False, was_cancelled=False, result__isnull=False,
    ).order_by('pk')


def with_results(project, slug):
    return tasks(project, slug).prefetch_related(
        Prefetch('annotations', queryset=reviewed(project)),
        Prefetch('predictions', queryset=Prediction.objects.filter(project=project).order_by('pk')),
    ).order_by('pk')


def activate(project, version):
    if project.model_version != version or not project.show_collab_predictions:
        project.model_version = version
        project.show_collab_predictions = True
        project.save(update_fields=['model_version', 'show_collab_predictions'], recalc=False)


def sync_prediction(task, version, result, score):
    pred, created = Prediction.objects.get_or_create(
        project=task.project, task=task, model_version=version, defaults={'result': result, 'score': score},
    )
    if not created and (pred.result != result or pred.score != score):
        pred.result, pred.score = result, score
        pred.save(update_fields=['result', 'score', 'updated_at'])
        return True
    return created


def refresh_columns(project):
    # In 1.23.2 each Prediction.save() saves the task twice. Its signals can
    # increment a cached ProjectSummary twice. Recount only the input columns.
    summary = project.summary
    summary.all_data_columns = {}
    summary.common_data_columns = []
    summary.update_data_columns(project.tasks.only('data'))


@transaction.atomic
def sync_batch(user, slug, rows):
    project = get_project(user, slug, create=True)
    added = changed = 0
    data_changed = False
    first = None
    for row in rows:
        data = row['data']
        task, created = tasks(project, slug).get_or_create(
            data__image=data['image'], defaults={'project': project, 'data': data, 'meta': {'lote_samples': slug}},
        )
        added += created
        if not created and task.data != data:
            task.data = data
            task.save(update_fields=['data', 'updated_at'])
            data_changed = True
        for pred in row['predictions']:
            first = first or pred['model_version']
            changed += sync_prediction(task, pred['model_version'], pred['result'], pred['score'])
    if first and not project.model_version:
        activate(project, first)
    if added or changed or data_changed:
        refresh_columns(project)
    return f'Imágenes nuevas: {added}. Predicciones nuevas o actualizadas: {changed}.'


def describe(region):
    value = region['value']
    labels = value.get(region['type'], [])
    score = region.get('score')
    return ', '.join(labels) + (f' {score:.0%}' if score is not None else '')


@demo_view
@require_GET
def page(request, slug='epp'):
    project = get_project(request.user, slug)
    rows, versions = [], set()
    for task in with_results(project, slug) if project else []:
        demo.validate_data(task.data)
        predictions = []
        for pred in task.predictions.all():
            versions.add(pred.model_version)
            predictions.append({'version': pred.model_version, 'objects': [describe(r) for r in pred.result]})
        annotations = task.annotations.all()
        rows.append({
            'task': task, 'predictions': predictions, 'reviews': len(annotations),
            'mine': [a for a in annotations if a.completed_by_id == request.user.pk],
        })
    # Unreviewed predictions first, lowest confidence first; unscored controls after them; reviewed last.
    rows.sort(key=lambda row: (bool(row['reviews']), row['task'].data['score'] is None,
                               row['task'].data['score'] or 0))
    return render(request, 'demos.html', {
        'slug': slug, 'title': demo.TITLES[slug], 'project': project, 'rows': rows,
        'sam_enabled': bool(demo.SAM_ENDPOINT),
        'versions': sorted(versions), 'reviewed': sum(bool(row['reviews']) for row in rows),
    })


@demo_view
@require_POST
def import_batch(request, slug):
    rows = demo.read_batch(slug)
    messages.success(request, sync_batch(request.user, slug, rows))
    return redirect('demo-page', slug=slug)


@demo_view
@require_POST
@transaction.atomic
def select_model(request, slug):
    project = get_project(request.user, slug, lock=True)
    version = request.POST.get('version')
    if not tasks(project, slug).filter(predictions__project=project, predictions__model_version=version).exists():
        raise Http404
    activate(project, version)
    messages.success(request, f'Predicción activa para el proyecto: {version}. Vuelve a abrir la imagen en Label Studio.')
    return redirect('demo-page', slug=slug)


@demo_view
@require_POST
def use_reference(request, annotation_id):
    project = get_project(request.user, 'referencias')
    annotation = get_object_or_404(
        reviewed(project), pk=annotation_id, completed_by=request.user, task__in=tasks(project, 'referencias'),
    )
    concept, value = demo.reference(annotation.task.data, annotation.result)
    demo.upload(f'references/{concept}', value)
    messages.success(request, f'Guardé {concept}.json con la caja {value["box"]} en píxeles. Ejecuta el lote por separado.')
    return redirect('demo-page', slug='referencias')


@demo_view
@require_POST
def export(request, slug):
    if slug == 'referencias':
        raise Http404
    project = get_project(request.user, slug)
    selected = [task for task in with_results(project, slug) if task.annotations.all()]
    demo.require(selected, 'Guarda al menos una anotación en Label Studio antes de exportar.')
    output = BaseExportDataSerializer(selected, many=True, expand=['predictions'], omit=['drafts']).data
    for row in output:
        demo.validate_data(row['data'])
        for annotation in row['annotations']:
            demo.validate_result(slug, annotation['result'], human=True)
        for prediction in row['predictions']:
            demo.validate_prediction(slug, prediction)
    demo.upload(f'exports/{slug}', output)
    messages.success(request, f'Guardé {len(output)} imágenes revisadas en exports/{slug}.json.')
    return redirect('demo-page', slug=slug)


def sam_state(user, task_id, *, lock=False):
    project = get_project(user, 'sam', lock=lock)
    task = get_object_or_404(tasks(project, 'sam'), pk=task_id)
    demo.validate_data(task.data)
    predictions = task.predictions.filter(project=project).order_by('pk')
    source = predictions.filter(model_version=project.model_version).first() or predictions.first()
    result = source.result if source else []
    demo.validate_result('sam', result, decode=False)
    revision = f'{source.pk}:{source.updated_at.isoformat()}' if source else 'sin-prediccion'
    return task, source, result, revision


@demo_view
@require_http_methods(['GET', 'POST'])
def sam(request, task_id):
    if not demo.SAM_ENDPOINT:
        raise Http404
    task, source, result, revision = sam_state(request.user, task_id)
    params = request.POST if request.method == 'POST' else request.GET
    index = int(params.get('region', 0 if result else -1))
    demo.require(-1 <= index < len(result), 'Elige una región disponible.')
    if request.method == 'GET':
        selected = result[index] if index >= 0 else None
        return render(request, 'demo_sam.html', {
            'task': task, 'source': source, 'revision': revision, 'index': index, 'slug': 'sam',
            'regions': [describe(r) for r in result], 'labels': demo.CONCEPTS,
            'overlay': demo.preview(selected) if selected else None,
            'label': selected['value'][selected['type']][0] if selected else None,
        })
    demo.require(params['revision'] == revision, 'Cambió la predicción. Vuelve a abrir la imagen.')
    point = [int(params['x']), int(params['y'])]
    region, elapsed = demo.segment(task.data['image'], point, params['label'])
    # Do not hold a database lock while waiting for Model Serving.
    with transaction.atomic():
        current, _, regions, latest = sam_state(request.user, task_id, lock=True)
        demo.require(latest == revision and current.data == task.data, 'La imagen cambió. Repite el clic.')
        if index == -1:
            index = len(regions)
            regions.append(region)
        else:
            region['id'] = regions[index].get('id') or region['id']
            regions[index] = region
        sync_prediction(current, demo.SAM_VERSION, regions, region['score'])
        activate(current.project, demo.SAM_VERSION)
        refresh_columns(current.project)
    messages.success(request, f'SAM 2 respondió en {elapsed} ms. Abre la predicción en Label Studio para validarla.')
    return redirect(f'/demos/sam/{task_id}?region={index}')
