"""Unity Catalog volume support for Label Studio on Databricks Apps.

Label Studio Community has no connector for UC Volumes (it is Enterprise-only), so this
module adds two things on top of the same Django process:

* ``/vol/<catalog>/<schema>/<volume>/<path>``: streams a file from a volume through the
  Files API using the app's service principal. Only logged-in Label Studio users can read it.
* ``/volumes``: a small page to pick a volume (and sub-folder) and import its images as
  tasks of a Label Studio project. Tasks store the ``/vol/...`` path, never the bytes.

The app's service principal needs READ_VOLUME on the volumes it should serve.
``IMAGES_VOLUME`` is the only permitted volume. Never browse the exchange volume.
"""
import json
import logging
import mimetypes
import os
import threading
from urllib.parse import quote

from django.contrib.auth.decorators import login_required
from django.http import Http404, HttpResponse, HttpResponseBadRequest, HttpResponseForbidden, JsonResponse, StreamingHttpResponse
from django.middleware.csrf import get_token
from django.views.decorators.http import require_POST

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp', '.tif', '.tiff')
MAX_FILES_PER_IMPORT = 5000

_client_lock = threading.Lock()
_client = None


def _w():
    global _client
    with _client_lock:
        if _client is None:
            from databricks.sdk import WorkspaceClient

            _client = WorkspaceClient()
        return _client


def _allowlist():
    return {os.environ['IMAGES_VOLUME']}


def _check_volume(catalog, schema, volume):
    for part in (catalog, schema, volume):
        if not part or '/' in part or part in ('.', '..'):
            raise Http404('Invalid volume')
    if f'{catalog}.{schema}.{volume}' not in _allowlist():
        raise PermissionError('Volume not allowed')


def _safe_rel(rel):
    if not isinstance(rel, str) or any(c in rel for c in '\\\x00%?#'):
        raise Http404('Invalid path')
    parts = [p for p in rel.split('/') if p not in ('', '.')]
    if any(p == '..' for p in parts):
        raise Http404('Invalid path')
    return '/'.join(parts)


def _chunks(stream, size=64 * 1024):
    try:
        while True:
            data = stream.read(size)
            if not data:
                break
            yield data
    finally:
        try:
            stream.close()
        except Exception:  # noqa: BLE001
            pass


def serve_file(request, path):
    if not request.user.is_authenticated:
        return HttpResponseForbidden('Login required')
    parts = path.split('/', 3)
    if len(parts) < 4 or not parts[3]:
        raise Http404('Expected /vol/<catalog>/<schema>/<volume>/<path>')
    catalog, schema, volume, rel = parts
    try:
        _check_volume(catalog, schema, volume)
    except PermissionError:
        return HttpResponseForbidden('Volume not allowed')
    rel = _safe_rel(rel)
    if not rel.lower().endswith(IMAGE_EXTENSIONS):
        raise Http404('Expected an image')
    full = f'/Volumes/{catalog}/{schema}/{volume}/{rel}'
    try:
        resp = _w().files.download(full)
    except Exception as exc:  # noqa: BLE001
        logger.warning('Volume download failed: %s', type(exc).__name__)
        raise Http404('File not found or not readable by the app') from exc
    content_type = mimetypes.guess_type(rel)[0] or resp.content_type or 'application/octet-stream'
    out = StreamingHttpResponse(_chunks(resp.contents), content_type=content_type)
    if resp.content_length is not None:
        out['Content-Length'] = str(resp.content_length)
    out['X-Content-Type-Options'] = 'nosniff'
    out['Cache-Control'] = 'private, max-age=3600'
    return out


def _list_images(base_dir, recursive):
    w = _w()
    images, stack = [], [base_dir]
    while stack and len(images) < MAX_FILES_PER_IMPORT:
        current = stack.pop()
        for entry in w.files.list_directory_contents(current):
            if entry.is_directory:
                if recursive:
                    stack.append(entry.path)
            elif entry.path.lower().endswith(IMAGE_EXTENSIONS):
                images.append(entry.path)
                if len(images) >= MAX_FILES_PER_IMPORT:
                    break
    return images


def default_folder():
    volume, _, subpath = os.environ.get('VOLUME_DEFAULT_PATH', '').partition('/')
    if not volume or volume not in _allowlist():
        return '', ''
    return volume, subpath


def check_default_folder():
    """Check the configured starting folder as the app, without creating any tasks."""
    volume, subpath = default_folder()
    if not volume:
        return
    try:
        _check_volume(*volume.split('.'))
        path = f"/Volumes/{volume.replace('.', '/')}/{_safe_rel(subpath)}"
        images = _list_images(path, recursive=False)
        if images:
            with _w().files.download(images[0]).contents as stream:
                if not stream.read(1):
                    raise ValueError('Empty image')
        print(f'UC importer: {len(images)} images in default folder, read check OK', flush=True)
    except Exception as exc:
        logger.warning('UC importer: default folder check failed (%s)', type(exc).__name__)


@login_required
def api_list_volumes(request):
    return JsonResponse({'volumes': sorted(_allowlist())})


def _import_projects(user):
    from projects.models import Project

    org = user.active_organization
    if not org or not org.has_permission(user):
        return Project.objects.none()
    return Project.objects.filter(organization=org).exclude(expert_instruction__startswith='<!-- samples:')


@login_required
@require_POST
def api_import(request):
    from rest_framework.test import APIClient
    from tasks.models import Task

    try:
        body = json.loads(request.body or '{}')
        catalog, schema, volume = body['volume'].split('.')
        project_id = int(body['project_id'])
    except Exception:  # noqa: BLE001
        return HttpResponseBadRequest('Expected {"volume": "catalog.schema.volume", "project_id": N}')
    try:
        _check_volume(catalog, schema, volume)
    except PermissionError:
        return HttpResponseForbidden('Volume not allowed')
    sub = _safe_rel(body.get('subpath', ''))
    recursive = bool(body.get('recursive', True))

    project = _import_projects(request.user).filter(id=project_id).first()
    if project is None:
        return JsonResponse({'error': 'Project not found'}, status=404)

    base = f'/Volumes/{catalog}/{schema}/{volume}' + (f'/{sub}' if sub else '')
    try:
        files = _list_images(base, recursive)
    except Exception as exc:  # noqa: BLE001
        logger.warning('Listing failed: %s', type(exc).__name__)
        return JsonResponse({'error': 'Revisa la carpeta y los permisos de lectura de la app.'}, status=400)

    prefix = f'/Volumes/{catalog}/{schema}/{volume}/'
    urls = ['/vol/' + f'{catalog}/{schema}/{volume}/' + quote(f[len(prefix):]) for f in files]

    existing = set()
    for data in Task.objects.filter(project=project).values_list('data', flat=True).iterator():
        if isinstance(data, dict):
            for value in data.values():
                if isinstance(value, str):
                    existing.add(value)
    new_urls = [u for u in urls if u not in existing]

    client = APIClient()
    client.force_authenticate(user=request.user)
    added = 0
    for i in range(0, len(new_urls), 500):
        batch = [{'data': {'image': u}} for u in new_urls[i : i + 500]]
        resp = client.post(f'/api/projects/{project.id}/import?commit_to_project=true', batch, format='json')
        if resp.status_code >= 300:
            logger.error('Import failed: %s %s', resp.status_code, getattr(resp, 'data', ''))
            return JsonResponse({'error': f'Label Studio rechazó la importación ({resp.status_code})', 'added': added}, status=502)
        added += len(batch)
    return JsonResponse({'found': len(urls), 'added': added, 'skipped': len(urls) - len(new_urls)})


api_import._dont_enforce_csrf_checks = False


PAGE = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Volúmenes de Unity Catalog</title>
<style>
body{font-family:Arial,Helvetica,sans-serif;max-width:720px;margin:40px auto;color:#0b2026}
h1{font-size:22px} label{display:block;margin-top:16px;font-weight:bold}
select,input{width:100%;padding:8px;margin-top:6px;box-sizing:border-box}
button{margin-top:20px;padding:10px 18px;background:#ff3621;color:#fff;border:0;border-radius:4px;cursor:pointer}
#msg{margin-top:20px;white-space:pre-wrap} a{color:#0b6e99}
</style></head><body>
<h1>Importar imágenes desde un volumen de Unity Catalog</h1>
<p>Para revisar predicciones de ejemplo, abre las <a href="/demos">demos de preetiquetado</a>.</p>
<p>Elige el volumen, la carpeta (opcional) y el proyecto. Se crea una tarea por imagen con la ruta
<code>/vol/...</code>; los archivos no se copian. <a id="back" href="/projects/">Volver a los proyectos</a></p>
<label>Volumen<select id="volume">__VOLUME__</select></label>
<label>Subcarpeta (opcional)<input id="subpath" value="__SUBPATH__" placeholder="ej. obra_1/camara_3"></label>
<label>Proyecto<select id="project">__PROJECTS__</select></label>
<label><input type="checkbox" id="recursive" checked style="width:auto"> Incluir subcarpetas</label>
<button id="go" disabled>Importar</button>
<div id="msg" role="status"></div>
<p><a id="open" hidden>Abrir proyecto para etiquetar →</a></p>
<script>
const csrf = "__CSRF__";
const msg = document.getElementById('msg');
const sel = document.getElementById('volume');
const sub = document.getElementById('subpath');
const project = document.getElementById('project');
const go = document.getElementById('go');
const openProject = document.getElementById('open');
const back = document.getElementById('back');
const preferred = sel.value;
const requested = new URLSearchParams(location.search).get('project_id');
if (requested) {
  project.value = requested;
  if (!project.value) msg.textContent = 'Proyecto no disponible. Selecciona otro proyecto.';
}
function updateForm() {
  go.disabled = !sel.value || !project.value;
  back.href = project.value ? `/projects/${project.value}/data/` : '/projects/';
  back.textContent = project.value ? 'Volver al proyecto' : 'Volver a los proyectos';
  openProject.hidden = true;
}
project.onchange = updateForm;
sel.onchange = () => {
  sub.value = sel.value === preferred ? sub.defaultValue : '';
  updateForm();
};
updateForm();
fetch('/volumes/api/list').then(r => r.json()).then(d => {
  if (d.error) throw new Error(d.error);
  if (!preferred) sel.replaceChildren(new Option('Selecciona un volumen', ''));
  for (const name of d.volumes) {
    if (name !== preferred) sel.add(new Option(name, name));
  }
  if (!preferred && !d.volumes.length) sel.options[0].text = 'No hay volúmenes disponibles';
}).catch(() => {
  if (!preferred) sel.options[0].text = 'No se pudieron cargar los volúmenes';
});
go.onclick = async () => {
  go.disabled = sel.disabled = sub.disabled = project.disabled = true;
  openProject.hidden = true;
  msg.textContent = 'Importando...';
  try {
    const r = await fetch('/volumes/api/import', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-CSRFToken': csrf},
      body: JSON.stringify({volume: sel.value, subpath: sub.value, project_id: project.value,
        recursive: document.getElementById('recursive').checked})});
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || 'No se pudo importar.');
    msg.textContent = `Encontradas: ${d.found}\\nNuevas importadas: ${d.added}\\nYa existentes: ${d.skipped}`;
    openProject.href = back.href;
    openProject.hidden = !d.found;
  } catch (error) {
    msg.textContent = 'Error: ' + error.message;
  } finally {
    sel.disabled = sub.disabled = project.disabled = false;
    go.disabled = !sel.value || !project.value;
  }
};
</script></body></html>"""


@login_required
def page(request):
    from html import escape

    projects = _import_projects(request.user).order_by('-id')
    options = ''.join(f'<option value="{p.id}">{escape(p.title)} (#{p.id})</option>' for p in projects)
    if not options:
        options = '<option value="">Crea primero un proyecto en Label Studio</option>'
    volume, subpath = default_folder()
    initial = f'<option>{escape(volume)}</option>' if volume else '<option value="">Cargando...</option>'
    html = PAGE.replace('__CSRF__', get_token(request)).replace('__VOLUME__', initial)
    html = html.replace('__SUBPATH__', escape(subpath)).replace('__PROJECTS__', options)
    return HttpResponse(html)
