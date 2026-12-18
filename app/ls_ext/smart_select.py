"""Run inference on one authorized UC image. Only Label Studio can save a review."""
import base64
import io
import json
import logging
import os
from uuid import uuid4

import numpy as np
from defusedxml.ElementTree import fromstring
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.http import require_POST
from label_studio_sdk.converter.brush import mask2rle
from PIL import Image
from tasks.models import Task

from ls_ext import demo_data as demo, volumes
from ls_ext.demo_data import DemoError, require

logger = logging.getLogger(__name__)
EPP = {'Persona', 'Casco', 'Sin casco', 'Chaleco', 'Sin chaleco'}
CONTROLS = {'obra_02', 'obra_03', 'obra_05'}


def targets(xml):
    """Use the project's real control names. Prefer an exact mask to its outline."""
    root = fromstring(xml)
    images = [i.get('name') for i in root.iter('Image') if i.get('value') == '$image']
    require(len(images) == 1 and images[0], 'Configura una imagen con value="$image" en Labeling Setup.')
    options = {}
    for tag in ('BrushLabels', 'PolygonLabels', 'RectangleLabels'):
        for node in root.iter(tag):
            if node.get('toName') != images[0] or not node.get('name'):
                continue
            for label in node.iter('Label'):
                value = label.get('value')
                if value and not value.startswith('$'):
                    options.setdefault(value, (tag.lower(), node.get('name'), images[0]))
    require(options, 'Smart Select necesita clases de cajas, polígonos o máscaras. No genera puntos clave.')
    return options


def encode(raw):
    return base64.b64encode(raw).decode('ascii')


def photo(url):
    raw = demo.download(demo.image_path(url))
    with Image.open(io.BytesIO(raw), formats=['JPEG', 'PNG']) as image:
        require(demo.valid_size(*image.size), 'Usa un JPG o PNG de hasta 16 megapíxeles.')
        require(image.getexif().get(274, 1) == 1, 'Normaliza la orientación de la imagen antes de etiquetar.')
        return encode(raw), image.size


def visual_prompt(label):
    concept = demo.CONCEPTS[label]
    path = f'{demo.WRITE_ROOT}/references/{concept}.json'
    try:
        # Only the two server-defined reference files can be read from the exchange volume.
        with volumes._w().files.download(path).contents as stream:
            ref = json.loads(stream.read(16384))
        data, (w, h) = photo(ref['image'])
        x1, y1, x2, y2 = ref['box']
        require(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h, 'Caja de referencia fuera de la imagen.')
    except Exception as exc:
        raise DemoError(f'Guarda una referencia válida de {label} en el proyecto Referencias.') from exc
    return dict(concept_id=concept, reference_b64=data, box_json=json.dumps(ref['box']))


def infer(model, endpoint, data, size, **fields):
    try:
        answer = volumes._w().serving_endpoints.query(
            name=endpoint, dataframe_records=[dict(image_b64=data, **fields)],
        )
        prediction, = answer.predictions
        payload = json.loads(prediction)
        objects = payload['objects']
        if (payload['width'], payload['height']) != size or not isinstance(objects, list):
            raise ValueError('Invalid result')
        return objects
    except Exception as exc:
        logger.warning('Smart Select: %s failed (%s)', model, type(exc).__name__)
        raise DemoError(f'{model} no respondió con predicciones válidas. Si estaba inactivo, vuelve a intentar. '
                        'Si persiste, revisa el endpoint y CAN_QUERY.') from exc


def region(obj, label, target, size):
    kind, control, image = target
    w, h = size
    score = obj['score']
    require(score is not None and demo.valid_score(score), 'Confianza no válida.')
    value = {kind: [label]}
    if kind == 'rectanglelabels':
        x, y, x2, y2 = obj['box']
        require(0 <= x < x2 <= w and 0 <= y < y2 <= h, 'Caja fuera de la imagen.')
        value.update(x=100*x/w, y=100*y/h, width=100*(x2-x)/w, height=100*(y2-y)/h, rotation=0)
    else:
        raw = base64.b64decode(obj['mask_b64'], validate=True)
        with Image.open(io.BytesIO(raw), formats=['PNG']) as mask:
            require(mask.mode in ('L', '1') and mask.size == size, 'Dimensiones de máscara no válidas.')
            pixels = (np.asarray(mask) > 0).astype(np.uint8) * 255
        require(pixels.any(), 'El modelo devolvió una máscara vacía.')
        if kind == 'brushlabels':
            value.update(format='rle', rle=mask2rle(pixels))
        else:
            import cv2

            contours, _ = cv2.findContours(pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            points = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.5, True)
            require(len(points) >= 3, 'El contorno es demasiado pequeño para formar un polígono.')
            value['points'] = [[100*int(x)/w, 100*int(y)/h] for x, y in points[:, 0]]
    result = dict(id=uuid4().hex[:10], from_name=control, to_name=image, type=kind, value=value,
                  original_width=w, original_height=h, image_rotation=0, score=score, origin='prediction')
    return dict(label=label, result=result, overlay=demo.preview(result) if kind == 'brushlabels' else None)


def predict(task, params):
    url = task.data['image']
    require(params.get('image') == url, 'La tarea cambió. Vuelve a abrirla.')
    path = demo.image_path(url)
    require(task.data.get('frame_id') not in CONTROLS and
            path not in {f'/Volumes/{demo.VOLUME}/epp/{key}.jpg' for key in CONTROLS},
            'Control de evaluación. Etiqueta esta imagen manualmente.')
    options = targets(task.project.label_config)
    epp, yoloe, sam = (os.environ.get(f'{name}_ENDPOINT') for name in ('EPP', 'YOLOE', 'SAM'))
    classes = [label for label in options if label in EPP and options[label][0] == 'rectanglelabels']
    concepts = [label for label in options if label in demo.CONCEPTS]
    point = params.get('point')
    response = {'regions': [], 'models': [], 'labels': list(options) if sam else [], 'warnings': []}
    if point is not None:
        label = params.get('label')
        require(sam and label in options, 'Selecciona una clase disponible para SAM 2.')
        require(isinstance(point, list) and len(point) == 2 and all(type(v) is int for v in point),
                'Elige un punto de la imagen.')
        data, size = photo(url)
        require(all(0 <= pos < limit for pos, limit in zip(point, size)), 'Punto fuera de la imagen.')
        objects = infer('SAM 2', sam, data, size, prompt_json=json.dumps({'point': point}))
        response['models'].append('SAM 2')
        if objects:
            obj = max(objects, key=lambda o: o['score'])
            response['regions'].append(region(obj, label, options[label], size))
        return response

    if not ((epp and classes) or (yoloe and concepts)):
        require(sam, 'No hay modelos compatibles. Configura un endpoint de detección o SAM 2.')
        return response
    data, size = photo(url)
    if epp and classes:
        response['models'].append('YOLO · EPP')
        for obj in infer('YOLO', epp, data, size):
            label = obj['label']
            if label in classes:
                response['regions'].append(region(obj, label, options[label], size))
    if yoloe:
        for label in concepts:
            try:
                prompt = visual_prompt(label)
            except DemoError as exc:
                response['warnings'].append(str(exc))
                if label != 'Bobina':
                    continue
                prompt = dict(concept_id='steel coil', reference_b64='', box_json='[]')
            objects = infer('YOLOE', yoloe, data, size, **prompt)
            response['models'].append('YOLOE · ' + label)
            for obj in objects:
                require(obj['label'] == label, 'La clase recibida no corresponde al ejemplo visual.')
                response['regions'].append(region(obj, label, options[label], size))
    return response


@login_required
@require_POST
def smart_select(request, task_id):
    org = request.user.active_organization
    if not org or not org.has_permission(request.user):
        return JsonResponse({'error': 'Sin acceso a la organización.'}, status=403)
    task = get_object_or_404(Task.objects.select_related('project'), pk=task_id, project__organization=org)
    if not task.has_permission(request.user):
        return JsonResponse({'error': 'Sin acceso a la tarea.'}, status=403)
    try:
        params = json.loads(request.body)
        require(isinstance(params, dict), 'Solicitud incorrecta.')
        return JsonResponse(predict(task, params))
    except DemoError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    except (KeyError, ValueError, TypeError, IndexError, OSError, OverflowError, Image.DecompressionBombError):
        return JsonResponse({'error': 'Revisa el formato de la imagen y de la respuesta del modelo.'}, status=400)


# Label Studio Community's middleware otherwise exempts extension views from CSRF.
smart_select._dont_enforce_csrf_checks = False
