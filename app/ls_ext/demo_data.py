"""Fixed contracts for the sample batches, exchange files and SAM endpoint."""
import base64
import io
import json
import os
from functools import lru_cache
from time import perf_counter
from urllib.parse import quote, unquote
from uuid import uuid4

import numpy as np
from label_studio_sdk.converter.brush import decode_rle, mask2rle
from label_studio_sdk.label_interface import LabelInterface
from PIL import Image, ImageDraw

from ls_ext import volumes

VOLUME = os.environ['IMAGES_VOLUME'].replace('.', '/')
IMAGE_PREFIX = f'/vol/{VOLUME}/'
READ_ROOT = f'/Volumes/{VOLUME}/samples'
WRITE_ROOT = '/Volumes/' + os.environ['EXCHANGE_VOLUME'].replace('.', '/') + '/samples'
SAM_ENDPOINT = os.environ.get('SAM_ENDPOINT', '')
SAM_VERSION = 'SAM 2 · clic'
CONCEPTS = {'Bobina': 'bobina_acero_v1', 'Cuña': 'cuna_rueda_v1'}
TITLES = {
    'epp': 'Equipo de protección personal',
    'pose': 'Puntos clave del brazo',
    'bobinas': 'Bobinas de acero',
    'cunas': 'Cuñas de rueda',
    'sam': 'Corrección con SAM 2',
    'referencias': 'Referencias visuales',
}


class DemoError(Exception):
    """Safe for display; never include upstream exceptions or raw payloads."""


def require(condition, message):
    if not condition:
        raise DemoError(message)


def label_config(slug):
    controls = {
        'epp': ['RectangleLabels'], 'pose': ['KeyPointLabels'], 'referencias': ['RectangleLabels'],
    }.get(slug, ['BrushLabels', 'PolygonLabels'])
    labels = {
        'epp': ['Persona', 'Casco', 'Sin casco', 'Chaleco', 'Sin chaleco'],
        'pose': ['Hombro', 'Codo', 'Muñeca'],
        'bobinas': ['Bobina'], 'cunas': ['Cuña'],
    }.get(slug, list(CONCEPTS))
    colors = ['#0072B2', '#009E73', '#D55E00', '#8B5CF6', '#BC2855']
    options = ''.join(f'<Label value="{name}" background="{color}"/>' for name, color in zip(labels, colors))
    xml = '<View><Header value="$reason"/>'
    for tag in controls:
        name = 'polygon' if tag == 'PolygonLabels' else 'label'
        xml += f'<{tag} name="{name}" toName="image">{options}</{tag}>'
    if slug == 'cunas':
        xml += ('<Choices name="estado" toName="image" choice="single" required="true">'
                '<Choice value="Cuña visible"/><Choice value="Ausencia confirmada"/>'
                '<Choice value="Vista inconclusa"/></Choices>')
    return xml + '<Image name="image" value="$image" zoom="true"/></View>'


@lru_cache(maxsize=len(TITLES))
def interface(slug):
    return LabelInterface(config=label_config(slug))


def image_path(url):
    require(isinstance(url, str) and url.startswith(IMAGE_PREFIX), 'Imagen fuera del volumen de la demo.')
    rel = unquote(url[len(IMAGE_PREFIX):])
    require(rel.lower().endswith(volumes.IMAGE_EXTENSIONS)
            and not any(c in rel for c in '\\?#%\x00')
            and all(s not in ('', '.', '..') for s in rel.split('/')), 'Ruta de imagen no válida.')
    return f'/Volumes/{VOLUME}/{rel}'


def download(path):
    try:
        volumes._check_volume(*VOLUME.split('/'))
        with volumes._w().files.download(path).contents as stream:
            return stream.read()
    except Exception as exc:
        raise DemoError(f'No pude leer {path}. Revisa el archivo y los permisos de lectura.') from exc


def upload(relative, value):
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    path = f'{WRITE_ROOT}/{relative}.json'
    try:
        files = volumes._w().files
        files.create_directory(path.rsplit('/', 1)[0])
        files.upload(path, io.BytesIO(payload), overwrite=True)
    except Exception as exc:
        raise DemoError('No pude guardar el JSON. Revisa los permisos del volumen de intercambio.') from exc
    return path


def valid_score(score):
    return score is None or (type(score) in (int, float) and 0 <= score <= 1)


def valid_size(width, height):
    return type(width) is int and type(height) is int and width > 0 and height > 0 and width * height <= 16_000_000


def validate_data(data):
    require(isinstance(data['frame_id'], (str, int)) and isinstance(data['reason'], str)
            and valid_score(data['score']), 'Revisa frame_id, reason y score en los datos de la imagen.')
    return image_path(data['image'])


def validate_result(slug, result, *, human=False, decode=True):
    require(interface(slug).validate_annotation({'result': result}), 'Las regiones no cumplen el XML del proyecto.')
    for region in result:
        kind, value = region['type'], region['value']
        require(valid_score(region.get('score')), 'Confianza de objeto no válida.')
        if kind == 'choices':
            require(human and slug == 'cunas', 'Solo un analista puede confirmar el estado de la cuña.')
            continue
        require(kind in ('rectanglelabels', 'keypointlabels', 'brushlabels', 'polygonlabels')
                and len(value.get(kind, [])) == 1, 'Región sin una clase válida.')
        if kind == 'brushlabels':
            w, h = region.get('original_width'), region.get('original_height')
            rle = value.get('rle')
            require(valid_size(w, h) and value.get('format') == 'rle' and isinstance(rle, list)
                    and len(rle) >= 7 and int.from_bytes(bytes(rle[:4]), 'big') == w * h * 4,
                    'La máscara no coincide con las dimensiones originales.')
            if decode:
                decode_rle(bytes(rle))  # Reject truncated streams before persisting or exporting.
        elif kind == 'rectanglelabels':
            x, y, w, h = (value[k] for k in ('x', 'y', 'width', 'height'))
            require(0 <= x < 100 and 0 <= y < 100 and w > 0 and h > 0
                    and x + w <= 100.001 and y + h <= 100.001, 'Caja fuera de la imagen.')
        else:
            points = value['points'] if kind == 'polygonlabels' else [(value['x'], value['y'])]
            require(len(points) >= (3 if kind == 'polygonlabels' else 1)
                    and all(0 <= x <= 100 and 0 <= y <= 100 for x, y in points), 'Puntos no válidos.')
    if slug == 'cunas' and human:
        states = [r['value']['choices'] for r in result if r['type'] == 'choices']
        require(len(states) == 1 and (states[0] == ['Cuña visible']) == (len(result) > 1),
                'Revisa el estado y las regiones de la cuña antes de exportar.')


def validate_prediction(slug, pred):
    version = pred['model_version']
    require(isinstance(version, str) and version.strip() and valid_score(pred['score']),
            'La predicción necesita una versión y una confianza válida.')
    validate_result(slug, pred['result'])


def read_batch(slug):
    raw = download(f'{READ_ROOT}/batches/{slug}.json')
    try:
        rows = json.loads(raw)
        require(isinstance(rows, list) and rows, 'El lote debe ser una lista de tareas no vacía.')
        seen = {}
        for i, row in enumerate(rows, 1):
            data, predictions = row['data'], row['predictions']
            data['image'] = '/vol/' + quote(validate_data(data).removeprefix('/Volumes/'))
            require(isinstance(predictions, list), f'Predicciones incorrectas en la fila {i}.')
            for pred in predictions:
                validate_prediction(slug, pred)
                require(pred['model_version'] != SAM_VERSION, 'La versión de SAM interactivo está reservada.')
                key = data['image'], pred['model_version']
                require(seen.setdefault(key, pred) == pred,
                        f'Hay predicciones distintas para la misma imagen y versión en la fila {i}. '
                        'Incluye la referencia o variante en model_version.')
        return rows
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        raise DemoError(f'El lote {slug}.json no cumple el formato de Label Studio.') from exc


def reference(data, result):
    validate_result('referencias', result, human=True)
    require(len(result) == 1, 'Guarda una sola caja alrededor del objeto de referencia.')
    region, box = result[0], result[0]['value']
    w, h = region.get('original_width'), region.get('original_height')
    require(valid_size(w, h) and not box.get('rotation') and not region.get('image_rotation'),
            'La caja necesita dimensiones originales y debe estar sin rotar.')
    validate_data(data)
    x, y = box['x'], box['y']
    pixels = [round(x*w/100), round(y*h/100), round((x+box['width'])*w/100), round((y+box['height'])*h/100)]
    require(0 <= pixels[0] < pixels[2] <= w and 0 <= pixels[1] < pixels[3] <= h, 'Caja de referencia vacía.')
    return CONCEPTS[box['rectanglelabels'][0]], {'image': data['image'], 'box': pixels}


def preview(region):
    """Render just the selected region as a transparent overlay, including holes."""
    w, h = region['original_width'], region['original_height']
    require(valid_size(w, h), 'Dimensiones de máscara no válidas.')
    if region['type'] == 'brushlabels':
        mask = Image.fromarray(decode_rle(region['value']['rle']).reshape(h, w, 4)[:, :, 3])
    else:
        mask = Image.new('L', (w, h))
        points = [(x*w/100, y*h/100) for x, y in region['value']['points']]
        ImageDraw.Draw(mask).polygon(points, fill=255)
    overlay = Image.new('RGB', (w, h), '#00DBBF')
    overlay.putalpha(mask)
    buf = io.BytesIO()
    overlay.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


def segment(url, point, label):
    require(label in CONCEPTS, 'Selecciona Bobina o Cuña.')
    image = download(image_path(url))
    with Image.open(io.BytesIO(image)) as original:
        w, h = original.size
    require(valid_size(w, h) and 0 <= point[0] < w and 0 <= point[1] < h, 'Punto fuera de la imagen.')
    record = {'image_b64': base64.b64encode(image).decode(), 'prompt_json': json.dumps({'point': point})}
    start = perf_counter()
    try:
        answer = volumes._w().serving_endpoints.query(name=SAM_ENDPOINT, dataframe_records=[record])
    except Exception as exc:
        raise DemoError('No pude consultar SAM 2. Revisa el endpoint y el permiso de consulta.') from exc
    elapsed = round((perf_counter() - start) * 1000)
    objects = json.loads(answer.predictions[0])['objects']
    require(objects, 'SAM no encontró un objeto. Prueba con otro punto.')
    obj = max(objects, key=lambda item: item['score'])
    require(valid_score(obj['score']) and obj['score'] is not None, 'Confianza de SAM no válida.')
    with Image.open(io.BytesIO(base64.b64decode(obj['mask_b64'], validate=True))) as png:
        require(png.format == 'PNG' and png.size == (w, h) and png.mode in ('L', '1'),
                'SAM debe devolver un PNG gris del tamaño de la imagen.')
        binary = (np.asarray(png) > 0).astype(np.uint8) * 255
        require(binary.any(), 'SAM devolvió una máscara vacía. Prueba con otro punto.')
    return {
        'id': uuid4().hex[:10], 'from_name': 'label', 'to_name': 'image', 'type': 'brushlabels',
        'original_width': w, 'original_height': h, 'image_rotation': 0, 'score': obj['score'],
        'value': {'format': 'rle', 'rle': mask2rle(binary), 'brushlabels': [label]},
    }, elapsed
