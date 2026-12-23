"""Run with python -B tests/check_demos.py. No Databricks credentials, network or persistent DB."""
import base64
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from time import time
from types import SimpleNamespace
from unittest.mock import patch

from django.conf import settings
from django.core.management.utils import get_random_secret_key
from django.test import Client, TestCase
from PIL import Image
from smart_checks import SmartChecks


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT)]


def setup(directory):
    os.environ.update(
        DJANGO_SETTINGS_MODULE='label_studio.core.settings.label_studio',
        LABEL_STUDIO_BASE_DATA_DIR=directory, LABEL_STUDIO_DATABASE_NAME=':memory:',
        LABEL_STUDIO_DJANGO_DB='sqlite', LABEL_STUDIO_SENTRY_DSN='', LABEL_STUDIO_COLLECT_ANALYTICS='false',
        LABEL_STUDIO_LOG_LEVEL='ERROR', SECRET_KEY=get_random_secret_key(), VOLUME_DEFAULT_PATH='',
        LABEL_STUDIO_LATEST_VERSION_CHECK='false',
        IMAGES_VOLUME='demo.default.demo_images', EXCHANGE_VOLUME='demo.default.demo_exchange',
        SAM_ENDPOINT='demo-sam',
    )
    from label_studio import server
    from ls_ext import patches
    patches.patch_server_setup()
    server._setup_env()
    from django.core.management import call_command
    from django.db import connection
    assert connection.vendor == 'sqlite' and connection.settings_dict['NAME'] == ':memory:'
    logging.getLogger('django.request').setLevel(logging.ERROR)
    logging.getLogger('django.security.csrf').setLevel(logging.ERROR)
    call_command('migrate', interactive=False, verbosity=0)


if __name__ == '__main__':
    sandbox = tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='.demo-check-')
    patch('socket.socket.connect', side_effect=AssertionError('Offline test')).start()
    setup(sandbox.name)

    from organizations.models import Organization
    from projects.models import Project
    from tasks.models import Annotation, Task
    from users.models import User
    from ls_ext import demo_data as demo, demos


def png(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def region(kind, label, **geometry):
    return {
        'id': 'testRegion', 'type': kind, 'from_name': 'polygon' if kind == 'polygonlabels' else 'label',
        'to_name': 'image', 'original_width': 100, 'original_height': 80, 'image_rotation': 0, 'score': .88,
        'value': {kind: [label], **geometry},
    }


def box(label='Casco'):
    return region('rectanglelabels', label, x=10, y=25, width=50, height=25, rotation=0)


def batch(slug, results):
    return [{
        'data': {'image': demo.IMAGE_PREFIX + f'samples/{slug}/1.png', 'frame_id': 'uno',
                 'reason': 'Revisar objeto', 'score': .55},
        'predictions': [{'model_version': 'modelo-v1', 'score': .8, 'result': results}] if results else [],
    }]


class DemoChecks(SmartChecks, TestCase):
    def login(self, user):
        self.client.force_login(user, backend='django.contrib.auth.backends.ModelBackend')
        session = self.client.session
        session['last_login'] = time()  # Label Studio's session timeout middleware requires this.
        session.save()
        self.client.cookies[settings.SESSION_COOKIE_NAME] = session.session_key

    def setUp(self):
        self.user = User.objects.create_user('analista@example.test')
        self.org = Organization.create_organization(created_by=self.user)
        self.user.active_organization = self.org
        self.user.save()
        self.client = Client(enforce_csrf_checks=True)
        self.login(self.user)
        response = self.client.get('/demos')
        self.assertContains(response, 'Abrir lote preetiquetado', msg_prefix=str(response.get('Location')))
        self.files = {}
        client = patch('ls_ext.volumes._w')
        self.addCleanup(client.stop)
        self.workspace = client.start().return_value
        self.workspace.files.download.side_effect = lambda path: SimpleNamespace(contents=io.BytesIO(self.files[path]))
        self.workspace.files.upload.side_effect = lambda path, data, overwrite: self.files.update({path: data.read()})

    def post(self, path, status=302, **data):
        data['csrfmiddlewaretoken'] = self.client.cookies['csrftoken'].value
        response = self.client.post(path, data)
        self.assertEqual(response.status_code, status, response.content.decode()[-500:])
        return response

    def load(self, slug, rows):
        self.files[f'{demo.READ_ROOT}/batches/{slug}.json'] = json.dumps(rows).encode()
        self.post(f'/demos/{slug}/importar')
        project = demos.get_project(self.user, slug)
        self.assertContains(self.client.get(f'/demos/{slug}'), 'Revisar en Label Studio')
        return project.tasks.get()

    def annotate(self, task, result, user=None, cancelled=False):
        return Annotation.objects.create(task=task, project=task.project, result=result, completed_by=user or self.user,
                                         was_cancelled=cancelled)

    def test_import_volume_and_read_only_images(self):
        project = Project.objects.create(
            organization=self.org, created_by=self.user, title='Fotos', is_published=True,
            label_config='<View><Image name="image" value="$image"/></View>',
        )
        project.add_collaborator(self.user)
        root = '/Volumes/' + demo.VOLUME + '/fotos'
        self.workspace.files.list_directory_contents.return_value = [
            SimpleNamespace(path=root + '/' + name, is_directory=False)
            for name in ['obra 1.jpg', 'datos.json', 'modelo.pt']
        ]
        params = {'volume': os.environ['IMAGES_VOLUME'], 'project_id': project.pk, 'subpath': 'fotos'}
        for added in [1, 0]:
            response = self.client.post('/volumes/api/import', params, content_type='application/json',
                                        HTTP_X_CSRFTOKEN=self.client.cookies['csrftoken'].value)
            self.assertEqual(response.status_code, 200, response.content[:500])
            self.assertEqual(response.json(), {'found': 1, 'added': added, 'skipped': 1 - added})
        url = project.tasks.get().data['image']
        self.assertEqual(url, demo.IMAGE_PREFIX + 'fotos/obra%201.jpg')
        self.assertEqual(Client().get(url).status_code, 403)
        self.assertEqual(self.client.get(demo.IMAGE_PREFIX + 'modelo.pt').status_code, 404)
        self.assertEqual(self.client.get(demo.IMAGE_PREFIX + '../foto.jpg').status_code, 404)
        self.workspace.files.download.assert_not_called()
        self.workspace.files.download.side_effect = None
        self.workspace.files.download.return_value = SimpleNamespace(contents=io.BytesIO(b'jpg'), content_length=3)
        self.assertEqual(b''.join(self.client.get(url).streaming_content), b'jpg')
        self.workspace.files.download.assert_called_once_with(root + '/obra 1.jpg')

    def test_seed_in_empty_organization(self):
        from samples.seed import _prepare, BATCHES
        from tasks.models import Prediction

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _prepare(root, os.environ['IMAGES_VOLUME'])
            for file in (root / 'images/samples/batches').glob('*.json'):
                self.files[f'{demo.READ_ROOT}/batches/{file.name}'] = file.read_bytes()
            for _ in range(2):
                for slug in BATCHES:
                    self.post(f'/demos/{slug}/importar')
                self.assertEqual(Project.objects.count(), 6)
                self.assertEqual(Task.objects.count(), 37)
                self.assertEqual(Prediction.objects.count(), 43)
            for task in Task.objects.all():
                self.assertTrue((root / 'images' / task.data['image'].removeprefix(demo.IMAGE_PREFIX)).is_file())

    def test_without_live_model(self):
        task = self.load('sam', batch('sam', []))
        with patch.object(demo, 'SAM_ENDPOINT', ''):
            self.assertNotContains(self.client.get('/demos/sam'), 'Corregir con SAM')
            self.post(f'/demos/sam/{task.pk}', 404)
            self.workspace.serving_endpoints.query.assert_not_called()

    def test_queue_order(self):
        rows = []
        for name, score in (('control', None), ('alta', .9), ('baja', .4), ('revisada', .1)):
            row, = batch('epp', [box()])
            row['data'].update(image=demo.IMAGE_PREFIX + f'samples/epp/{name}.png', frame_id=name, score=score)
            if score is None:
                row['predictions'] = []
            rows.append(row)
        self.files[f'{demo.READ_ROOT}/batches/epp.json'] = json.dumps(rows).encode()
        self.post('/demos/epp/importar')
        project = demos.get_project(self.user, 'epp')
        self.annotate(project.tasks.get(data__frame_id='revisada'), [box()])
        order = [row['task'].data['frame_id'] for row in self.client.get('/demos/epp').context['rows']]
        self.assertEqual(order, ['baja', 'alta', 'control', 'revisada'])

    def test_import_reimport_review_export(self):
        rows = batch('epp', [box()])
        rows[0]['predictions'].append({'model_version': 'comparación', 'score': 0, 'result': []})
        task = self.load('epp', rows)
        self.assertEqual(task.total_predictions, 2)
        self.assertEqual(task.get_predictions_for_prelabeling().get().model_version, 'modelo-v1')
        self.post('/demos/epp/exportar', 400)
        self.annotate(task, [box('Sin casco')])
        self.annotate(task, [], cancelled=True)
        other = User.objects.create_user('segundo@example.test', active_organization=self.org)
        self.org.add_user(other)
        self.annotate(task, [], other)
        rows[0]['predictions'][0]['score'] = .92
        self.assertEqual(self.load('epp', rows).pk, task.pk)
        self.assertEqual(self.load('epp', rows).pk, task.pk)
        self.assertEqual(task.predictions.count(), 2)
        self.assertEqual(task.predictions.get(model_version='modelo-v1').score, .92)
        self.post('/demos/epp/modelo', version='comparación')
        task.project.refresh_from_db()
        self.assertEqual(task.get_predictions_for_prelabeling().get().result, [])
        self.post('/demos/epp/exportar')
        output = json.loads(self.files[demo.WRITE_ROOT + '/exports/epp.json'])
        self.assertEqual(len(output), 1)
        self.assertEqual([a['result'] for a in output[0]['annotations']], [[box('Sin casco')], []])
        self.assertEqual(len(output[0]['predictions']), 2)
        self.assertNotIn('drafts', output[0])

    def test_native_editor_and_scripts(self):
        task = self.load('sam', batch('sam', []))
        manager = self.client.get(f'/projects/{task.project_id}/data/?task={task.pk}')
        self.assertContains(manager, 'Demos de preetiquetado')
        for response in [manager, self.client.get(f'/demos/sam/{task.pk}')]:
            if shutil.which('node'):
                for script in re.findall(r'<script[^>]*>(.*?)</script>', response.content.decode(), re.S):
                    if 'demo-entry' in script or 'requestSubmit' in script or 'event.persisted' in script:
                        subprocess.run(['node', '--check'], input=script, text=True, check=True)
        rows = batch('epp', [box()])
        rows += batch('epp', [])
        rows[1]['data']['image'] = demo.IMAGE_PREFIX + 'epp/segunda.jpg'
        self.files[f'{demo.READ_ROOT}/batches/epp.json'] = json.dumps(rows).encode()
        self.post('/demos/epp/importar')
        project = demos.get_project(self.user, 'epp')
        task = project.tasks.get(total_predictions=1)
        self.assertEqual(self.client.get(f'/api/tasks/{task.pk}/').json()['predictions'][0]['result'], [box()])
        self.assertEqual(project.summary.all_data_columns['image'], 2)
        response = self.client.post(f'/api/tasks/{task.pk}/annotations/', {'result': [box('Sin casco')]},
                                    content_type='application/json', HTTP_X_CSRFTOKEN=self.client.cookies['csrftoken'].value)
        self.assertEqual(response.status_code, 201, response.content.decode()[:500])
        self.post('/demos/epp/exportar')
        output = json.loads(self.files[f'{demo.WRITE_ROOT}/exports/epp.json'])
        self.assertEqual([item['id'] for item in output], [task.pk])
        self.assertEqual(output[0]['annotations'][0]['result'], [box('Sin casco')])

    def test_reject_mismatched_project_and_wrong_organization(self):
        task = self.load('sam', batch('sam', []))
        for project_id in [9999, task.project_id]:
            response = self.client.post(
                '/volumes/api/import', {'project_id': project_id, 'volume': demo.VOLUME.replace('/', '.')},
                content_type='application/json', HTTP_X_CSRFTOKEN=self.client.cookies['csrftoken'].value,
            )
            self.assertEqual(response.status_code, 404)
        self.workspace.files.list_directory_contents.assert_not_called()
        other = User.objects.create_user('otra-organizacion@example.test')
        other.active_organization = Organization.create_organization(created_by=other)
        other.save()
        self.login(other)
        self.assertEqual(self.client.get(f'/demos/sam/{task.pk}').status_code, 404)
        self.assertNotContains(self.client.get('/demos/sam'), task.data['image'])
        self.login(self.user)
        task.project.expert_instruction = ''
        task.project.save(update_fields=['expert_instruction'])
        self.post('/demos/sam/importar', 400)
        self.post(f'/demos/sam/{task.pk}', 400)
        self.workspace.serving_endpoints.query.assert_not_called()

    def test_reference_from_own_annotation(self):
        task = self.load('referencias', batch('referencias', []))
        for label, concept in demo.CONCEPTS.items():
            annotation = self.annotate(task, [box(label)])
            self.post(f'/demos/referencias/{annotation.pk}')
            path = f'{demo.WRITE_ROOT}/references/{concept}.json'
            self.assertEqual(json.loads(self.files[path]), {'image': task.data['image'], 'box': [10, 20, 60, 40]})
        self.post('/demos/referencias/exportar', 404)
        self.post(f'/demos/referencias/{self.annotate(task, [box("Cuña")]*2).pk}', 400)
        self.post(f'/demos/referencias/{self.annotate(task, [box("Cuña")], cancelled=True).pk}', 404)

    def test_sam_click_preserves_hole_and_human_work(self):
        polygon = region('polygonlabels', 'Bobina', points=[[0, 0], [90, 0], [90, 90]])
        task = self.load('sam', batch('sam', [polygon]))
        human = self.annotate(task, [polygon])
        image = png(Image.new('RGB', (100, 80)))
        self.files[demo.image_path(task.data['image'])] = image
        mask = Image.new('L', (100, 80), 1)
        mask.putpixel((50, 40), 0)
        obj = {'label': 'Bobina', 'box': [0, 0, 100, 80], 'score': .91,
               'mask_b64': base64.b64encode(png(mask)).decode()}
        query = self.workspace.serving_endpoints.query
        query.return_value = SimpleNamespace(predictions=[json.dumps({'objects': [obj]})])
        path = f'/demos/sam/{task.pk}'
        self.assertContains(self.client.get(path), 'data:image/png;base64,')
        revision = demos.sam_state(self.user, task.pk)[-1]
        params = dict(region=0, x=20, y=30, label='Bobina', revision=revision)
        self.post(path, **params)
        self.post(path, 400, **params)
        query.assert_called_once_with(name='demo-sam', dataframe_records=[{
            'image_b64': base64.b64encode(image).decode(), 'prompt_json': json.dumps({'point': [20, 30]}),
        }])
        self.assertContains(self.client.get(path), 'data:image/png;base64,')
        task = self.load('sam', batch('sam', [polygon]))
        self.assertEqual(task.predictions.count(), 2)
        self.assertEqual(task.predictions.get(model_version='modelo-v1').result, [polygon])
        result = task.get_predictions_for_prelabeling().get().result
        alpha = demo.decode_rle(result[0]['value']['rle']).reshape(80, 100, 4)[:, :, 3]
        self.assertEqual((alpha[40, 50], alpha[30, 20]), (0, 255))
        response = self.client.get(f'/api/tasks/{task.pk}/').json()
        self.assertIn(result, [item['result'] for item in response['predictions']])
        human.refresh_from_db()
        self.assertEqual(human.result, [polygon])
        response = self.client.post(f'/api/tasks/{task.pk}/annotations/', {'result': result},
                                    content_type='application/json', HTTP_X_CSRFTOKEN=self.client.cookies['csrftoken'].value)
        self.assertEqual(response.status_code, 201, response.content.decode()[:500])
        self.post('/demos/sam/exportar')
        output = json.loads(self.files[f'{demo.WRITE_ROOT}/exports/sam.json'])
        self.assertEqual(output[0]['annotations'][-1]['result'], result)

    def test_bad_mask_and_invalid_export_are_not_saved(self):
        task = self.load('sam', batch('sam', []))
        self.files[demo.image_path(task.data['image'])] = png(Image.new('RGB', (100, 80)))
        obj = {'label': 'Cuña', 'box': [0, 0, 1, 1], 'score': .9,
               'mask_b64': base64.b64encode(png(Image.new('L', (1, 1), 255))).decode()}
        query = self.workspace.serving_endpoints.query
        query.return_value = SimpleNamespace(predictions=[json.dumps({'objects': [obj]})])
        self.post(f'/demos/sam/{task.pk}', 400, label='Cuña', x=10, y=20, region=-1, revision='sin-prediccion')
        self.assertFalse(task.predictions.exists())
        self.annotate(task, [box('Casco')])
        self.post('/demos/sam/exportar', 400)
        self.workspace.files.upload.assert_not_called()

    def test_pose_and_segmentation(self):
        for slug, result in [
            ('pose', [region('keypointlabels', 'Muñeca', x=20, y=30, width=.5)]),
            ('bobinas', [region('polygonlabels', 'Bobina', points=[[1, 1], [20, 20], [60, 10]])]),
            ('cunas', []),
        ]:
            task = self.load(slug, batch(slug, result))
            if slug == 'cunas':
                result = [{'type': 'choices', 'from_name': 'estado', 'to_name': 'image',
                           'value': {'choices': ['Vista inconclusa']}}]
            self.annotate(task, result)
            self.post(f'/demos/{slug}/exportar')
            self.assertIn(f'{demo.WRITE_ROOT}/exports/{slug}.json', self.files)

    def test_auth_csrf_scope_and_invalid_batch(self):
        self.assertEqual(Client().get('/demos').status_code, 302)
        self.assertEqual(self.client.post('/demos/sam/importar').status_code, 403)
        self.assertEqual(self.client.get('/demos/sam/importar').status_code, 405)
        self.assertEqual(self.client.get('/demos/desconocido').status_code, 404)
        self.assertEqual(self.client.get('/vol/demo/default/demo_exchange/samples/exports/sam.json').status_code, 403)
        self.workspace.files.download.assert_not_called()
        rows = batch('epp', [box()]) + batch('epp', [box('Cuña')])
        path = f'{demo.READ_ROOT}/batches/epp.json'
        self.files[path] = json.dumps(rows).encode()
        self.post('/demos/epp/importar', 400)
        self.assertIsNone(demos.get_project(self.user, 'epp'))
        rows[1]['data']['image'] = demo.IMAGE_PREFIX + '%2e%2e/otra.png'
        self.files[path] = json.dumps(rows).encode()
        self.post('/demos/epp/importar', 400)
        task = self.load('epp', rows[:1])
        self.load('sam', batch('sam', []))
        self.post(f'/demos/sam/{task.pk}', 404)
        self.login(User.objects.create_user('sin-acceso@example.test', active_organization=self.org))
        self.assertEqual(self.client.get('/demos').status_code, 403)
        self.workspace.files.upload.assert_not_called()
        self.workspace.serving_endpoints.query.assert_not_called()


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        sandbox.cleanup()
