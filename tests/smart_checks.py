"""Shared Label Studio integration checks for live per-image suggestions."""
import base64
import io
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

from django.test import Client
from PIL import Image


def png(image):
    stream = io.BytesIO()
    image.save(stream, 'PNG')
    return stream.getvalue()


class SmartChecks:
    def smart_task(self, slug='epp'):
        from ls_ext import demo_data as demo
        env = patch.dict(os.environ, EPP_ENDPOINT='detector', YOLOE_ENDPOINT='visual', SAM_ENDPOINT='segment')
        env.start()
        self.addCleanup(env.stop)
        data = dict(image=demo.IMAGE_PREFIX + 'test/pieza.png', reason='Prueba', frame_id='test', score=None)
        task = self.load(slug, [dict(data=data, predictions=[])])
        self.files[demo.image_path(data['image'])] = png(Image.new('RGB', (100, 80)))
        self.query = self.workspace.serving_endpoints.query
        return task

    def predict(self, task, **extra):
        return self.client.post(f'/smart-select/{task.pk}', {'image': task.data['image'], **extra},
                                content_type='application/json', HTTP_X_CSRFTOKEN=self.client.cookies['csrftoken'].value)

    def response(self, *objects):
        self.query.return_value = SimpleNamespace(predictions=[json.dumps(dict(width=100, height=80, objects=objects))])

    def test_smart_boxes_leave_human_work_and_project_untouched(self):
        task = self.smart_task()
        existing = self.annotate(task, [])
        version = task.project.model_version
        self.response(dict(label='Persona', score=.9, box=[10, 20, 70, 60]),
                      dict(label='Otra', score=.6, box=[0, 0, 10, 10]))
        response = self.predict(task, endpoint='ignored')
        self.assertEqual(response.status_code, 200)
        item, = response.json()['regions']
        self.assertEqual(item['result']['value'], dict(x=10, y=25, width=60, height=50, rotation=0,
                                                       rectanglelabels=['Persona']))
        self.assertEqual(self.query.call_args.kwargs['name'], 'detector')
        existing.refresh_from_db()
        task.project.refresh_from_db()
        self.assertEqual(existing.result, [])
        self.assertEqual(task.project.model_version, version)
        self.assertFalse(task.predictions.exists())
        self.assertEqual(task.annotations.count(), 1)

    def test_smart_visual_prompt_mask_and_custom_polygon(self):
        from ls_ext import demo_data as demo
        task = self.smart_task('bobinas')
        ref = dict(image=task.data['image'], box=[5, 6, 35, 47])
        self.files[f'{demo.WRITE_ROOT}/references/bobina_acero_v1.json'] = json.dumps(ref).encode()
        mask = Image.new('L', (100, 80), 255)
        mask.putpixel((10, 10), 0)
        self.response(dict(label='Bobina', score=.8, mask_b64=base64.b64encode(png(mask)).decode()))
        item, = self.predict(task).json()['regions']
        self.assertTrue(item['overlay'])
        self.assertEqual(item['result']['type'], 'brushlabels')
        data = self.query.call_args.kwargs['dataframe_records'][0]
        self.assertEqual(data['reference_b64'], data['image_b64'])
        self.assertEqual(json.loads(data['box_json']), ref['box'])
        self.assertEqual(self.query.call_args.kwargs['name'], 'visual')
        task.project.label_config = ('<View><Image name="foto" value="$image"/>'
                                     '<PolygonLabels name="objetos" toName="foto"><Label value="Caja"/>'
                                     '</PolygonLabels></View>')
        task.project.save(update_fields=['label_config'], recalc=False)
        self.assertEqual(self.predict(task).json()['labels'], ['Caja'])
        self.assertEqual(self.query.call_count, 1)
        result = self.predict(task, point=[25, 40], label='Caja').json()['regions'][0]['result']
        self.assertEqual((result['from_name'], result['to_name']), ('objetos', 'foto'))
        self.assertEqual(result['value']['polygonlabels'], ['Caja'])
        self.assertGreaterEqual(len(result['value']['points']), 3)
        self.assertEqual(self.query.call_args.kwargs['name'], 'segment')
        record = self.query.call_args.kwargs['dataframe_records'][0]
        self.assertEqual(json.loads(record['prompt_json']), {'point': [25, 40]})

    def test_smart_requires_membership_csrf_and_matching_task(self):
        from organizations.models import Organization
        from users.models import User
        task = self.smart_task()
        path = f'/smart-select/{task.pk}'
        self.assertEqual(Client().get(path).status_code, 302)
        self.assertEqual(Client().post(path).status_code, 403)
        self.assertEqual(self.client.get(path).status_code, 405)
        self.assertEqual(self.client.post(path).status_code, 403)
        self.assertEqual(self.predict(task, image='/vol/other/path.jpg').status_code, 400)
        self.assertEqual(self.predict(task, point=[0, 0], label='Otra').status_code, 400)
        self.assertEqual(self.predict(task, point=[100, 0], label='Persona').status_code, 400)
        task.data['frame_id'] = 'obra_02'
        task.save(update_fields=['data'])
        self.assertEqual(self.predict(task).status_code, 400)
        other = User.objects.create_user('reviewer@example.test')
        other.active_organization = Organization.create_organization(created_by=other)
        other.save()
        self.login(other)
        self.assertEqual(self.predict(task).status_code, 404)
        self.query.assert_not_called()

    def test_smart_unavailable_empty_and_invalid_predictions(self):
        task = self.smart_task()
        with patch.dict(os.environ, EPP_ENDPOINT='', YOLOE_ENDPOINT='', SAM_ENDPOINT=''):
            self.assertEqual(self.predict(task).status_code, 400)
        self.query.assert_not_called()
        self.response()
        self.assertEqual(self.predict(task).json()['regions'], [])
        self.response(dict(label='Persona', box=[0, 0, 200, 60], score=.7))
        self.assertEqual(self.predict(task).status_code, 400)
        self.query.side_effect = RuntimeError('private message')
        response = self.predict(task)
        self.assertEqual(response.status_code, 400)
        self.assertNotIn('private message', response.json()['error'])
        self.assertFalse(task.annotations.exists())
        self.assertFalse(task.predictions.exists())
