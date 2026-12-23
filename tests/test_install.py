"""Exercise the entire installer without credentials or a Databricks workspace."""
import io
import json
import os
import secrets
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import install
from samples import seed

with patch('sys.path', [str(install.ROOT / 'app'), *install.sys.path]):
    from app import configure


class InstallChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.flags = '--profile test --catalog demo --schema data --app-name ls-lab'.split()
        self.actions = {'resources.' + k: {'action': 'create'} for k in [
            'apps.label_studio', *install.STORAGE.split(','), 'jobs.prelabel', 'jobs.review',
            'registered_models.epp_model', 'model_serving_endpoints.epp_endpoint']}
        self.champion = 3
        self.serverless = True
        self.existing = {}
        self.calls = []
        self.endpoint_checks = []
        self.keys = set()
        self.apps = []
        self.output = io.StringIO()
        self.password = secrets.token_urlsafe(24)
        self.enterContext(patch('subprocess.run', side_effect=self.run_cli))
        self.enterContext(patch('sys.stdin.isatty', return_value=True))
        self.prompt = self.enterContext(patch('getpass.getpass', return_value=self.password))

    def run_cli(self, cmd, **kwargs):
        self.assertEqual(cmd[:3], ['databricks', '-p', 'test'])
        self.assertNotIn(self.password, str(cmd))
        self.assertNotIn(self.password, str(kwargs.get('env')))
        op = ' '.join(cmd[3:5])
        self.calls.append(op)
        result = {
            'bundle validate': {}, 'bundle plan': {'plan': self.actions},
            'volumes list': [], 'apps list': self.apps, 'postgres list-projects': [],
            'secrets list-scopes': [{'name': 'ls-ls-lab-auth'}] if self.keys else [],
            'secrets list-secrets': [{'key': key} for key in self.keys],
            'current-user me': {'id': '1', 'userName': 'user@example.test'},
            'postgres list-branches': [{'branch_id': 'main', 'name': 'projects/ls-lab/branches/main',
                                        'status': {'default': True}}],
            'postgres list-databases': [{'database_id': 'db-id', 'status': {'postgres_database': 'databricks_postgres'}}],
            'postgres list-endpoints': [{'name': 'projects/ls-lab/branches/main/endpoints/write',
                                         'status': {'endpoint_type': 'ENDPOINT_TYPE_READ_WRITE'}}],
            'apps get': {'url': 'https://app.example.test/', 'service_principal_client_id': 'app-id',
                         'app_status': {'state': 'RUNNING'}},
            'serving-endpoints get': {},
            'warehouses list': [{'id': 'classic', 'enable_serverless_compute': False},
                                {'id': 'wh-1', 'enable_serverless_compute': self.serverless}],
            'jobs list': [j for j in self.existing.get('jobs', []) if j['settings']['name'] == cmd[cmd.index('--name') + 1]]
            if '--name' in cmd else [],
            'serving-endpoints list': self.existing.get('endpoints', []),
            'registered-models list': self.existing.get('models', []),
            'model-versions get-by-alias': {'version': str(self.champion)},
        }
        if op == 'bundle validate':
            staged = kwargs['cwd'] / 'databricks.yml'
            self.assertEqual(staged.read_bytes(), (install.ROOT / 'databricks.yml').read_bytes())
            overlay = kwargs['cwd'] / 'resources/optional.yml'
            self.overlay = json.loads(overlay.read_text()) if overlay.exists() else None
            self.staged = {path.name for path in (kwargs['cwd'] / 'resources').glob('*.yml')}
            self.pipeline = {path.name for path in (kwargs['cwd'] / 'pipeline').iterdir()}
            self.variables = {k: v for k, v in kwargs['env'].items() if k.startswith('BUNDLE_VAR_')}
        elif op == 'model-versions get-by-alias' and self.champion is None:
            raise subprocess.CalledProcessError(1, cmd, stderr="Registered Model Alias 'champion' does not exist.")
        elif op == 'serving-endpoints get':
            self.endpoint_checks.append(cmd[5])
            if cmd[5] == 'missing':
                raise subprocess.CalledProcessError(1, cmd)
        elif op == 'secrets put-secret':
            self.assertTrue(kwargs['input'])
            self.assertNotIn(cmd[6], self.keys)
            self.keys.add(cmd[6])
        elif op == 'bundle deploy' and '--select' not in cmd:
            self.assertEqual(kwargs['env']['BUNDLE_VAR_database_id'], 'db-id')
            self.assertEqual(kwargs['env']['BUNDLE_VAR_branch_id'], 'main')
        elif op == 'fs cp':
            self.assertNotIn('--overwrite', cmd)
            self.assertTrue(Path(cmd[-2]).is_dir())
            self.assertTrue(cmd[-1].startswith('dbfs:/Volumes/demo/data/ls_lab_'))
        elif op == 'bundle run':
            self.assertEqual(cmd[5], 'label_studio')
            config = (kwargs['cwd'] / 'app/runtime.json').read_text()
            self.assertNotIn(self.password, config)
            self.runtime = json.loads(config)
            self.assertEqual(self.runtime['url'], 'https://app.example.test')
            self.assertTrue(self.runtime['lakebase_endpoint'].endswith('/main/endpoints/write'))
        elif kwargs.get('capture_output'):
            self.assertIn(op, result)
        return SimpleNamespace(stdout=json.dumps(result.get(op)))

    def deploy(self, *extra):
        with tempfile.TemporaryDirectory(dir=self.root) as directory, redirect_stdout(self.output):
            install.Installer(install.parse_args(self.flags + list(extra)), Path(directory)).install()
        self.assertNotIn(self.password, self.output.getvalue())

    def test_new_and_update(self):
        self.deploy()
        self.assertEqual(self.calls.count('bundle deploy'), 2)
        self.assertEqual(self.calls.count('fs cp'), 3)
        self.assertTrue({'admin-password', 'django-secret-key'} <= self.keys)
        self.assertIn('https://app.example.test/demos', self.output.getvalue())
        self.actions = {'resources.apps.label_studio': {'action': 'update'}}
        self.calls.clear()
        self.deploy('--skip-samples', '--sam-endpoint', 'seg')
        self.assertEqual(self.calls.count('bundle deploy'), 1)
        self.assertNotIn('secrets put-secret', self.calls)
        self.assertNotIn('fs cp', self.calls)
        self.assertEqual(self.prompt.call_count, 2)

    def test_pipeline_resources(self):
        self.deploy('--always-on')
        self.assertEqual(self.staged, {'storage.yml', 'model.yml', 'jobs.yml', 'prelabel.yml', 'serving.yml'})
        self.assertEqual(self.pipeline, {'job.py', 'prelabel.sql', 'config.py', 'frames.py', 'prelabel.py', 'review.py',
                                         'review_epp.py', 'review_formatos.py'})
        self.assertEqual((self.variables['BUNDLE_VAR_warehouse_id'], self.variables['BUNDLE_VAR_epp_version'],
                          self.variables['BUNDLE_VAR_epp_scale_to_zero']), ('wh-1', '3', 'false'))
        self.assertIn('workspace mkdirs', self.calls)

    def test_no_champion_skips_endpoint(self):
        self.champion = None
        self.deploy('--warehouse-id', 'mine')
        self.assertNotIn('serving.yml', self.staged)
        self.assertEqual(self.variables['BUNDLE_VAR_warehouse_id'], 'mine')
        self.assertIn('Sin alias @champion', self.output.getvalue())

    def test_no_serverless_warehouse_skips_prelabel(self):
        self.serverless = False
        self.deploy()
        self.assertEqual(self.staged, {'storage.yml', 'model.yml', 'jobs.yml', 'serving.yml'})
        self.assertNotIn('BUNDLE_VAR_warehouse_id', self.variables)
        self.assertIn('se omite el job prelabel', self.output.getvalue())

    def test_rerun_that_drops_optional_resource_names_the_fix(self):
        for key, hint in (('jobs.prelabel', '--warehouse-id'), ('model_serving_endpoints.epp_endpoint', '@champion')):
            with self.subTest(key=key):
                self.actions = {f'resources.{key}': {'action': 'delete'}}
                with self.assertRaisesRegex(ValueError, hint):
                    self.deploy()
                self.assertNotIn('bundle deploy', self.calls)

    def test_existing_resources_must_be_bound(self):
        for kind, item, command in (
            ('jobs', {'job_id': 7, 'settings': {'name': 'ls-lab - review'}}, 'bind review 7'),
            ('endpoints', {'name': 'ls-lab-epp'}, 'bind epp_endpoint ls-lab-epp'),
            ('models', {'name': 'ls_lab_epp', 'full_name': 'demo.data.ls_lab_epp'}, 'bind epp_model demo.data.ls_lab_epp'),
        ):
            with self.subTest(kind=kind):
                self.existing = {kind: [item]}
                with self.assertRaisesRegex(ValueError, command):
                    self.deploy()
                self.prompt.assert_not_called()
                self.assertNotIn('bundle deploy', self.calls)

    def test_smart_select_bindings_and_runtime(self):
        env = dict(PGHOST='host', PGDATABASE='db', PGUSER='user', SECRET_KEY=self.password,
                   LABEL_STUDIO_PASSWORD=self.password, EPP_ENDPOINT='old', YOLOE_ENDPOINT='old', SAM_ENDPOINT='old')
        for endpoints in (
            {'epp': 'detector', 'yoloe': 'visual', 'sam': 'segmenter'},
            {'epp': 'detector', 'yoloe': 'visual'},
            {'epp': 'detector', 'sam': 'segmenter'},
            {'yoloe': 'visual', 'sam': 'segmenter'},
            {'epp': 'detector'},
            {'yoloe': 'visual'},
            {'sam': 'segmenter'},
            {},
        ):
            with self.subTest(endpoints=endpoints):
                self.endpoint_checks.clear()
                flags = [arg for role, name in endpoints.items() for arg in (f'--{role}-endpoint', name)]
                self.deploy('--skip-samples', *flags)
                self.actions = {'resources.apps.label_studio': {'action': 'update'}}
                self.assertCountEqual(self.endpoint_checks, endpoints.values())
                if endpoints:
                    app = self.overlay['targets']['install']['resources']['apps']['label_studio']
                    self.assertCountEqual(app['resources'], [
                        {'name': role, 'serving_endpoint': {'name': name, 'permission': 'CAN_QUERY'}}
                        for role, name in endpoints.items()
                    ])
                else:
                    self.assertIsNone(self.overlay)
                with patch.dict(os.environ, env, clear=True), patch('os.makedirs'):
                    configure(self.runtime)
                    for role in ('epp', 'yoloe', 'sam'):
                        expected = endpoints.get(role, '')
                        self.assertEqual(self.runtime[f'{role}_endpoint'], expected)
                        self.assertEqual(os.environ[f'{role.upper()}_ENDPOINT'], expected)

    def test_missing_endpoint_stops_before_writes(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.deploy('--epp-endpoint', 'detector', '--yoloe-endpoint', 'missing')
        self.assertIn('missing', self.endpoint_checks)
        self.prompt.assert_not_called()
        self.assertNotIn('secrets create-scope', self.calls)
        self.assertNotIn('bundle deploy', self.calls)

    def test_invalid_or_shared_endpoints(self):
        for flags in (
            ('--epp-endpoint', 'invalid/name'),
            ('--yoloe-endpoint', 'a' * 64),
            ('--sam-endpoint', 'two words'),
            ('--epp-endpoint', 'shared', '--yoloe-endpoint', 'shared'),
            ('--yoloe-endpoint', 'shared', '--sam-endpoint', 'SHARED'),
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.deploy(*flags)
        self.assertEqual(self.calls, [])

    def test_no_writes_for_preview_or_replacement(self):
        self.deploy('--dry-run')
        self.assertEqual(self.calls, ['warehouses list', 'model-versions get-by-alias', 'bundle validate', 'bundle plan'])
        self.actions['resources.volumes.images']['action'] = 'replace'
        with self.assertRaises(ValueError):
            self.deploy()
        self.assertNotIn('bundle deploy', self.calls)
        self.prompt.assert_not_called()

    def test_foreign_scope_and_app(self):
        self.keys.add('unrelated')
        with self.assertRaisesRegex(ValueError, 'ámbito'):
            self.deploy()
        self.apps.append({'name': 'ls-lab'})
        with self.assertRaisesRegex(ValueError, 'en uso'):
            self.deploy()
        self.prompt.assert_not_called()
        self.assertNotIn('secrets put-secret', self.calls)

    def test_cannot_change_admin_by_redeploying(self):
        self.deploy()
        with self.assertRaisesRegex(ValueError, 'ámbito'):
            self.deploy('--admin-email', 'other@example.test')

    def test_seed_preserves_reviews_and_references(self):
        seed._prepare(self.root, 'demo.data.ls_lab_images')
        reference = self.root / 'exchange/samples/references/bobina_acero_v1.json'
        reference.write_text('edited')
        seed._prepare(self.root, 'demo.data.ls_lab_images')
        self.assertEqual(reference.read_text(), 'edited')
        self.assertEqual(len(list(self.root.rglob('*.jpg'))), 47)

    def test_requires_postgres_bindings(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, 'PGHOST'):
            configure({})


if __name__ == '__main__':
    unittest.main()
