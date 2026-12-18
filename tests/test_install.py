"""Exercise the entire installer without credentials or a Databricks workspace."""
import io
import json
import os
import secrets
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import install
from samples import seed


class InstallChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.flags = '--profile test --catalog demo --schema data --app-name ls-lab'.split()
        self.actions = {'resources.' + k: {'action': 'create'}
                        for k in ['apps.label_studio', *install.STORAGE.split(',')]}
        self.calls = []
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
        }
        if op == 'secrets put-secret':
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
            self.assertEqual(json.loads(config)['url'], 'https://app.example.test')
            self.assertTrue(json.loads(config)['lakebase_endpoint'].endswith('/main/endpoints/write'))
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

    def test_no_writes_for_preview_or_replacement(self):
        self.deploy('--dry-run')
        self.assertEqual(self.calls, ['bundle validate', 'bundle plan'])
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
        with patch('sys.path', [str(install.ROOT / 'app'), *install.sys.path]):
            from app import configure
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, 'PGHOST'):
            configure({})


if __name__ == '__main__':
    unittest.main()
