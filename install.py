"""Instala Label Studio en un workspace de Databricks con un perfil de la CLI."""
import argparse
import getpass
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from samples.seed import seed


ROOT = Path(__file__).resolve().parent
STORAGE = 'postgres_projects.backend,volumes.images,volumes.exchange'
MODELS = {'epp': 'YOLO EPP', 'yoloe': 'YOLOE', 'sam': 'SAM 2'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, help='Perfil de la CLI de Databricks')
    parser.add_argument('--catalog', required=True, help='Catálogo existente')
    parser.add_argument('--schema', required=True, help='Esquema existente')
    parser.add_argument('--app-name', required=True, help='Nombre disponible para Apps y Lakebase')
    parser.add_argument('--admin-email', help='Usuario inicial. Por defecto, el correo del perfil')
    for role, model in MODELS.items():
        parser.add_argument(f'--{role}-endpoint', help=f'Endpoint de {model} ya desplegado')
    parser.add_argument('--warehouse-id', help='Almacén SQL del job prelabel. Por defecto, el primero serverless')
    parser.add_argument('--always-on', action='store_true', help='Endpoint EPP sin escalado a cero (demos en vivo)')
    parser.add_argument('--skip-samples', action='store_true', help='No copiar los ejemplos')
    parser.add_argument('--dry-run', action='store_true', help='Solo validar y mostrar el plan del DAB')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,28}[a-z0-9]', args.app_name):
        parser.error('Usa 3 a 30 caracteres: inicia con letra minúscula y termina con letra o número.')
    if not all(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_-]*', s) for s in (args.catalog, args.schema)):
        parser.error('Usa letras, números, guiones o guiones bajos en catálogo y esquema.')
    args.endpoints = {}
    for role in MODELS:
        name = getattr(args, f'{role}_endpoint')
        if name is None:
            continue
        if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_-]{0,62}', name):
            parser.error(f'Nombre de endpoint no válido para --{role}-endpoint.')
        args.endpoints[role] = name
    if len({name.lower() for name in args.endpoints.values()}) != len(args.endpoints):
        parser.error('Usa un endpoint distinto para cada modelo.')
    return args


PIPELINE = ['job.py', 'config.py', 'frames.py', 'prelabel.py', 'prelabel.sql', 'review.py', 'review_epp.py',
            'review_formatos.py']


def stage(folder, endpoints, prelabel, serving):
    """Build a temporary bundle. Never sync the checkout, samples, secrets or local state."""
    resources = ['storage', 'model', 'jobs'] + ['prelabel'] * prelabel + ['serving'] * serving
    files = ['databricks.yml', 'app/app.py', 'app/app.yaml', 'app/requirements.txt']
    files += [f'resources/{name}.yml' for name in resources] + [f'pipeline/{name}' for name in PIPELINE]
    for path in files:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, folder / path)
    for pattern in ('app/ls_ext/*.py', 'app/ls_ext/templates/*.html'):
        for source in ROOT.glob(pattern):
            dest = folder / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    if endpoints:
        app = {'resources': [
            {'name': role, 'serving_endpoint': {'name': name, 'permission': 'CAN_QUERY'}}
            for role, name in endpoints.items()
        ]}
        overlay = {'targets': {'install': {'resources': {'apps': {'label_studio': app}}}}}
        (folder / 'resources/optional.yml').write_text(json.dumps(overlay), encoding='utf-8')


class Installer:
    def __init__(self, args, folder):
        self.args = args
        self.folder = folder
        self.name = args.app_name
        self.scope = f'ls-{self.name}-auth'
        prefix = self.name.replace('-', '_')
        self.images = f'{args.catalog}.{args.schema}.{prefix}_images'
        self.exchange = f'{args.catalog}.{args.schema}.{prefix}_exchange'
        self.variables = dict(app_name=self.name, prefix=prefix, catalog=args.catalog, schema=args.schema,
                              branch_id='production', database_id='databricks-postgres')

    def cli(self, *command, read=False, private_input=None):
        cmd = ['databricks', '-p', self.args.profile, *command]
        if read:
            cmd += ['-o', 'json']
        env = os.environ.copy()
        if command[0] == 'bundle':
            env.update({f'BUNDLE_VAR_{k}': v for k, v in self.variables.items()})
            cmd += ['-t', 'install']
        result = subprocess.run(cmd, cwd=self.folder, env=env, check=True, text=True,
                                input=private_input, capture_output=read or private_input is not None)
        if read:
            return json.loads(result.stdout)

    def get(self, *command):
        return self.cli(*command, read=True)

    def check_names(self, plan):
        checks = [
            ('apps.label_studio', self.name, ('apps', 'list')),
            ('postgres_projects.backend', f'projects/{self.name}', ('postgres', 'list-projects')),
        ]
        volumes = self.get('volumes', 'list', self.args.catalog, self.args.schema)
        for kind, name, command in checks:
            if plan.get(f'resources.{kind}', {}).get('action') == 'create':
                if any(item['name'] == name for item in self.get(*command)):
                    raise ValueError(f'El nombre {name} ya está en uso. Elige otro --app-name.')
        for kind, volume in [('images', self.images), ('exchange', self.exchange)]:
            if plan.get(f'resources.volumes.{kind}', {}).get('action') == 'create':
                if any(item['full_name'].lower() == volume.lower() for item in volumes):
                    raise ValueError(f'Ya existe {volume}. Elige otro --app-name.')
        for name in self.args.endpoints.values():
            self.get('serving-endpoints', 'get', name)
        self.check_adoptable(plan)

    def check_adoptable(self, plan):
        # A resource that already exists outside the bundle state would be duplicated: bind it first.
        scope = ('--catalog-name', self.args.catalog, '--schema-name', self.args.schema)
        checks = [
            ('jobs.prelabel', ('jobs', 'list', '--name', f'{self.name} - prelabel'), 'job_id', None),
            ('jobs.review', ('jobs', 'list', '--name', f'{self.name} - review'), 'job_id', None),
            ('model_serving_endpoints.epp_endpoint', ('serving-endpoints', 'list'), 'name', f'{self.name}-epp'),
            ('registered_models.epp_model', ('registered-models', 'list', *scope), 'full_name',
             f'{self.variables["prefix"]}_epp'),
        ]
        for key, command, field, name in checks:
            if plan.get(f'resources.{key}', {}).get('action') != 'create':
                continue
            for item in self.get(*command):
                if name is None or item['name'] == name:
                    raise ValueError(f'Ya existe {key}. Asócialo con "databricks bundle deployment bind '
                                     f'{key.split(".")[1]} {item[field]} -t install" para adoptarlo sin duplicarlo.')

    def prepare_secrets(self, user_id, email, first_deploy):
        # Only inspect key names. A dedicated scope must never be shared with unrelated secrets.
        identity = json.dumps([user_id, email, self.images, self.exchange]).encode()
        marker = 'installation-' + hashlib.sha256(identity).hexdigest()[:24]
        exists = any(s['name'] == self.scope for s in self.get('secrets', 'list-scopes'))
        keys = {k['key'] for k in self.get('secrets', 'list-secrets', self.scope)} if exists else set()
        if exists and (marker not in keys or keys - {marker, 'admin-password', 'django-secret-key'}):
            raise ValueError('El ámbito ya existe y no coincide con esta instalación. Revisa los parámetros.')
        if not first_deploy and not {'admin-password', 'django-secret-key'} <= keys:
            raise ValueError('Faltan secretos de una app existente. Restaura los originales antes de actualizar.')
        if 'admin-password' not in keys:
            if not sys.stdin.isatty():
                raise ValueError('Ejecuta la primera instalación en una terminal interactiva.')
            password = getpass.getpass('Contraseña nueva de Label Studio (mínimo 12 caracteres): ')
            if len(password) < 12 or password != password.strip() or password != getpass.getpass('Repite la contraseña: '):
                raise ValueError('Contraseña corta, con espacios en los extremos o diferente al repetirla.')
        if not exists:
            self.cli('secrets', 'create-scope', self.scope)
            self.cli('secrets', 'put-secret', self.scope, marker, private_input='1')
        if 'admin-password' not in keys:
            self.cli('secrets', 'put-secret', self.scope, 'admin-password', private_input=password)
        if 'django-secret-key' not in keys:
            self.cli('secrets', 'put-secret', self.scope, 'django-secret-key', private_input=secrets.token_urlsafe(64))

    def resolve_pipeline(self):
        """Pick the SQL warehouse and the @champion EPP version. Without them, skip prelabel or the endpoint."""
        warehouse = self.args.warehouse_id
        if not warehouse:
            warehouse = next((w['id'] for w in self.get('warehouses', 'list') if w.get('enable_serverless_compute')), None)
        if warehouse:
            self.variables['warehouse_id'] = warehouse
        else:
            print('No hay almacén SQL serverless: se omite el job prelabel. Indiquen uno con --warehouse-id.')
        if self.args.always_on:
            self.variables['epp_scale_to_zero'] = 'false'
        model = f'{self.args.catalog}.{self.args.schema}.{self.variables["prefix"]}_epp'
        try:
            version = self.get('model-versions', 'get-by-alias', model, 'champion')['version']
        except subprocess.CalledProcessError as exc:
            if 'does not exist' not in (exc.stderr or ''):
                raise
            print(f'Sin alias @champion en {model}: se omite el endpoint. Publiquen el modelo y repitan la instalación.')
            return bool(warehouse), False
        self.variables['epp_version'] = str(version)
        return bool(warehouse), True

    def resolve_database(self):
        project = f'projects/{self.name}'
        branches = self.get('postgres', 'list-branches', project)
        branch = next((b for b in branches if b['status'].get('default')), None)
        if not branch:
            raise ValueError('Lakebase aún no tiene rama predeterminada. Repite el comando cuando esté lista.')
        databases = self.get('postgres', 'list-databases', branch['name'])
        endpoints = self.get('postgres', 'list-endpoints', branch['name'])
        db = next((d for d in databases if d['status'].get('postgres_database') == 'databricks_postgres'), None)
        writer = next((e for e in endpoints if e['status'].get('endpoint_type') == 'ENDPOINT_TYPE_READ_WRITE'), None)
        if not db or not writer:
            raise ValueError('Falta la base predeterminada o el endpoint de escritura en Lakebase.')
        self.variables.update(branch_id=branch['branch_id'], database_id=db['database_id'])
        return writer['name']

    def install(self):
        args = self.args
        stage(self.folder, args.endpoints, *self.resolve_pipeline())
        self.get('bundle', 'validate', '--strict')
        plan = self.get('bundle', 'plan')['plan']
        for key, change in plan.items():
            print(f"{key}: {change['action']}")
        if args.dry_run:
            return
        for key, hint in (('jobs.prelabel', 'Indica el almacén SQL con --warehouse-id para conservar el job prelabel.'),
                          ('model_serving_endpoints.epp_endpoint', 'Restaura el alias @champion para conservar el endpoint.')):
            if plan.get(f'resources.{key}', {}).get('action') == 'delete':
                raise ValueError(hint)
        if any(change['action'] not in ('create', 'update', 'noop', 'skip') for change in plan.values()):
            raise ValueError('El plan contiene reemplazos, eliminaciones o cambios inesperados. Revisa el DAB.')
        self.check_names(plan)
        user = self.get('current-user', 'me')
        email = args.admin_email or user['userName']
        if not re.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+', email):
            raise ValueError('Indica un correo válido en --admin-email.')
        first_deploy = plan.get('resources.apps.label_studio', {}).get('action') == 'create'
        self.prepare_secrets(user['id'], email, first_deploy)
        if plan.get('resources.postgres_projects.backend', {}).get('action') == 'create':
            self.cli('bundle', 'deploy', '--select', STORAGE)
        self.cli('workspace', 'mkdirs', f'/Users/{user["userName"]}/{self.name}-pipeline')
        endpoint = self.resolve_database()
        self.cli('bundle', 'deploy')
        app = self.get('apps', 'get', self.name)
        url = app['url'].rstrip('/')
        if urlsplit(url).scheme != 'https' or not urlsplit(url).hostname:
            raise ValueError('La app todavía no tiene una URL HTTPS. Repite el comando cuando esté lista.')
        # Add only the required privileges, without replacing existing grants.
        for kind, name, permissions in [
            ('catalog', args.catalog, ['USE_CATALOG']),
            ('schema', f'{args.catalog}.{args.schema}', ['USE_SCHEMA']),
            ('volume', self.images, ['READ_VOLUME']),
            ('volume', self.exchange, ['READ_VOLUME', 'WRITE_VOLUME']),
        ]:
            change = {'principal': app['service_principal_client_id'], 'add': permissions}
            self.cli('grants', 'update', kind, name, '--omit-permissions-in-response',
                     '--json', json.dumps({'changes': [change]}))
        if not args.skip_samples:
            seed(args.profile, self.images, self.exchange)
        # The URL is assigned by Apps. Use it for CSRF, never a wildcard or a guessed cloud suffix.
        runtime = dict(url=url, admin_email=email, lakebase_endpoint=endpoint, images=self.images,
                       exchange=self.exchange, samples=not args.skip_samples)
        runtime.update({f'{role}_endpoint': args.endpoints.get(role, '') for role in MODELS})
        (self.folder / 'app/runtime.json').write_text(json.dumps(runtime), encoding='utf-8')
        self.cli('bundle', 'sync')
        self.cli('bundle', 'run', 'label_studio')
        for _ in range(60):
            status = self.get('apps', 'get', self.name).get('app_status', {}).get('state')
            if status == 'RUNNING':
                print(f'Label Studio: {url}\nUsuario: {email}\nImágenes: {self.images}\nIntercambio: {self.exchange}')
                if not args.skip_samples:
                    print(f'Demos: {url}/demos')
                return
            if status == 'CRASHED':
                break
            time.sleep(5)
        raise ValueError(f'La app no confirmó RUNNING. Revisa Deployments y Logs en Apps > {self.name}.')


def main():
    args = parse_args()
    try:
        with tempfile.TemporaryDirectory() as directory:
            Installer(args, Path(directory)).install()
    except subprocess.CalledProcessError as exc:
        # Errors from secret writes must never be echoed.
        if exc.stderr and 'put-secret' not in exc.cmd:
            print(exc.stderr, file=sys.stderr)
        sys.exit(f"Falló {' '.join(exc.cmd[:5])}. Revisa los permisos y el perfil antes de repetir.")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))


if __name__ == '__main__':
    main()
