"""Runtime adjustments for Label Studio on Databricks Apps.

Label Studio reads its settings while it imports, and its own code touches
``django.conf.settings`` during that import, so a separate settings module does not work.
Instead we configure it with environment variables and patch the few places that need code.
"""
import os
import threading
import time

_lock = threading.Lock()
_cache = {'token': None, 'expires': 0.0}


def lakebase_token() -> str:
    """OAuth token for Lakebase (valid 1 hour); cached for 45 minutes."""
    with _lock:
        if _cache['token'] is None or time.time() >= _cache['expires']:
            from databricks.sdk import WorkspaceClient

            cred = WorkspaceClient().postgres.generate_database_credential(endpoint=os.environ['LAKEBASE_ENDPOINT'])
            _cache['token'] = cred.token
            _cache['expires'] = time.time() + 45 * 60
        return _cache['token']


def configure_database_env():
    """Point Label Studio's PostgreSQL settings at Lakebase (password is injected per connection)."""
    os.environ['LABEL_STUDIO_DJANGO_DB'] = 'postgresql'
    os.environ['POSTGRE_NAME'] = os.environ['PGDATABASE']
    os.environ['POSTGRE_USER'] = os.environ['PGUSER']
    os.environ['POSTGRE_HOST'] = os.environ['PGHOST']
    os.environ['POSTGRE_PORT'] = os.environ.get('PGPORT', '5432')
    os.environ['POSTGRE_PASSWORD'] = ''


def patch_postgres_backend():
    """Inject a fresh Lakebase token, SSL and the app's schema on every new connection."""
    from django.db.backends.postgresql import base

    schema = 'label_studio'
    original = base.DatabaseWrapper.get_connection_params

    def get_connection_params(self):
        params = original(self)
        params['password'] = lakebase_token()
        params['sslmode'] = 'require'
        params['options'] = f'-c search_path={schema}'
        return params

    base.DatabaseWrapper.get_connection_params = get_connection_params


def ensure_schema():
    """Create the schema that Label Studio will own inside the Lakebase database."""
    import psycopg

    schema = 'label_studio'
    with psycopg.connect(
        host=os.environ['PGHOST'],
        port=int(os.environ.get('PGPORT', '5432')),
        dbname=os.environ['PGDATABASE'],
        user=os.environ['PGUSER'],
        password=lakebase_token(),
        sslmode='require',
        autocommit=True,
    ) as conn:
        conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
    print(f'Lakebase schema "{schema}" ready', flush=True)


def patch_server_setup():
    """After Django is configured, swap in our URLconf and proxy-related settings."""
    from label_studio import server

    original = server._setup_env

    def _setup_env():
        original()
        from django.conf import settings
        from django.template import engines

        settings.ROOT_URLCONF = 'ls_ext.urls'
        settings.SECURE_PROXY_SSL_HEADER = ('HTTP_X_FORWARDED_PROTO', 'https')
        settings.USE_X_FORWARDED_HOST = True
        # Extend the installed base template without modifying Label Studio's assets.
        templates = os.path.join(os.path.dirname(__file__), 'templates')
        dirs = engines['django'].engine.dirs
        if templates not in dirs:
            dirs.insert(0, templates)
            from ls_ext.volumes import check_default_folder

            threading.Thread(target=check_default_folder, daemon=True).start()

    server._setup_env = _setup_env
