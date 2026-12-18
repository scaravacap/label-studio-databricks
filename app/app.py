"""Start Label Studio only after the Databricks App has its Lakebase bindings."""
import json
import os
import sys
from pathlib import Path

from ls_ext import patches


def configure(config):
    required = ('PGHOST', 'PGDATABASE', 'PGUSER', 'LABEL_STUDIO_PASSWORD', 'SECRET_KEY')
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError('Revisa los recursos de la app. Faltan: ' + ', '.join(missing))
    os.environ.update(
        LABEL_STUDIO_BASE_DATA_DIR='/tmp/label-studio',
        LABEL_STUDIO_SENTRY_DSN='',
        LABEL_STUDIO_USERNAME=config['admin_email'],
        LABEL_STUDIO_HOST=config['url'],
        CSRF_TRUSTED_ORIGINS=config['url'],
        LAKEBASE_ENDPOINT=config['lakebase_endpoint'],
        IMAGES_VOLUME=config['images'],
        EXCHANGE_VOLUME=config['exchange'],
        VOLUME_DEFAULT_PATH=config['images'] + ('/epp' if config['samples'] else ''),
        EPP_ENDPOINT=config.get('epp_endpoint', ''),
        YOLOE_ENDPOINT=config.get('yoloe_endpoint', ''),
        SAM_ENDPOINT=config.get('sam_endpoint', ''),
    )
    os.makedirs(os.environ['LABEL_STUDIO_BASE_DATA_DIR'], exist_ok=True)
    patches.configure_database_env()


if __name__ == '__main__':
    configure(json.loads(Path(__file__).with_name('runtime.json').read_text(encoding='utf-8')))
    patches.ensure_schema()
    patches.patch_postgres_backend()
    patches.patch_server_setup()

    sys.argv = ['label-studio', 'start', '--no-browser', '--port', os.environ['DATABRICKS_APP_PORT']]
    from label_studio.server import main

    main()
