# Pruebas locales

Pueden ejecutar las pruebas sin un workspace, perfil ni modelos. Usamos Python 3.11 y [uv](https://docs.astral.sh/uv/) para aislar las versiones del SDK de Label Studio. La primera ejecución descarga las dependencias.

Desde la raíz del repositorio:

```bash
python3 -B -m unittest discover -s tests -v
uv run --python 3.11 --no-project --with-requirements app/requirements.txt python -B tests/check_demos.py
uv run --python 3.11 --no-project --with databricks-sdk==0.178.0 --with label-studio-sdk==2.1.6 --with opencv-python-headless --with numpy --with pillow --with pyyaml python -B -m unittest discover -s pipeline -v
```

- **Instalador:** simulamos la CLI y comprobamos la instalación inicial, la actualización y el rechazo de nombres o ámbitos ajenos. La prueba no usa credenciales reales.
- **App:** Label Studio crea su base de datos de prueba en memoria. La prueba bloquea la red, carga los seis lotes dos veces y verifica 37 tareas y 43 predicciones. También prueba la importación manual, las revisiones con dos cuentas, la exportación y el tratamiento de máscaras.
- **Pipeline:** probamos los contratos de los jobs, los formatos de salida, los controles reservados y los criterios para iniciar el entrenamiento. Las pruebas sustituyen Spark, MLflow y Model Serving por respuestas locales.

Si ustedes tienen un perfil de Databricks, añadan `--dry-run` al [comando de instalación](../README.md#2-ejecuten-el-instalador) para validar la configuración del DAB. Para verificar permisos efectivos, OAuth y persistencia hace falta una instalación real: envíen una anotación, detengan la app, inícienla de nuevo y comprueben que la anotación sigue disponible.
