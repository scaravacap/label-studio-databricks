# Visión y entrenamiento opcionales

La app funciona sin estos jobs ni endpoints. Para exportar anotaciones de los ejemplos, basta con el job `review`. Para generar predicciones por lotes, usen `prelabel`. Para consultar los modelos en vivo desde el editor de Label Studio, conecten los endpoints a la app con [Smart Select](#conectar-smart-select-al-editor).

## Requisitos

Instalen primero la app y las muestras sintéticas. Los jobs, el modelo registrado y el endpoint EPP están declarados en el DAB y los despliega `install.py`; `publish.py` solo registra el modelo. Usen los mismos valores de `--profile`, `--app-name`, `--catalog` y `--schema` en `install.py` y `publish.py`. El perfil debe estar autenticado en el workspace elegido. Los jobs usan su identidad de ejecución, sin copiar el perfil local.

El prefijo es el nombre de la app con los guiones cambiados por guiones bajos. Los scripts usan dos volúmenes existentes dentro del catálogo y esquema indicados:

- `<prefijo>_images`: `epp/obra_01.jpg` a `obra_10.jpg`, `samples/manifest.json`, los directorios `samples/{epp,bobinas,cunas,sam}`, el video `samples/epp/obra.mp4`, `samples/frames/` y `samples/batches/`.
- `<prefijo>_exchange`: `samples/references/{bobina_acero_v1,cuna_rueda_v1}.json`, `samples/exports/` y las salidas de `review` en `samples/revisiones/`.

Necesitan Lakeflow Jobs serverless, permisos de uso en el catálogo y el esquema, y acceso de lectura a ambos volúmenes. `prelabel` escribe en imágenes y `review` en intercambio. Para guardar resultados en Delta, la identidad del job debe poder crear tablas y añadir filas. Para inferencia por lotes necesita `ai_query` y `CAN_QUERY` en los endpoints correspondientes.

Desde la raíz del repositorio, preparen un entorno independiente con Python 3.11. Los ejemplos usan Bash o Zsh y los mismos valores que la guía de instalación. Ajusten la línea `PARAMS` a su workspace.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install databricks-sdk==0.178.0
PARAMS=(--profile etiquetado --app-name vision-lab --catalog mi_catalogo --schema mi_esquema)
```

Para trabajar con los lotes precalculados no necesitan instalar nada más: `install.py` ya despliega los jobs. Tras exportar una revisión en la app, ejecuten `review` con **Run now** en **Jobs & Pipelines**.

Los jobs declaran sus propias dependencias. Para registrar modelos con `publish.py`, instalen también estas bibliotecas locales. Elijan versiones de `torch` y `torchvision` compatibles con su plataforma. La segunda línea solo hace falta para YOLOE, que usa `pkg_resources` a través de `openai-clip`.

```bash
python -m pip install 'mlflow[databricks]==3.18.2' ultralytics==8.4.237 torch torchvision numpy pandas pillow
python -m pip install setuptools==69.5.1 openai-clip==1.0.1
```

`--experiment` permite elegir una ruta absoluta de MLflow solo para `publish.py`. Si lo omiten, usa `vision` dentro de `<app-name>-pipeline` en la carpeta personal de quien instala. El job `review` siempre usa esa ruta por defecto. La identidad que registra modelos necesita permisos de escritura en el experimento y de creación de modelos en Unity Catalog.

## Registrar los modelos y crear el endpoint

Descarguen los archivos del modelo elegido fuera del repositorio. Conserven sus nombres y pasen la carpeta local en `--weights-dir`. Los enlaces apuntan a los distribuidores originales. `publish.py` verifica el SHA-256 antes de cargar cada archivo.

- **EPP**, detección de personas, cascos y chalecos: [yolo11m_safety.pt](https://huggingface.co/wesjos/Yolo-hard-hat-safety-vest/resolve/75fcf1354f12796fa2a5f16c658ede1d01afb332/yolo11m_safety.pt). SHA-256: `f53324f39d76da6017d41038e74f95b3dceb33524738721e03f69f3ea58a1ece`.
- **YOLOE**, segmentación por ejemplo visual y texto: [yoloe-26l-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg.pt). SHA-256: `a612d2d505f24e14d87ec82d688b823b6cb600646664f16125ce6c84ce360da9`.
- **MobileCLIP**, necesario solo para preparar el vector de texto de YOLOE: [mobileclip2_b.ts](https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts). SHA-256: `35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f`.
- **SAM 2.1**, corrección interactiva: [sam2.1_t.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_t.pt). SHA-256: `3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3`.

Revisen las licencias de cada modelo, [Ultralytics](https://www.ultralytics.com/license), [MobileCLIP](https://github.com/apple/ml-mobileclip) y [SAM 2](https://github.com/facebookresearch/sam2) antes de desplegar. El repositorio no incluye pesos.

1. Elijan `epp`, `yoloe` o `sam` como argumento posicional de `publish.py`. Sin `--deploy`, el script verifica los archivos y prueba una imagen sintética local.
2. Para registrar, añadan `--deploy`. El script crea una versión de `<prefijo>_<modelo>` en Unity Catalog y la marca con el alias `@champion`. Es un arranque de demo, no el flujo `@challenger` → evaluación → promoción. El script no crea endpoints.
3. **EPP:** `install.py` resuelve `@champion` en la versión numérica (Model Serving fija un número, no un alias) y el DAB crea o actualiza el endpoint `<app-name>-epp`, CPU Small. Para servir una versión nueva, repitan `publish.py epp ... --deploy` y luego `install.py`. Sin alias `@champion`, el instalador omite el endpoint y lo avisa. Con `--always-on` el endpoint no escala a cero, lo que evita el arranque en frío en una demo en vivo, pero consume CPU hasta que lo apaguen o repitan la instalación sin esa opción.
4. **YOLOE y SAM 2:** el DAB no los declara. Después de `publish.py`, creen el endpoint desde **Serving** con la versión `@champion` y conéctenlo con `--yoloe-endpoint` o `--sam-endpoint`.
5. Esperen en **Serving** hasta que el endpoint muestre `READY` y termine la actualización. Cada endpoint debe servir una sola versión. El primer uso después de un periodo de inactividad puede tardar.

Ejemplo para EPP, con los cuatro archivos en `$HOME/vision-weights`, y luego el endpoint desde el DAB:

```bash
python pipeline/publish.py epp "${PARAMS[@]}" --weights-dir "$HOME/vision-weights" --deploy
python install.py "${PARAMS[@]}" --always-on
```

## Conectar Smart Select al editor

Smart Select consulta los modelos desde el editor nativo de Label Studio sin ejecutar `prelabel`. Usen YOLO EPP para detectar personas, cascos y chalecos, YOLOE para segmentar por texto o ejemplo visual y SAM 2 para ajustar máscaras.

Cuando los endpoints estén listos, repitan la instalación con los mismos `PARAMS`. Si ustedes indicaron `--admin-email` en la primera instalación, inclúyanlo también con el mismo correo.

```bash
python install.py "${PARAMS[@]}" --epp-endpoint vision-lab-epp --yoloe-endpoint vision-lab-yoloe --sam-endpoint vision-lab-sam
```

Usen un endpoint distinto por modelo. En cada instalación, incluyan solo los modelos que quieran mantener activos. Si omiten los tres parámetros, Smart Select queda desactivado. El instalador comprueba que los endpoints existan antes de desplegar y solicita `CAN_QUERY` para la app solo en los que indiquen. Necesitan permiso para conceder ese acceso.

La solicitud a SAM 2 lleva `image_b64` y `prompt_json` con `point: [x, y]` o `box: [x1, y1, x2, y2]` en píxeles. La respuesta por fila es una cadena JSON con `width`, `height` y `objects`. Cada objeto incluye `label`, `box`, `score` y `mask_b64` en PNG gris del tamaño original.

## Generar y revisar lotes

`install.py` despliega dos jobs manuales, `<app-name> - prelabel` y `<app-name> - review`. Sin almacén SQL omite `prelabel` (vean `--warehouse-id` en el [README](../README.md#instalación)). No se ejecutan ni se programan: inicien cada corrida con **Run now** en **Jobs & Pipelines**. Repetir la instalación actualiza el código y la configuración. Los jobs usan los archivos de `pipeline/` que el bundle sincroniza en el workspace.

`prelabel` tiene tres tareas encadenadas:

1. `frames`: muestrea el video una vez por segundo con OpenCV y omite fotogramas casi idénticos.
2. `prelabel`: ejecuta [`prelabel.sql`](prelabel.sql) en un almacén SQL. Llama a `ai_query` sobre el endpoint `<app-name>-epp` y guarda cada respuesta, o su error, en `<prefijo>_prelabels`. Solo corre con `scenario=epp`.
3. `tasks`: lee esa tabla y arma los lotes de Label Studio, de menor a mayor confianza.

El parámetro `scenario` decide qué lote actualizar. Sin endpoints de YOLOE, usen `controls` o `epp`:

- `controls`: funciona sin endpoints. Conserva las tareas del lote EPP y añade `obra_02`, `obra_03` y `obra_05` sin predicciones.
- `epp`: usa el detector EPP sobre los JPG de entrenamiento y una muestra por segundo del video. Omite fotogramas casi idénticos y añade los tres controles sin inferencia.
- `bobinas`: compara el texto `steel coil` con una caja de referencia usando YOLOE.
- `cunas`: usa YOLOE sobre la imagen completa y, si el manifiesto incluye un recorte, devuelve su máscara al encuadre original.
- `sam`: prepara las máscaras iniciales con YOLOE. La app consulta SAM al corregirlas.
- `all`: ejecuta los cuatro escenarios de visión. Requiere EPP y YOLOE.

El valor inicial es `epp`. Las imágenes reservadas no pasan por `ai_query`. La tabla `<prefijo>_prelabels` conserva las respuestas y errores de cada corrida (`batch_id`), y el job conserva los lotes previos si falla una inferencia.

En la app, abran el proyecto correspondiente y pulsen **Actualizar lote**. Para cambiar una referencia, dibujen una caja en **Referencias**, guárdenla y seleccionen **Usar como referencia** antes de repetir el escenario. El lote de pose usa los puntos incluidos en las muestras.

## Exportar y, si hace falta, entrenar

1. En Label Studio, revisen las regiones y pulsen **Submit**. Si quieren entrenar, ejecuten primero `prelabel` con `controls` o `epp` y actualicen el lote. Dibujen manualmente las cajas de los tres controles y revisen al menos una imagen de entrenamiento con objetos. En cada proyecto, pulsen **Actualizar lista** y **Exportar revisadas**.
2. Ejecuten el job `review`. La primera corrida con `train=false` solo exporta. No requiere pesos. Comprueben `controles_faltantes` e `incidencias` en `samples/revisiones/<run_id>/resumen.json` del volumen de intercambio.
3. Para ajustar EPP, suban el `yolo11m_safety.pt` verificado a `samples/weights/` del volumen de imágenes. Elijan `train=true` y un número positivo de épocas en `epochs` (por defecto, 3). El job vuelve a verificar el SHA-256 antes de cargar el modelo.

`review` lee exclusivamente las exportaciones de la app. Exige anotaciones enviadas con autor y descarta borradores, cancelaciones, predicciones y vistas inconclusas. Si hay varias revisiones, solo acepta una adjudicación `ground_truth`. Los controles con predicciones quedan excluidos. Sin cajas humanas en `train` y en cada control, el job omite el ajuste.

Cada corrida identifica el dataset con el ID de MLflow. La tabla `<prefijo>_dataset` conserva la partición, la ruta, el hash y las regiones por imagen. En `dataset/` encontrarán COCO y YOLO por proyecto, además de Pascal VOC para EPP. COCO conserva los huecos de las máscaras; YOLO puede rellenarlos o separar componentes. `iou_yolo` mide esa diferencia. El formato de pose admite un brazo por imagen.

El ajuste solo consume `images/train`, incluidos sus reflejos horizontales. El job comprueba que las escenas, clips y contenidos no crucen particiones. Compara la última época con el modelo base sobre los tres controles, con confianza mínima de 0,20 e intersección sobre unión mínima de 0,50. Registramos las métricas y el candidato en MLflow. `segunda_seleccion.json` propone imágenes pendientes para otra revisión. El candidato no recibe tráfico ni modifica el endpoint.

Los jobs, los endpoints y el almacenamiento generan costos independientes de la app. Si dejan de usar el pipeline, retiren los jobs y endpoints desde el workspace y revisen qué modelos, tablas y artefactos quieren conservar.

## Adoptar recursos que ya existen

Si los jobs, el modelo o el endpoint se crearon antes con otro método (por ejemplo, con los scripts anteriores `jobs.py` y `publish.py`), el instalador se detiene con el comando exacto, porque un despliegue los duplicaría. Asócienlos al bundle una sola vez, desde la raíz del repositorio y con las mismas variables que usa el instalador. El nombre de cada recurso se conserva, así que el despliegue siguiente los actualiza en el mismo lugar. No se pierden datos: los jobs solo guardan configuración y el modelo conserva sus versiones.

```bash
export BUNDLE_VAR_app_name=vision-lab BUNDLE_VAR_prefix=vision_lab BUNDLE_VAR_catalog=mi_catalogo \
  BUNDLE_VAR_schema=mi_esquema BUNDLE_VAR_warehouse_id=<id-del-almacen> BUNDLE_VAR_epp_version=<version-champion>
databricks bundle deployment bind prelabel <job_id> -t install --profile etiquetado --auto-approve
databricks bundle deployment bind review <job_id> -t install --profile etiquetado --auto-approve
databricks bundle deployment bind epp_model mi_catalogo.mi_esquema.vision_lab_epp -t install --profile etiquetado --auto-approve
databricks bundle deployment bind epp_endpoint vision-lab-epp -t install --profile etiquetado --auto-approve
```

Obtengan los `job_id` con `databricks jobs list --name "vision-lab - prelabel"`. Tras asociar, `install.py --dry-run` ya no debe mostrar `create` en esos recursos. El endpoint se actualiza en sitio; si usaban `--always-on`, repitan esa opción para no activar el escalado a cero.
