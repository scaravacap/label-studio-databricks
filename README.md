# Label Studio en Databricks Apps

Etiqueten imágenes de Unity Catalog desde Label Studio Community. Lakebase Postgres conserva los proyectos, las cuentas y las anotaciones cuando detienen la app.

Para la primera prueba incluimos **40 imágenes sintéticas, un video y seis lotes con 37 tareas**. Pueden revisar cajas, máscaras y puntos clave sin desplegar modelos ni entrenar nada.

## Requisitos

- Git, Python 3.11 o posterior y [Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install) **1.25.0 o posterior**. Comprueben la versión con `databricks version`. El instalador usa la biblioteca estándar de Python.
- Un workspace con Databricks Apps, Lakebase Autoscaling y Unity Catalog disponibles en la región. La app necesita acceso a PyPI para instalar sus dependencias.
- Un catálogo y un esquema existentes con almacenamiento administrado. Necesitan `USE CATALOG`, `USE SCHEMA`, `CREATE VOLUME` y permiso para conceder los dos privilegios de uso a la identidad de la app.
- Permiso para crear Apps, proyectos de Lakebase y ámbitos de secretos de Databricks. Usen una cuenta de usuario con correo electrónico.

**Costos:** la app, Lakebase y el almacenamiento pueden generar cargos. El mismo DAB declara los jobs `prelabel` y `review`, el modelo EPP y su endpoint, pero ni el instalador ni el despliegue ejecutan los jobs. El job `prelabel` usa un almacén SQL existente y el endpoint consume CPU mientras está activo. No se crean GPU ni almacenes.

## Instalación

### 1. Clonen el repositorio e inicien sesión

Copien la URL de su workspace, sin la ruta del navegador. Sustituyan `https://mi-workspace` por esa URL.

```bash
git clone https://github.com/scaravacap/label-studio-databricks.git
cd label-studio-databricks
databricks auth login --host https://mi-workspace --profile etiquetado
```

### 2. Ejecuten el instalador

Cambien `mi_catalogo` y `mi_esquema` por los nombres de ustedes. Elijan un nombre de app disponible también en Lakebase, de 3 a 30 caracteres, con letras minúsculas, números y guiones. Empiecen con una letra y terminen con una letra o un número.

```bash
python3 install.py --profile etiquetado --catalog mi_catalogo --schema mi_esquema --app-name vision-lab
```

La primera vez, escriban dos veces una contraseña nueva de al menos 12 caracteres. Guárdenla en su gestor de contraseñas. El instalador la envía a Databricks Secrets por entrada estándar y prepara una clave independiente para Django.

El script valida y despliega el [Databricks Asset Bundle (DAB)](databricks.yml), carga las muestras y ejecuta la app. Al confirmar `RUNNING`, imprime la URL, el usuario inicial y los nombres de ambos volúmenes.

Opciones que pueden añadir al mismo comando:

- `--dry-run`: valida el DAB y muestra el plan sin crear recursos. No comprueba todos los permisos de creación.
- `--admin-email correo@ejemplo.org`: elige el usuario inicial de Label Studio. Por defecto usa el correo del perfil.
- `--warehouse-id`: almacén SQL que ejecuta `prelabel`. Por defecto, el primero serverless. Sin ninguno, el instalador omite el job `prelabel`; repitan esta opción en cada instalación.
- `--always-on`: el endpoint EPP no escala a cero. Úsenlo en demos en vivo.
- `--skip-samples`: omite la copia de ejemplos. Si el volumen está vacío, empiecen con [sus propias imágenes](#usar-sus-propias-imágenes).
- `--epp-endpoint`, `--yoloe-endpoint` y `--sam-endpoint`: conectan [Smart Select](#smart-select) a los modelos que ustedes elijan. Necesitan permiso para conceder `CAN_QUERY` a la app.

### 3. Revisen una imagen y comprueben el resultado

1. Abran la URL de la app. Identifíquense en Databricks y luego en Label Studio con el correo y la contraseña del paso anterior.
2. En **Projects**, pulsen **Demos de preetiquetado** o abran la URL de la app con `/demos` al final.
3. Elijan **EPP** (equipo de protección personal) y pulsen **Abrir lote preetiquetado**. La app crea el proyecto con las clases y el editor configurados.
4. Pulsen **Revisar en Label Studio**, ajusten una caja y guarden con **Submit**. Regresen a la pestaña anterior y pulsen **Actualizar lista**.
5. Pulsen **Exportar revisadas**. En **Catalog Explorer**, abran `mi_catalogo.mi_esquema.vision_lab_exchange` y comprueben que existe `samples/exports/epp.json`.

La exportación actualiza el JSON del lote con las imágenes revisadas. Cada tarea distingue las anotaciones humanas de las predicciones. **Actualizar lote** incorpora las predicciones nuevas sin borrar las revisiones.

## Usar sus propias imágenes

1. En **Catalog Explorer**, abran `mi_catalogo.mi_esquema.vision_lab_images`. Creen la carpeta `fotos` y suban algunos JPG o PNG.
2. En Label Studio, elijan **Create Project**. En **Labeling Setup**, elijan **Object Detection with Bounding Boxes**, definan sus clases y guarden. Si usan XML propio, el campo de imagen debe ser `value="$image"`.
3. Abran ese proyecto y pulsen **Importar desde Unity Catalog** o **Unity Catalog** junto a **Import**. También pueden abrir `/volumes` y seleccionar el proyecto.
4. Escriban `fotos` como subcarpeta y pulsen **Importar**. Abran el proyecto para etiquetar. El importador omite rutas ya registradas y lee hasta 5.000 imágenes por carpeta y operación.

Cada tarea guarda una ruta, así que mantengan los originales en el volumen. El disco local de la app es temporal. Para sus propios proyectos usen **Export** en Label Studio. El botón **Exportar revisadas** y el pipeline de ejemplo corresponden a los lotes de `/demos`.

## Smart Select

**Smart Select** aparece en la barra inferior del editor de Label Studio, junto a los controles de envío. Consulta Databricks Model Serving para la imagen abierta. Para usarlo, [conecten al menos un endpoint compatible](pipeline/README.md#conectar-smart-select-al-editor). La instalación básica solo incluye los lotes precalculados.

1. Abran un JPG o PNG de Unity Catalog de hasta 16 megapíxeles. Pulsen **Smart Select** para ver las propuestas y la confianza de cada una.
2. Desmarquen las regiones que no quieran conservar. Si configuraron SAM 2, elijan una clase y hagan clic dentro de un objeto para añadir otra región.
3. Pulsen **Aplicar selección**. Si el editor ya tiene regiones, el botón **Crear anotación** abre otra anotación por defecto. Marquen **Añadir a la anotación actual** solo si quieren combinar los resultados.
4. Ajusten las regiones en el editor y pulsen **Submit** o **Update**. **Cancelar** descarta la vista previa sin modificar la tarea. Si el modelo estaba inactivo, usen **Reintentar**.

Los nombres de las clases en **Labeling Setup** determinan qué modelo puede proponer regiones:

- **YOLO EPP** detecta cajas de `Persona`, `Casco`, `Sin casco`, `Chaleco` y `Sin chaleco`.
- **YOLOE** busca `Bobina` y `Cuña` con las referencias del volumen de intercambio. Si falta la referencia de bobina, intenta buscar `steel coil` por texto.
- **SAM 2** delimita el objeto que ustedes señalan. Para clases propias, por ejemplo `Contenedor`, elijan el nombre y marquen un punto por objeto. SAM no deduce la clase.

Para conservar huecos usen `BrushLabels`. Con `PolygonLabels` usamos el contorno exterior principal y con `RectangleLabels`, la caja. Smart Select no genera puntos clave y excluye los tres controles de evaluación de EPP. Cada consulta puede generar cargos.

## Qué pueden probar

- **EPP:** revisen personas, cascos y chalecos en fotos y fotogramas. Abran el ejercicio de puntos clave para marcar hombro, codo y muñeca.
- **Bobinas:** comparen la búsqueda por texto con una referencia visual. Revisen el hueco central de cada máscara.
- **Cuñas:** comparen la escena completa con un recorte de la rueda. Distingan una ausencia confirmada de una vista inconclusa.
- **SAM 2:** editen las máscaras precalculadas en Label Studio. El botón **Corregir con SAM** solo aparece al configurar un endpoint. Cada clic envía la imagen y el punto a ese modelo.

Los lotes incluyen [muestras y predicciones precalculadas](samples/README.md). Las métricas de estas escenas sintéticas no estiman la precisión en imágenes reales.

Para procesar el video con Lakeflow Jobs, invocar modelos con `ai_query`, guardar revisiones en Delta y ajustar un candidato con MLflow, sigan la [guía del pipeline opcional](pipeline/README.md). Incluye exportaciones COCO y YOLO, además de Pascal VOC para las cajas de EPP. Los pesos de terceros tienen licencias propias y no forman parte del repositorio.

## Datos y acceso

Para `vision-lab`, el [bundle](resources/storage.yml) crea un proyecto Lakebase `vision-lab` y dos volúmenes administrados. Los jobs [`prelabel`](resources/prelabel.yml) y [`review`](resources/jobs.yml), el [modelo](resources/model.yml) y el [endpoint](resources/serving.yml) del pipeline opcional viajan en el mismo bundle. Los nombres de los volúmenes sustituyen los guiones por guiones bajos.

- `vision_lab_images`: imágenes, video y lotes. La app solo lee. El instalador y el job opcional de preetiquetado escriben con la identidad de quien los ejecuta.
- `vision_lab_exchange`: referencias y exportaciones. La app puede leer y escribir. La ruta de imágenes `/vol/` excluye este volumen.
- Lakebase: Label Studio usa el esquema PostgreSQL `label_studio`, TLS y credenciales OAuth temporales. Si faltan los parámetros de Lakebase, el arranque falla para evitar guardar revisiones en un disco temporal.
- Databricks Secrets: el instalador administra el ámbito dedicado `ls-vision-lab-auth` fuera del DAB. Conserven sus claves al actualizar. No añadan otros secretos a ese ámbito.

**Acceso compartido:** otorguen `CAN_USE` sobre la app solo a personas autorizadas e invítenlas desde Label Studio. Cada persona usa su propia cuenta. Dos revisores pueden enviar anotaciones distintas y compararlas con **Compare All**. No hay edición simultánea de una misma anotación.

La app usa su propia identidad para leer las imágenes. Todos los usuarios autenticados de Label Studio pueden acceder a las imágenes del volumen de entrada, incluso si no tienen acceso directo en Unity Catalog. Usen un volumen exclusivo para ese grupo.

## Actualizar, detener y solucionar problemas

Para actualizar, repitan el comando con el mismo perfil, usuario, nombre, catálogo, esquema y opciones. El instalador conserva los secretos y omite los archivos de muestra existentes. La URL y la configuración de arranque se resuelven durante el despliegue; ejecuten `install.py` en lugar de desplegar el YAML por separado.

Para detener la app al terminar y volver a iniciarla cuando la necesiten:

```bash
databricks apps stop vision-lab --profile etiquetado
databricks apps start vision-lab --profile etiquetado
```

Ejecuten solo el comando que corresponda. Lakebase solicita la suspensión del cómputo tras cinco minutos de inactividad. El almacenamiento y los recursos opcionales tienen costos independientes. El bundle protege los volúmenes y Lakebase contra borrados. Antes de retirar la instalación, respalden las revisiones y revisen por separado la app, los dos volúmenes, Lakebase y el ámbito de secretos.

- **Nombre ocupado:** elijan otro `--app-name` para una instalación nueva. Para actualizar, utilicen el mismo usuario que hizo el despliegue.
- **Permiso denegado:** revisen los privilegios del instalador en el catálogo y el esquema. Para la app, comprueben sus recursos en **Apps > Resources** y los permisos de su identidad.
- **La app no inicia:** revisen **Deployments** y **Logs**. Comprueben que Lakebase tenga una rama predeterminada, la base `databricks_postgres` y un endpoint de escritura.
- **No aparecen las muestras:** si omitieron la carga inicial, repitan el comando sin `--skip-samples` y vuelvan a abrir el lote.

Para comprobar el código localmente, consulten las [pruebas sin workspace](tests/README.md).
