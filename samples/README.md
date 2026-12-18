# Muestras sintéticas para Label Studio

Las muestras incluyen 40 imágenes, un vídeo de ocho segundos y siete fotogramas del vídeo. Puedes probar los seis lotes sin ejecutar modelos. Cinco contienen predicciones locales con versiones `local-` y el lote `referencias` incluye cuatro tareas sin predicciones para dibujar cajas. Ninguno contiene anotaciones humanas.

## Prueba local sin red

Desde la raíz del repositorio, ejecuta con Python 3.9 o posterior:

```bash
python3 -m samples.seed --local-dir ./prueba --images catalogo.esquema.imagenes
```

El módulo usa solo la biblioteca estándar. En modo local crea `prueba/images/` y `prueba/exchange/` sin llamar a la CLI. Si omites `--images`, usa `catalog.schema.images` para las rutas de ejemplo.

```text
images/
  epp/obra_01.jpg ... obra_10.jpg
  samples/
    manifest.json
    batches/{pose,referencias,epp,bobinas,cunas,sam}.json
    epp/{01.jpg ... 04.jpg,obra.mp4}
    bobinas/01.jpg ... 10.jpg
    cunas/01.jpg ... 12.jpg
    sam/01.jpg ... 04.jpg
    frames/nvr_*.jpg
exchange/
  samples/references/{bobina_acero_v1,cuna_rueda_v1}.json
```

El manifiesto enumera las 40 imágenes y conserva la escena, la partición y el SHA-256 de cada una. Los fotogramas aparecen en el lote `epp`. Las dos referencias iniciales usan las cajas `[x1, y1, x2, y2]` en píxeles de `bobinas_01` y `cunas_01`.

## Copia a volúmenes

El instalador importa la función con `from samples.seed import seed` y la ejecuta con `seed(profile, images, exchange)`. Usa un perfil de la CLI con permiso de escritura en los dos volúmenes existentes. Pasa ambos nombres como `catálogo.esquema.volumen`.

El módulo sustituye `{images}` por el nombre del volumen de imágenes con barras. El manifiesto usa `/Volumes/` y las URL de Label Studio usan `/vol/`, incluso en las referencias que guarda en `exchange`. La CLI usa `dbfs:/Volumes/` para copiar desde una carpeta temporal.

Puedes repetir la carga para completar archivos ausentes. Tanto la prueba local como la copia a volúmenes conservan los archivos existentes, incluidas las referencias que hayas cambiado. Para probar otro prefijo local, usa una carpeta nueva.
