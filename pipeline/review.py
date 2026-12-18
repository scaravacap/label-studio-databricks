"""Materializa las revisiones exportadas y, bajo demanda, ajusta un candidato de EPP."""

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote

import cv2

import review_epp as epp
from config import CHECKPOINTS, CONTROLS, checked, controls, sha256
from review_formatos import TIPOS, cerrar_exportacion, clases_epp, exportar, solapamiento


# El orden del checkpoint permite exportar sin descargar pesos. Antes de entrenar lo verificamos.
CLASES = clases_epp(["hat", "nohat", "novest", "person", "vest"])
ESQUEMA = """
version STRING, proyecto STRING, id_imagen STRING, escena STRING, particion STRING,
aumento STRING, original STRING, sha256 STRING, imagen STRING, ancho INT, alto INT,
clases_json STRING, objetos_json STRING, anotacion_json STRING, predicciones_json STRING
"""


def _json(valor):
    return json.dumps(valor, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _leer(ruta):
    valor = json.loads(ruta.read_text(encoding="utf-8"))
    if not isinstance(valor, list):
        raise ValueError(f"Esperaba un arreglo JSON en {ruta}")
    return valor


def _grupos(ficha):
    yield "escena", ficha["scene"]
    for clave in ("clip_id", "clip"):
        if ficha.get(clave):
            yield "clip", ficha[clave]
    yield "contenido", ficha["sha256"]


def _ruta(datos):
    return Path(unquote(datos["image"]).replace("/vol/", "/Volumes/", 1))


def _inventario(root):
    imagenes = _leer(root / "manifest.json")
    controls(imagenes, root.parent)
    yield from imagenes
    # Los fotogramas del clip nacen después del manifiesto de JPG.
    lote = root / "batches/epp.json"
    if not lote.is_file():
        return
    conocidas = {i["path"] for i in imagenes}
    for tarea in _leer(lote):
        datos = tarea["data"]
        ruta = _ruta(datos)
        if ruta.parent != root / "frames" or str(ruta) in conocidas:
            continue
        if (not re.fullmatch(r"nvr_\d+\.jpg", ruta.name) or datos["frame_id"] != ruta.stem
                or datos["scene"] != "obra.mp4"):
            raise ValueError(f"Fotograma no reconocido en el lote de EPP: {ruta}")
        yield {"id": ruta.stem, "group": "epp", "split": "train", "path": str(ruta),
               "scene": "obra.mp4", "time_ms": datos.get("time_ms")}


def _manifiesto(root):
    fichas, ids, particiones = {}, set(), {}
    for ficha in _inventario(root):
        ruta = Path(ficha["path"])
        if ruta.suffix.lower() != ".jpg" or ruta in fichas or ficha["id"] in ids:
            raise ValueError(f"Imagen inválida o duplicada: {ruta}")
        if not ficha.get("scene") or ficha["split"] not in {"train", "eval", "reference", "batch", "interactive"}:
            raise ValueError(f"Escena o partición inválida: {ruta}")
        huella = sha256(ruta)
        if ficha.get("sha256", huella) != huella:
            raise ValueError(f"La imagen cambió desde la creación del manifiesto: {ruta}")
        ficha.update(sha256=huella)
        for grupo in _grupos(ficha):
            if particiones.setdefault(grupo, ficha["split"]) != ficha["split"]:
                raise ValueError(f"Fuga entre particiones por {grupo[0]}: {ficha['id']}")
        fichas[ruta] = ficha
        ids.add(ficha["id"])
    return fichas


def revision(tarea):
    """Exige un envío humano identificable y, si hay varios, una sola adjudicación."""
    humanas = []
    for a in tarea.get("annotations") or []:
        autor = a.get("completed_by")
        if isinstance(autor, dict):
            autor = autor.get("id")
        if type(autor) is not int or autor <= 0 or not isinstance(a.get("result"), list):
            continue
        if any(a.get(k) for k in ("was_cancelled", "skipped", "is_draft", "is_auto", "model_version")):
            continue
        if str(a.get("origin")).casefold() in {"prediction", "model", "automatic"}:
            continue
        humanas.append(a)
    if not humanas:
        return None, "Sin revisión humana"
    if len(humanas) > 1:
        humanas = [a for a in humanas if a.get("ground_truth") is True]
        if len(humanas) != 1:
            return None, "Revisiones múltiples sin adjudicar"
    elegida = humanas[0]
    etiquetas = [r for r in elegida["result"] if r["type"].lower() != "choices"]
    opciones = {opcion.casefold() for r in elegida["result"] if r["type"].lower() == "choices"
                for opcion in r["value"]["choices"]}
    if any("inconclus" in o or "no visible" in o for o in opciones):
        return None, "Vista inconclusa"
    negativa = "ausencia confirmada" in opciones
    if not etiquetas and not negativa:
        return None, "Resultado vacío sin ausencia confirmada"
    if etiquetas and negativa:
        return None, "Revisión contradictoria"
    return elegida, None


def preparar(root, intercambio, local, destino, version):
    fichas = _manifiesto(root)
    grupos_revisados = set()
    filas, incidencias, controles, mascaras = [], [], [], []
    positivos = Counter()
    faltantes = CONTROLS.copy()
    for proyecto, tipo in TIPOS.items():
        categorias = CLASES if proyecto == "epp" else ["Persona"] if proyecto == "pose" else ["Bobina", "Cuña"]
        particiones = defaultdict(lambda: {"images": [], "annotations": []})
        archivo = intercambio / "exports" / f"{proyecto}.json"
        vistas = set()
        for tarea in _leer(archivo) if archivo.is_file() else []:
            datos = tarea["data"]
            ruta = _ruta(datos)
            if ruta in vistas:
                raise ValueError(f"Tarea duplicada en {proyecto}: {ruta}")
            vistas.add(ruta)
            ficha = fichas.get(ruta)
            if not ficha or ficha["id"] != datos.get("frame_id"):
                raise ValueError(f"Imagen fuera del manifiesto o ID distinto: {ruta}")
            particion = ficha["split"]
            if particion == "reference":
                continue
            if ficha["group"] != ("epp" if proyecto == "pose" else proyecto):
                raise ValueError(f"La imagen {ruta} no pertenece a {proyecto}")
            anotacion, motivo = revision(tarea)
            predicciones = tarea.get("predictions") or []
            if proyecto == "epp" and particion == "eval" and predicciones:
                motivo = "Control con predicciones"
            if motivo:
                incidencias.append({"proyecto": proyecto, "imagen": ficha["id"], "motivo": motivo})
                continue
            resultado = anotacion["result"]
            imagen = cv2.imread(str(ruta))
            if imagen is None:
                raise ValueError(f"Imagen ilegible: {ruta}")
            if proyecto == "epp":
                grupos_revisados.update(_grupos(ficha))
            for espejo in ([False, True] if particion == "train" else [False]):
                foto, objetos = exportar(local / proyecto, particiones[particion], proyecto, particion,
                                         categorias, imagen, resultado, espejo)
                relativo = Path(proyecto) / foto["file_name"]
                filas.append((version, proyecto, str(ficha["id"]), str(ficha["scene"]), particion,
                              "espejo" if espejo else "original", str(ruta), ficha["sha256"],
                              str(destino / relativo), foto["width"], foto["height"], _json(categorias),
                              _json(objetos), _json({"result": resultado}), _json(predicciones)))
                if proyecto == "epp" and not espejo:
                    positivos[particion] += len(objetos)
                    if particion == "eval" and objetos:
                        controles.append((local / relativo, objetos))
                        faltantes.discard(ficha["id"])
                if tipo == "brushlabels" and not espejo:
                    for medida in solapamiento(foto, objetos, predicciones, categorias):
                        mascaras.append({"proyecto": proyecto, "id": ficha["id"], **medida})
        if particiones:
            cerrar_exportacion(local / proyecto, proyecto, categorias, particiones)

    pendientes = [f for f in fichas.values() if f["group"] == "epp" and f["split"] in {"batch", "train"}
                  and grupos_revisados.isdisjoint(_grupos(f))]
    informe = {"incidencias": incidencias, "controles_faltantes": sorted(faltantes),
               "objetos_epp_originales": dict(positivos), "imagenes_pendientes": len(pendientes),
               "iou_mascaras_por_clase": mascaras, "filas": len(filas)}
    return filas, controles, pendientes, informe


def ajustar(root, local, destino, version, controles, pendientes, epocas, mlflow):
    nombre, huella = CHECKPOINTS["epp"]
    pesos = local / nombre
    copyfile(root / "weights" / nombre, pesos)
    checked(pesos, "epp")
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true",
                      YOLO_CONFIG_DIR=str(local / "yolo"), MPLCONFIGDIR=str(local / "mpl"))
    from ultralytics import YOLO, settings

    mlflow.log_params({"sha256_base": huella, "epocas": epocas, "dispositivo": "cpu",
                       "confianza": epp.CONFIANZA, "iou": epp.IOU, "tamano": epp.TAMANO})
    base = YOLO(str(pesos))
    if clases_epp(base.names) != CLASES:
        raise ValueError("Revisa el orden de las clases del modelo de EPP")
    # Evita que el callback cierre la corrida o publique métricas de train como eval.
    anterior = settings["mlflow"]
    settings.update({"mlflow": False})
    try:
        nuevos = epp.entrenar(YOLO(str(pesos)), local, epocas)
    finally:
        settings.update({"mlflow": anterior})
    candidato = YOLO(str(nuevos))
    metricas = epp.comparar(base, candidato, controles, CLASES, mlflow)
    seleccion = epp.segunda_seleccion(candidato, pendientes, CLASES, version)
    (destino / "metricas.json").write_text(_json(metricas))
    (destino / "segunda_seleccion.json").write_text(_json(seleccion))
    copyfile(nuevos, destino / "candidato.pt")
    mlflow.log_artifact(str(destino / "candidato.pt"))
    mlflow.log_dict(metricas, "metricas.json")
    return dict(estado="Candidato pendiente de revisión, sin promoción", sha256_candidato=sha256(nuevos),
                seleccionadas=len(seleccion), diferencia_f1=metricas["diferencia"]["global"]["f1"])


def ejecutar(spark, config, local, mlflow, version, train, epochs):
    root, intercambio = config.samples("images"), config.samples("exchange")
    tabla = config.table("dataset")
    destino = intercambio / "revisiones" / version
    dataset = local / "dataset"
    filas, controles, pendientes, resumen = preparar(root, intercambio, dataset, destino / "dataset", version)
    destino.mkdir(parents=True, exist_ok=False)
    mlflow.log_params({"version_dataset": version, "tabla": tabla, "clases": _json(CLASES), "train": train})
    # Los volúmenes no admiten todas las operaciones de metadatos de copytree/copy2.
    for origen in dataset.rglob("*"):
        if origen.is_file():
            copia = destino / "dataset" / origen.relative_to(dataset)
            copia.parent.mkdir(parents=True, exist_ok=True)
            copyfile(origen, copia)
    if filas:
        spark.createDataFrame(filas, schema=ESQUEMA).write.format("delta").mode("append").saveAsTable(tabla)
    resumen.update(version=version, salida=str(destino), tabla=tabla)
    if not train:
        resumen["estado"] = "Solo exportación" if filas else "Sin revisiones humanas utilizables"
    elif not resumen["objetos_epp_originales"].get("train") or resumen["controles_faltantes"]:
        resumen["estado"] = "Sin ajuste: faltan cajas humanas en train o controles por revisar"
    else:
        resumen.update(ajustar(root, local, destino, version, controles, pendientes, epochs, mlflow))
    mlflow.log_dict(resumen, "resumen.json")
    (destino / "resumen.json").write_text(_json(resumen))
    print(f"{resumen['estado']}. {len(filas)} filas. Resultados: {destino}")
    return resumen


def run(spark, config, experiment, *, train=False, epochs=3):
    import mlflow

    if epochs < 1:
        raise ValueError("Las épocas deben ser positivas")
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="revision-epp") as corrida, TemporaryDirectory() as temp:
        return ejecutar(spark, config, Path(temp), mlflow, corrida.info.run_id, train, epochs)
