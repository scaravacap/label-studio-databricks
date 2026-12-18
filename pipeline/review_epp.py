"""Ajuste y comparación de EPP en CPU. No modifica el registro ni los endpoints."""

from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import yaml

from review_formatos import clases_epp


CONFIANZA = 0.20
IOU = 0.50
TAMANO = 640


def entrenar(detector, directorio, epocas):
    # Ultralytics valida incluso con val=False. Su chequeo interno solo puede ver train.
    # El candidato siempre es la última época, nunca el mejor resultado sobre los controles.
    configuracion = directorio / "ajuste.yaml"
    nombres = [detector.names[i] for i in range(len(detector.names))]
    configuracion.write_text(yaml.safe_dump({
        "path": str(directorio / "dataset/epp"), "train": "images/train",
        "val": "images/train", "names": nombres,
    }), encoding="utf-8")
    detector.train(
        data=str(configuracion), epochs=epocas, imgsz=TAMANO, batch=2, device="cpu",
        workers=0, project=str(directorio / "ajuste"), name="epp", seed=42,
        amp=False, plots=False, val=False, cache=False, save=True, verbose=False,
        fliplr=0.0, mosaic=0.0, close_mosaic=0,
    )
    return Path(detector.trainer.last)


def _inferir(modelo, ruta):
    imagen = cv2.imread(str(ruta))
    if imagen is None:
        raise ValueError(f"Imagen ilegible: {ruta}")
    inicio = perf_counter()
    salida = modelo.predict(imagen, imgsz=TAMANO, conf=CONFIANZA, device="cpu",
                            verbose=False, save=False)[0]
    objetos = []
    for caja in salida.boxes:
        x, y, x2, y2 = caja.xyxy[0].tolist()
        objetos.append({"category_id": int(caja.cls.item()) + 1, "score": caja.conf.item(),
                        "bbox": [x, y, x2 - x, y2 - y]})
    return objetos, imagen.shape[:2], perf_counter() - inicio


def _iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    ancho = max(0, min(x + w, u + s) - max(x, u))
    alto = max(0, min(y + h, v + t) - max(y, v))
    interseccion = ancho * alto
    return interseccion / (w * h + s * t - interseccion)


def _contar(reales, detectados, clase):
    """Empareja uno a uno por confianza descendente para no premiar duplicados."""
    pendientes = [r["bbox"] for r in reales if r["category_id"] == clase]
    vp = fp = 0
    for pred in sorted(detectados, key=lambda p: -p["score"]):
        if pred["category_id"] != clase:
            continue
        ious = [_iou(pred["bbox"], caja) for caja in pendientes]
        if ious and max(ious) >= IOU:
            pendientes.pop(ious.index(max(ious)))
            vp += 1
        else:
            fp += 1
    return vp, fp, len(pendientes)


def _metricas(vp, fp, fn):
    return {
        "aciertos": vp, "falsos_positivos": fp, "omisiones": fn, "objetos_control": vp + fn,
        "precision": vp / (vp + fp) if vp + fp else None,
        "sensibilidad": vp / (vp + fn) if vp + fn else None,
        "f1": 2 * vp / (2 * vp + fp + fn) if vp + fp + fn else None,
    }


def evaluar(modelo, controles, clases):
    if clases_epp(modelo.names) != clases:
        raise ValueError("El candidato cambió el orden de las clases de EPP")
    conteos = {c: [0, 0, 0] for c in clases}
    tiempos = []
    for ruta, reales in controles:
        detectados, _, segundos = _inferir(modelo, ruta)
        tiempos.append(segundos)
        for i, nombre in enumerate(clases, 1):
            valores = _contar(reales, detectados, i)
            conteos[nombre] = [a + b for a, b in zip(conteos[nombre], valores)]
    por_clase = {c: _metricas(*valores) for c, valores in conteos.items()}
    por_clase["global"] = _metricas(*map(sum, zip(*conteos.values())))
    por_clase["global"].update(imagenes=len(controles), mediana_segundos=median(tiempos))
    return por_clase


def comparar(modelo_base, candidato, controles, clases, mlflow):
    informe = {}
    for version, detector in (("base", modelo_base), ("candidato", candidato)):
        informe[version] = evaluar(detector, controles, clases)
    informe["diferencia"] = {
        clase: {k: valor - informe["base"][clase][k] for k, valor in metricas.items()
                if valor is not None and informe["base"][clase][k] is not None}
        for clase, metricas in informe["candidato"].items()
    }
    for version, grupos in informe.items():
        mlflow.log_metrics({
            f"{version}.{grupo.lower().replace(' ', '_')}.{k}": valor
            for grupo, metricas in grupos.items()
            for k, valor in metricas.items() if valor is not None
        })
    return informe


def priorizar(tareas, limite):
    """Un turno por escena antes de repetir y un cupo de auditoría de alta confianza."""
    orden = sorted(tareas, key=lambda t: (-t["data"]["incertidumbre"], t["data"]["image"]))
    auditoria = next((t for t in reversed(orden) if t["data"]["score"] >= 0.85), None)
    cupo = limite - int(auditoria is not None and limite > 1)
    seleccion = []
    while orden and len(seleccion) < cupo:
        escenas = set()
        resto = []
        for tarea in orden:
            if tarea is auditoria and limite > 1:
                continue
            escena = tarea["data"]["scene"]
            if escena in escenas:
                resto.append(tarea)
            elif len(seleccion) < cupo:
                seleccion.append(tarea)
                escenas.add(escena)
        orden = resto
    if auditoria is not None and limite > 1:
        auditoria["data"]["reason"] = "Auditoría de alta confianza"
        seleccion.append(auditoria)
    return seleccion


def segunda_seleccion(candidato, pendientes, clases, version, limite=5):
    tareas = []
    for ficha in pendientes:
        objetos, (alto, ancho), _ = _inferir(candidato, ficha["path"])
        resultado = []
        for i, objeto in enumerate(objetos):
            x, y, w, h = objeto["bbox"]
            valor = {"x": x * 100 / ancho, "y": y * 100 / alto, "width": w * 100 / ancho,
                     "height": h * 100 / alto, "rotation": 0,
                     "rectanglelabels": [clases[objeto["category_id"] - 1]]}
            resultado.append({"id": f"epp{i}", "type": "rectanglelabels", "value": valor,
                              "from_name": "label", "to_name": "image", "score": objeto["score"],
                              "original_width": ancho, "original_height": alto, "image_rotation": 0})
        confianza = min((o["score"] for o in objetos), default=0.0)
        incertidumbre = max((1 - abs(2 * o["score"] - 1) for o in objetos), default=1.0)
        motivo = ("Confianza cercana a 0,5" if incertidumbre >= 0.8 else "Diversidad de escenas")
        if not objetos:
            motivo = "Posible omisión: sin detecciones, requiere revisión humana"
        datos = {"frame_id": ficha["id"], "image": ficha["path"].replace("/Volumes/", "/vol/", 1),
                 "scene": ficha["scene"], "score": confianza, "reason": motivo,
                 "incertidumbre": incertidumbre, "time_ms": ficha.get("time_ms")}
        tareas.append({"data": datos, "predictions": [{"model_version": f"candidato:{version}",
                                                       "score": confianza, "result": resultado}]})
    return priorizar(tareas, limite)
