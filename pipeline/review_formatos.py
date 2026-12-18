"""Convierte revisiones a COCO, YOLO y Pascal VOC sin red ni acceso al workspace."""

import json
import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml


PUNTOS = ("Hombro", "Codo", "Muñeca")
TIPOS = {"epp": "rectanglelabels", "pose": "keypointlabels",
         "bobinas": "brushlabels", "cunas": "brushlabels", "sam": "brushlabels"}


def clases_epp(nombres):
    """El orden de las clases proviene del checkpoint, no del XML de Label Studio."""
    etiquetas = {"person": "Persona", "hat": "Casco", "nohat": "Sin casco",
                 "vest": "Chaleco", "novest": "Sin chaleco"}
    claves = ["".join(c for c in nombres[i].casefold() if c.isalnum()) for i in range(len(nombres))]
    if len(claves) != len(etiquetas) or set(claves) != set(etiquetas):
        raise ValueError(f"El detector debe contener las cinco clases de EPP: {nombres}")
    return [etiquetas[k] for k in claves]


def mascara_ls(rle, ancho, alto):
    """RLE de BrushLabels (RGBA por filas). Valida el tamaño antes de reservar memoria."""
    datos = bytes(rle)
    if len(datos) < 7 or int.from_bytes(datos[:4], "big") != ancho * alto * 4:
        raise ValueError("Las dimensiones del RLE de Label Studio no coinciden con la imagen")
    bits = np.unpackbits(np.frombuffer(datos, dtype=np.uint8))
    posicion = 32

    def leer(n):
        nonlocal posicion
        posicion += n
        if posicion > len(bits):
            raise ValueError("RLE de Label Studio truncado")
        return int.from_bytes(np.packbits(bits[posicion - n:posicion]), "big") >> (-n % 8)

    if leer(5) + 1 != 8:
        raise ValueError("BrushLabels requiere canales de 8 bits")
    largos = [leer(4) + 1 for _ in range(4)]
    rgba = np.empty(ancho * alto * 4, dtype=np.uint8)
    inicio = 0
    while inicio < rgba.size:
        repetido = leer(1)
        fin = inicio + 1 + leer(largos[leer(2)])
        if fin > rgba.size:
            raise ValueError("Corrida RLE fuera de la imagen")
        if repetido:
            rgba[inicio:fin] = leer(8)
        else:
            cantidad = 8 * (fin - inicio)
            if posicion + cantidad > len(bits):
                raise ValueError("RLE de Label Studio truncado")
            rgba[inicio:fin] = np.packbits(bits[posicion:posicion + cantidad])
            posicion += cantidad
        inicio = fin
    return (rgba.reshape(alto, ancho, 4)[:, :, 3] > 0).astype(np.uint8)


def _segmentacion(mascara):
    # COCO sin comprimir: corridas por columnas, empezando por el fondo.
    plano = mascara.ravel(order="F")
    cambios = np.flatnonzero(np.diff(plano)) + 1
    cuentas = np.diff(np.r_[0, cambios, plano.size]).tolist()
    if plano[0]:
        cuentas.insert(0, 0)
    return {"size": list(mascara.shape), "counts": cuentas}


def _mascara_coco(segmentacion):
    cuentas = segmentacion["counts"]
    valores = np.arange(len(cuentas), dtype=np.uint8) % 2
    return np.repeat(valores, cuentas).reshape(segmentacion["size"], order="F")


def _punto(valor, ancho, alto):
    x, y = float(valor["x"]), float(valor["y"])
    if not (0 <= x <= 100 and 0 <= y <= 100):
        raise ValueError(f"Coordenadas fuera de la imagen: {x}, {y}")
    return x * ancho / 100, y * alto / 100


def _mascara_region(valor, ancho, alto):
    if "brushlabels" in valor:
        return mascara_ls(valor["rle"], ancho, alto)
    puntos = np.asarray(valor["points"], dtype=float)
    if (puntos.ndim != 2 or puntos.shape[1] != 2 or len(puntos) < 3
            or not np.all((puntos >= 0) & (puntos <= 100))):
        raise ValueError("Polígono fuera de la imagen o incompleto")
    pixeles = np.rint(puntos * [ancho, alto] / 100)
    pixeles = np.minimum(pixeles, [ancho - 1, alto - 1]).astype(np.int32)
    if cv2.contourArea(pixeles) == 0:
        raise ValueError("Polígono sin área")
    return cv2.fillPoly(np.zeros((alto, ancho), np.uint8), [pixeles], 1)


def _objetos(resultado, proyecto, clases, ancho, alto, espejo):
    puntos = {}
    permitidos = {TIPOS[proyecto]}
    if "brushlabels" in permitidos:
        permitidos.add("polygonlabels")
    for region in resultado:
        tipo = region["type"].lower()
        if tipo == "choices":
            continue
        valor = region["value"]
        if tipo not in permitidos or len(valor[tipo]) != 1:
            raise ValueError(f"Región incompatible con {proyecto}: {tipo}")
        if region.get("image_rotation", 0) or valor.get("rotation", 0):
            raise ValueError("La exportación requiere regiones e imágenes sin rotación")
        if (region.get("original_width", ancho), region.get("original_height", alto)) != (ancho, alto):
            raise ValueError("Las dimensiones de Label Studio no coinciden con la imagen")
        nombre = valor[tipo][0]
        if tipo == "keypointlabels":
            if nombre not in PUNTOS or nombre in puntos:
                raise ValueError(f"Punto desconocido o repetido: {nombre}. Solo se admite un brazo")
            x, y = _punto(valor, ancho, alto)
            puntos[nombre] = [ancho - x if espejo else x, y, 2]
            continue
        objeto = {"category_id": clases.index(nombre) + 1, "iscrowd": 0}
        if tipo == "rectanglelabels":
            x, y = _punto(valor, ancho, alto)
            w, h = float(valor["width"]) * ancho / 100, float(valor["height"]) * alto / 100
            if not (w > 0 and h > 0 and x + w <= ancho + 1e-5 and y + h <= alto + 1e-5):
                raise ValueError("Caja vacía o fuera de la imagen")
            objeto.update(bbox=[max(0, ancho - x - w) if espejo else x, y, w, h], area=w * h)
        else:
            mascara = _mascara_region(valor, ancho, alto)
            if espejo:
                mascara = cv2.flip(mascara, 1)
            if not mascara.any():
                raise ValueError("Máscara vacía: confirma la ausencia por separado")
            objeto.update(bbox=list(cv2.boundingRect(mascara)), area=int(mascara.sum()),
                          segmentation=_segmentacion(mascara))
        yield objeto

    if puntos:
        xs, ys, _ = zip(*puntos.values())
        x, y = max(0, min(xs) - 1), max(0, min(ys) - 1)
        w, h = min(ancho, max(xs) + 1) - x, min(alto, max(ys) + 1) - y
        yield {"category_id": 1, "iscrowd": 0, "bbox": [x, y, w, h], "area": w * h,
               "keypoints": sum((puntos.get(k, [0, 0, 0]) for k in PUNTOS), []),
               "num_keypoints": len(puntos)}


def solapamiento(foto, objetos, predicciones, clases):
    """IoU por clase y versión frente a la revisión; no distingue instancias fusionadas."""
    ancho, alto = foto["width"], foto["height"]
    for indice, clase in enumerate(clases, 1):
        manual = np.zeros((alto, ancho), np.uint8)
        for objeto in objetos:
            if objeto["category_id"] == indice:
                manual |= _mascara_coco(objeto["segmentation"])
        for pred in predicciones:
            if not isinstance(pred.get("result"), list):
                continue
            propuesta = np.zeros_like(manual)
            for region in pred["result"]:
                valor = region["value"]
                if valor.get("brushlabels", valor.get("polygonlabels")) == [clase]:
                    propuesta |= _mascara_region(valor, ancho, alto)
            union = (manual | propuesta).sum()
            if union:
                yield {"modelo": pred["model_version"], "clase": clase,
                       "iou": float((manual & propuesta).sum() / union)}


def _yolo(objeto, ancho, alto):
    clase = objeto["category_id"] - 1
    if "segmentation" in objeto:
        mascara = _mascara_coco(objeto["segmentation"])
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        reconstruida = np.zeros_like(mascara, order="C")
        for contorno in contornos:
            if cv2.contourArea(contorno) > 0:
                cv2.fillPoly(reconstruida, [contorno], 1)
                yield [clase, *(contorno.reshape(-1, 2) / [ancho, alto]).ravel().tolist()]
        objeto["iou_yolo"] = float((mascara & reconstruida).sum() / (mascara | reconstruida).sum())
        return
    x, y, w, h = objeto["bbox"]
    fila = [clase, (x + w / 2) / ancho, (y + h / 2) / alto, w / ancho, h / alto]
    puntos = objeto.get("keypoints", [])
    for i in range(0, len(puntos), 3):
        fila.extend([puntos[i] / ancho, puntos[i + 1] / alto, puntos[i + 2]])
    yield fila


def _voc(ruta, nombre, ancho, alto, objetos, clases):
    raiz = ET.Element("annotation")
    ET.SubElement(raiz, "filename").text = nombre
    tamano = ET.SubElement(raiz, "size")
    for clave, valor in zip(("width", "height", "depth"), (ancho, alto, 3)):
        ET.SubElement(tamano, clave).text = str(valor)
    for objeto in objetos:
        nodo = ET.SubElement(raiz, "object")
        ET.SubElement(nodo, "name").text = clases[objeto["category_id"] - 1]
        caja = ET.SubElement(nodo, "bndbox")
        x, y, w, h = objeto["bbox"]
        # Pascal VOC usa límites inclusivos y origen 1.
        limites = (math.floor(x) + 1, math.floor(y) + 1,
                   min(ancho, math.ceil(x + w)), min(alto, math.ceil(y + h)))
        for clave, valor in zip(("xmin", "ymin", "xmax", "ymax"), limites):
            ET.SubElement(caja, clave).text = str(valor)
    ET.ElementTree(raiz).write(ruta, encoding="utf-8", xml_declaration=True)


def exportar(raiz, coco, proyecto, particion, clases, imagen, resultado, espejo=False):
    """Añade una imagen y devuelve su ficha COCO y sus objetos para Delta."""
    alto, ancho = imagen.shape[:2]
    objetos = list(_objetos(resultado, proyecto, clases, ancho, alto, espejo))
    indice = len(coco["images"]) + 1
    nombre = f"{indice:05d}"
    foto = raiz / "images" / particion / f"{nombre}.png"
    txt = raiz / "labels" / particion / f"{nombre}.txt"
    for archivo in (foto, txt):
        archivo.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(foto), cv2.flip(imagen, 1) if espejo else imagen):
        raise OSError(f"No pude guardar {foto}")
    lineas = []
    for objeto in objetos:
        objeto.update(id=len(coco["annotations"]) + 1, image_id=indice)
        coco["annotations"].append(objeto)
        filas = list(_yolo(objeto, ancho, alto))
        if "segmentation" in objeto:
            objeto["componentes_yolo"] = len(filas)
        lineas.extend(filas)
    txt.write_text("".join(" ".join(map(str, fila)) + "\n" for fila in lineas), encoding="utf-8")
    if proyecto == "epp":
        xml = raiz / "voc" / particion / f"{nombre}.xml"
        xml.parent.mkdir(parents=True, exist_ok=True)
        _voc(xml, foto.name, ancho, alto, objetos, clases)
    ficha = {"id": indice, "width": ancho, "height": alto, "file_name": foto.relative_to(raiz).as_posix()}
    coco["images"].append(ficha)
    return ficha, objetos


def cerrar_exportacion(raiz, proyecto, clases, particiones):
    config = {"names": clases}
    for particion in particiones:
        clave = {"train": "train", "eval": "val"}.get(particion, "test")
        config[clave] = f"images/{particion}"
    categorias = [{"id": i + 1, "name": c} for i, c in enumerate(clases)]
    if proyecto == "pose":
        categorias[0].update(keypoints=list(PUNTOS), skeleton=[[1, 2], [2, 3]])
        config.update(kpt_shape=[3, 3], flip_idx=[0, 1, 2])
    (raiz / "data.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    for particion, coco in particiones.items():
        coco["categories"] = categorias
        archivo = raiz / f"coco_{particion}.json"
        archivo.write_text(json.dumps(coco, ensure_ascii=False, allow_nan=False), encoding="utf-8")
