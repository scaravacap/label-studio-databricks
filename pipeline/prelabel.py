"""Fotogramas y JPG a predicciones de Label Studio mediante ai_query."""

import base64
import hashlib
import io
import json
import uuid
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np
from label_studio_sdk.converter.brush import mask2rle
from PIL import Image

from config import CONTROLS, controls, endpoint, sha256


def frames(root):
    """Muestrea el clip cada segundo y omite repeticiones cercanas."""
    folder = root / "frames"
    folder.mkdir(exist_ok=True)
    clip = root / "epp/obra.mp4"
    cap = cv2.VideoCapture(str(clip))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"No pude abrir {clip}")
        i, last = 0, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index, i = i, i + 1
            if index % max(1, round(fps)):
                continue
            tile = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
            if last is not None and cv2.absdiff(tile, last).mean() < 1:
                continue
            last = tile
            path = folder / f"nvr_{index:05d}.jpg"
            encoded, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not encoded:
                raise ValueError("Falló la conversión a JPEG")
            path.write_bytes(buf.tobytes())
            yield dict(id=path.stem, group="epp", scene=clip.name, split="train",
                       time_ms=round(index * 1000 / fps), path=str(path),
                       width=frame.shape[1], height=frame.shape[0])
        if last is None:
            raise ValueError("El video no produjo fotogramas")
    finally:
        cap.release()


def read_image(volume, uri):
    path = Path(unquote(uri).replace("/vol/", "/Volumes/", 1))
    if ".." in path.parts or not path.is_relative_to(volume) or path.suffix.lower() != ".jpg":
        raise ValueError("Imagen no permitida")
    return path.read_bytes()


def b64(data):
    return base64.b64encode(data).decode("ascii")


def requests_for(volume, rows, refs):
    for row in rows:
        if row["split"] not in {"batch", "train", "interactive"} or row["id"] in CONTROLS:
            continue
        raw = read_image(volume, row["path"])
        data = {"image_b64": b64(raw)}
        if row["group"] == "epp":
            yield row, "epp", "detector", data, None
            continue
        coils = row["group"] == "bobinas" or row["id"] in ("sam_01", "sam_02")
        concept = "bobina_acero_v1" if coils else "cuna_rueda_v1"
        if row["group"] == "bobinas":
            text = dict(data, concept_id="steel coil", reference_b64="", box_json="[]")
            yield row, "yoloe", "texto", text, None
        ref = refs[concept]
        ref_image = read_image(volume, ref["image"])
        data.update(concept_id=concept, reference_b64=b64(ref_image), box_json=json.dumps(ref["box"]))
        digest = hashlib.sha256(ref_image + data["box_json"].encode()).hexdigest()[:12]
        yield row, "yoloe", f"{concept}-{digest}", data, None
        if row["group"] == "cunas" and row.get("roi"):
            roi = list(map(int, row["roi"]))
            x, y, right, bottom = roi
            if not (0 <= x < right <= row["width"] and 0 <= y < bottom <= row["height"]):
                raise ValueError(f"Recorte no válido: {row['id']}")
            buf = io.BytesIO()
            with Image.open(io.BytesIO(raw)) as image:
                image.crop(roi).save(buf, "JPEG", quality=95)
            yield row, "yoloe", f"recorte-{concept}-{digest}", dict(data, image_b64=b64(buf.getvalue())), roi


def geometry(row, item, roi=None):
    w, h = row["width"], row["height"]
    x, y, right, bottom = roi or (0, 0, w, h)
    region = dict(from_name="label", to_name="image", original_width=w, original_height=h,
                  image_rotation=0, score=item["score"])
    if "mask_b64" in item:
        raw = base64.b64decode(item["mask_b64"], validate=True)
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as mask:
            if mask.size != (right - x, bottom - y):
                raise ValueError("El tamaño de la máscara no coincide con la región")
            full = Image.new("L", (w, h))
            full.paste(mask.convert("L"), (x, y))
        return dict(region, type="brushlabels",
                    value=dict(format="rle", rle=mask2rle(np.asarray(full)), brushlabels=[item["label"]]))
    x1, y1, x2, y2 = item["box"]
    if not (0 <= x1 < x2 <= right - x and 0 <= y1 < y2 <= bottom - y):
        raise ValueError("Caja fuera de la región")
    return dict(region, type="rectanglelabels",
                value=dict(x=100*(x+x1)/w, y=100*(y+y1)/h, width=100*(x2-x1)/w,
                           height=100*(y2-y1)/h, rotation=0, rectanglelabels=[item["label"]]))


def task_for(row):
    return {
        "data": {"image": row["path"].replace("/Volumes/", "/vol/", 1),
                 "frame_id": row["id"], "scene": row["scene"], "time_ms": row.get("time_ms")},
        "predictions": [],
    }


def with_controls(tasks, reserved):
    """Mantiene las demás tareas de EPP y deja los controles sin predicciones."""
    images = {row["path"] for row in reserved}
    result = [t for t in tasks if t["data"]["frame_id"] not in CONTROLS
              and unquote(t["data"]["image"]).replace("/vol/", "/Volumes/", 1) not in images]
    for row in reserved:
        task = task_for(row)
        task["data"].update(score=None, reason="Control de evaluación: anotar manualmente")
        result.append(task)
    return result


def make_batches(outputs):
    groups = {}
    for row, version, roi, response in outputs:
        task = groups.setdefault(row["group"], {}).setdefault(row["id"], task_for(row))
        result = [geometry(row, obj, roi) for obj in response["objects"]]
        task["predictions"].append(dict(model_version=version, result=result,
                                        score=min((v["score"] for v in result), default=0.0)))
    batches = {}
    for group, items in groups.items():
        for task in items.values():
            preds = task["predictions"]
            different = len({len(p["result"]) for p in preds}) > 1
            score = min(p["score"] for p in preds)
            reason = ("Comparar predicciones" if different else "Sin detección: verificar" if score == 0
                      else "Revisar confianza baja" if score < 0.5 else "Auditoría")
            task["data"].update(score=score, reason=reason)
        batches[group] = sorted(items.values(), key=lambda t: (t["data"]["score"], t["data"]["frame_id"]))
    return batches


def sql_infer(spark, name, pending):
    """Transfiere los bytes como columnas y acota cada relación local de Spark Connect."""
    args = ", ".join(f"'{field}', {field}" for field in pending[0][3])
    query = f"""SELECT idx, ai_query('{endpoint(name)}', named_struct({args}),
                 returnType => 'STRING', failOnError => false) AS result FROM vision_inputs"""
    for start in range(0, len(pending), 6):
        source = [dict(idx=start + i, **r[3]) for i, r in enumerate(pending[start:start+6])]
        spark.createDataFrame(source).createOrReplaceTempView("vision_inputs")
        for reply in spark.sql(query).collect():
            yield reply.idx, reply.result.result, reply.result.errorMessage


def infer(spark, endpoints, requests, refs, table):
    from databricks.sdk import WorkspaceClient

    workspace = WorkspaceClient()
    outputs, history = [], []
    run_id = uuid.uuid4().hex
    for kind, name in endpoints.items():
        pending = [r for r in requests if r[1] == kind]
        if not pending:
            raise ValueError(f"Lote vacío para {kind}")
        deployed = workspace.serving_endpoints.get(name)
        if deployed.state.ready.value != "READY" or deployed.state.config_update.value != "NOT_UPDATING":
            raise RuntimeError(f"{name}: espera a que termine el despliegue")
        entity, = deployed.config.served_entities
        for idx, payload, error in sql_infer(spark, name, pending):
            row, _, mode, record, roi = pending[idx]
            version = f"{name}:v{entity.entity_version}:{mode}"
            concept = record.get("concept_id")
            reference = json.dumps(dict(concept_id=concept, **refs.get(concept, {}))) if concept else None
            history.append((run_id, row["id"], row["scene"], row["path"], row.get("time_ms"),
                            version, json.dumps(roi), payload, error, reference))
            if error is None and payload:
                outputs.append((row, version, roi, json.loads(payload)))
    schema = ("batch_id string, frame_id string, scene string, path string, time_ms long, "
              "model_version string, crop string, response string, error string, reference_json string")
    spark.createDataFrame(history, schema).write.format("delta").mode("append").saveAsTable(table)
    if len(outputs) != len(requests):
        raise RuntimeError(f"Lote {run_id}: revisa los errores en {table}. Conservé los lotes anteriores.")
    print(f"Lote {run_id}: {len(outputs)} inferencias")
    return make_batches(outputs)


def run(spark, config, scenario, epp_endpoint=None, yoloe_endpoint=None):
    root, exchange = config.samples("images"), config.samples("exchange")
    rows = json.loads((root / "manifest.json").read_text())
    reserved = controls(rows, root.parent)
    for row in rows:
        if row.get("sha256") and sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"La imagen cambió: {row['id']}")
    folder = root / "batches"
    folder.mkdir(exist_ok=True)
    if scenario == "controls":
        previous = folder / "epp.json"
        batches = {"epp": json.loads(previous.read_text()) if previous.is_file() else []}
    else:
        endpoints = {}
        if scenario in ("all", "epp"):
            if not epp_endpoint:
                raise ValueError("Falta --epp-endpoint en el job")
            endpoints["epp"] = epp_endpoint
        if scenario != "epp":
            if not yoloe_endpoint:
                raise ValueError("Falta --yoloe-endpoint en el job")
            endpoints["yoloe"] = yoloe_endpoint
        refs = {}
        for group, concept in (("bobinas", "bobina_acero_v1"), ("cunas", "cuna_rueda_v1")):
            if scenario in ("all", "sam", group):
                ref = json.loads((exchange / "references" / f"{concept}.json").read_text())
                allowed = {r["path"].replace("/Volumes/", "/vol/", 1) for r in rows
                           if r["split"] == "reference" and r["group"] == group}
                if ref["image"] not in allowed:
                    raise ValueError(f"Selecciona una referencia de {group} para {concept}")
                refs[concept] = ref
        if "epp" in endpoints:
            rows.extend(frames(root))
        if scenario != "all":
            rows = [r for r in rows if r["group"] == scenario]
        requests = list(requests_for(root.parent, rows, refs))
        batches = infer(spark, endpoints, requests, refs, config.table("predictions"))
    if "epp" in batches:
        batches["epp"] = with_controls(batches["epp"], reserved)
    for name, batch in batches.items():
        (folder / f"{name}.json").write_text(json.dumps(batch, ensure_ascii=False, allow_nan=False))
    print({k: len(v) for k, v in batches.items()})
