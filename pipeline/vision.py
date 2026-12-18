"""Modelo MLflow autocontenido. La inferencia solo usa los artefactos del modelo."""

import base64
import io
import json
import os
from threading import Lock

import mlflow
import numpy as np
from PIL import Image


LABELS = {
    "person": "Persona", "hat": "Casco", "nohat": "Sin casco",
    "vest": "Chaleco", "novest": "Sin chaleco",
}
CONCEPTS = {"bobina_acero_v1": "Bobina", "cuna_rueda_v1": "Cuña", "steel coil": "Bobina"}


def decode(value):
    raw = base64.b64decode(value, validate=True)
    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as image:
        if image.width * image.height > 16_000_000:
            raise ValueError("Imagen demasiado grande")
        return image.convert("RGB")


def png(mask, size):
    image = Image.fromarray((mask.cpu().numpy() > 0.5).astype("uint8") * 255)
    buf = io.BytesIO()
    image.resize(size, Image.Resampling.NEAREST).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def validate_coords(coords, size, n):
    values = np.asarray(coords, dtype="float32")
    if values.shape != (n,) or not np.all((values >= 0) & (values <= list(size) * (n // 2))):
        raise ValueError("Coordenadas fuera de la imagen")
    if n == 4 and not (values[0] < values[2] and values[1] < values[3]):
        raise ValueError("Caja vacía")
    if n == 2 and not np.all(values < size):
        raise ValueError("Punto fuera de la imagen")
    return values.tolist()


class Vision(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/vision-yolo")
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/vision-mpl")
        import torch
        from ultralytics import SAM, YOLO, YOLOE

        torch.set_num_threads(min(2, os.cpu_count() or 1))
        self.lock = Lock()
        self.kind = context.model_config["kind"]
        weights = context.artifacts["weights"]
        self.net = {"sam": SAM, "epp": YOLO, "yoloe": YOLOE}[self.kind](weights)
        if self.kind == "yoloe":
            # El modelo de texto no debe reutilizar el último prompt visual.
            self.text_net = YOLOE(weights)
            self.text_net.set_classes(["steel coil"], torch.from_numpy(np.load(context.artifacts["text"])))
        if self.kind == "epp":
            names = {name.lower().replace(" ", "").replace("-", "") for name in self.net.names.values()}
            if names != set(LABELS):
                raise ValueError(f"Taxonomía de EPP no reconocida: {names}")

    def predict(self, context, model_input, params=None):
        with self.lock:  # Ultralytics mantiene un predictor y prompts mutables.
            return [json.dumps(self.infer(row), ensure_ascii=False, allow_nan=False)
                    for row in model_input.to_dict("records")]

    def infer(self, row):
        image = decode(row["image_b64"])
        opts = dict(device="cpu", verbose=False, save=False, imgsz=640)
        label = None
        net = self.net
        if self.kind == "yoloe":
            concept = row["concept_id"]
            label = CONCEPTS[concept]
            opts.update(retina_masks=True, max_det=20)
            if concept == "steel coil":
                net = self.text_net
                opts.update(conf=0.15)
            else:
                ref = decode(row["reference_b64"])
                box = validate_coords(json.loads(row["box_json"]), ref.size, 4)
                opts.update(refer_image=ref, conf=0.08, visual_prompts={
                    "bboxes": np.array([box], dtype="float32"), "cls": np.array([0], dtype="int64"),
                })
        elif self.kind == "sam":
            prompt = json.loads(row["prompt_json"])
            label = prompt.get("label", "Bobina")
            if label not in ("Bobina", "Cuña") or ("point" in prompt) == ("box" in prompt):
                raise ValueError("Indica una clase válida y un punto o una caja")
            if "point" in prompt:
                opts.update(points=[validate_coords(prompt["point"], image.size, 2)], labels=[1])
            else:
                opts.update(bboxes=[validate_coords(prompt["box"], image.size, 4)])
            opts["imgsz"] = 1024
        else:
            opts["conf"] = 0.2
        result = net.predict(image, **opts)[0]
        items = []
        if result.boxes is not None:
            for i, det in enumerate(result.boxes):
                name = label or LABELS[result.names[int(det.cls.item())].lower().replace("-", "").replace(" ", "")]
                item = {"label": name, "score": round(det.conf.item(), 5),
                        "box": [round(v, 2) for v in det.xyxy[0].tolist()]}
                if self.kind != "epp":
                    item["mask_b64"] = png(result.masks.data[i], image.size)
                items.append(item)
        return {"width": image.width, "height": image.height, "objects": items}


mlflow.models.set_model(Vision())
