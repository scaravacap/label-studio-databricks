"""Verifica los pesos y prueba el modelo localmente. Solo --deploy escribe en Databricks."""

import argparse
import base64
import io
import json
import os
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from config import CHECKPOINTS, Config, arguments, checked, endpoint


FIELDS = {
    "epp": ["image_b64"],
    "sam": ["image_b64", "prompt_json"],
    "yoloe": ["image_b64", "concept_id", "reference_b64", "box_json"],
}


def artifacts_for(kind, directory, temp):
    weights = directory.resolve()
    artifacts = {"weights": str(checked(weights / CHECKPOINTS[kind][0], kind))}
    if kind == "yoloe":
        checked(weights / CHECKPOINTS["clip"][0], "clip")
        import numpy as np
        import torch
        from ultralytics import YOLOE

        # MobileCLIP busca su archivo por nombre en el directorio de trabajo.
        with chdir(weights):
            torch.set_num_threads(2)
            vector = YOLOE(artifacts["weights"]).get_text_pe(["steel coil"])
        target = temp / "steel.npy"
        np.save(target, vector.cpu().detach().numpy())
        artifacts["text"] = str(target)
    return artifacts


def smoke(kind, artifacts):
    import pandas as pd
    from PIL import Image, ImageDraw
    from vision import Vision

    model = Vision()
    model.load_context(SimpleNamespace(artifacts=artifacts, model_config={"kind": kind}))
    sample = Image.new("RGB", (320, 240), "white")
    ImageDraw.Draw(sample).ellipse((40, 50, 200, 200), fill="gray")
    buffer = io.BytesIO()
    sample.save(buffer, "JPEG")
    row = {"image_b64": base64.b64encode(buffer.getvalue()).decode("ascii")}
    if kind == "sam":
        row.update(prompt_json='{"point":[120,120]}')
    rows = [row]
    if kind == "yoloe":
        row.update(concept_id="steel coil", reference_b64="", box_json="[]")
        ref = dict(row, reference_b64=row["image_b64"], box_json="[40,50,200,200]")
        rows += [dict(ref, concept_id=k) for k in ("bobina_acero_v1", "cuna_rueda_v1")] + [row]
    results = [json.loads(r) for r in model.predict(None, pd.DataFrame(rows))]
    if len(results) != len(rows) or results[0] != results[-1]:
        raise ValueError("Las respuestas no corresponden a las solicitudes")
    for result in results:
        if (result["width"], result["height"]) != sample.size or not isinstance(result["objects"], list):
            raise ValueError("Respuesta de visión no válida")
    print(f"{kind}: prueba local correcta")


def publish(args, artifacts):
    import mlflow
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import NotFound
    from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema

    config = Config(args.app_name, args.catalog, args.schema)
    workspace = WorkspaceClient(profile=args.profile)
    try:
        workspace.serving_endpoints.get(args.endpoint)
    except NotFound:
        pass
    else:
        raise RuntimeError(f"El endpoint {args.endpoint} ya existe. Elige otro nombre.")

    mlflow.set_tracking_uri(f"databricks://{args.profile}")
    mlflow.set_registry_uri(f"databricks-uc://{args.profile}")
    mlflow.set_experiment(config.experiment(workspace, args.experiment))
    kind = args.kind
    name = f"{config.catalog}.{config.schema}.{config.prefix}_{kind}"
    signature = ModelSignature(Schema([ColSpec("string", col) for col in FIELDS[kind]]),
                               Schema([ColSpec("string")]))
    dependencies = [
        "--extra-index-url https://download.pytorch.org/whl/cpu",
        "torch==2.9.1+cpu", "torchvision==0.24.1+cpu", "ultralytics-opencv-headless==8.4.237",
        "numpy>=1.26,<2.5", "pillow>=11", f"mlflow=={mlflow.__version__}",
    ]
    with mlflow.start_run(run_name=f"base-{kind}"):
        mlflow.log_params({"weights": CHECKPOINTS[kind][0], "sha256": CHECKPOINTS[kind][1]})
        if kind == "yoloe":
            mlflow.log_param("clip_sha256", CHECKPOINTS["clip"][1])
        logged = mlflow.pyfunc.log_model(
            name=kind, python_model=str(Path(__file__).with_name("vision.py").resolve()),
            model_config={"kind": kind}, artifacts=artifacts, signature=signature,
            pip_requirements=dependencies,
        )
    version = mlflow.register_model(logged.model_uri, name).version
    print(f"Registrado: {name}, versión {version}", flush=True)
    entity = ServedEntityInput(
        entity_name=name, entity_version=str(version), workload_size="Small", scale_to_zero_enabled=True,
    )
    workspace.serving_endpoints.create(
        name=args.endpoint, config=EndpointCoreConfigInput(name=args.endpoint, served_entities=[entity]),
    )
    print(f"Creación solicitada: {args.endpoint}. Espera a que termine el despliegue en Serving.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("kind", choices=FIELDS)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--endpoint", type=endpoint)
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    if args.deploy and not args.endpoint:
        parser.error("--deploy requiere --endpoint")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    with TemporaryDirectory() as tmp:
        os.environ["YOLO_CONFIG_DIR"] = str(Path(tmp, "yolo"))
        os.environ["MPLCONFIGDIR"] = str(Path(tmp, "mpl"))
        files = artifacts_for(args.kind, args.weights_dir, Path(tmp))
        smoke(args.kind, files)
        if args.deploy:
            publish(args, files)


if __name__ == "__main__":
    main()
