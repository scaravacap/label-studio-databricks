"""Instala un job manual por invocación. No ejecuta las tareas."""

import argparse
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.compute import Environment
from databricks.sdk.service.jobs import (
    JobEnvironment, JobParameterDefinition, JobSettings, Source, SparkPythonTask, Task,
)
from databricks.sdk.service.workspace import ExportFormat, ImportFormat

from config import Config, arguments, endpoint


HERE = Path(__file__).resolve().parent
FILES = {
    "prelabel": ("prelabel.py",),
    "review": ("review.py", "review_epp.py", "review_formatos.py"),
}
DEPENDENCIES = {
    "prelabel": ["opencv-python-headless==4.12.0.88", "label-studio-sdk==2.1.6"],
    "review": [
        "ultralytics-opencv-headless==8.4.237", "mlflow>=3.4,<4", "pyyaml>=6",
        "--extra-index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu torchvision==0.24.1+cpu",
    ],
}


def settings(config, job, folder, *, experiment=None, epp_endpoint=None, yoloe_endpoint=None):
    params = [
        job, "--folder", folder, "--app-name", config.app_name,
        "--catalog", config.catalog, "--schema", config.schema,
    ]
    if job == "prelabel":
        if epp_endpoint:
            params.extend(["--epp-endpoint", endpoint(epp_endpoint)])
        if yoloe_endpoint:
            params.extend(["--yoloe-endpoint", endpoint(yoloe_endpoint)])
        if epp_endpoint and yoloe_endpoint:
            scenario = "all"
        elif epp_endpoint:
            scenario = "epp"
        else:
            scenario = "bobinas" if yoloe_endpoint else "controls"
        defaults = {"scenario": scenario}
    else:
        params.extend(["--experiment", experiment])
        defaults = {"train": "false", "epochs": "3"}
    for key in defaults:
        params.extend([f"--{key}", "{{job.parameters." + key + "}}"])
    spec = Environment(environment_version="4", dependencies=DEPENDENCIES[job])
    task = SparkPythonTask(
        python_file=f"{folder}/job.py", source=Source.WORKSPACE, parameters=params,
    )
    return dict(
        name=f"{config.app_name} - {job}",
        tags={"label_studio_pipeline": config.app_name, "task": job},
        max_concurrent_runs=1,
        timeout_seconds=1800 if job == "review" else 1200,
        environments=[JobEnvironment(environment_key="vision", spec=spec)],
        parameters=[JobParameterDefinition(name=k, default=v) for k, v in defaults.items()],
        tasks=[Task(task_key=job, environment_key="vision", max_retries=0, spark_python_task=task)],
    )


def deploy(workspace, args):
    config = Config(args.app_name, args.catalog, args.schema)
    folder = f"/Workspace{config.home(workspace)}/{args.job}"
    experiment = config.experiment(workspace, args.experiment) if args.job == "review" else None
    spec = settings(
        config, args.job, folder, experiment=experiment,
        epp_endpoint=args.epp_endpoint, yoloe_endpoint=args.yoloe_endpoint,
    )
    existing = list(workspace.jobs.list(name=spec["name"]))
    if len(existing) > 1:
        raise RuntimeError(f"Varios jobs con el mismo nombre: {spec['name']}")
    if existing:
        current = workspace.jobs.get(job_id=existing[0].job_id).settings
        tasks = current.tasks or []
        if (current.tags != spec["tags"] or len(tasks) != 1 or not tasks[0].spark_python_task
                or tasks[0].spark_python_task.python_file != f"{folder}/job.py"):
            raise RuntimeError(f"Nombre ya usado por otro job: {spec['name']}")
    workspace.workspace.mkdirs(folder)
    for filename in ("job.py", "config.py", *FILES[args.job]):
        path = f"{folder}/{filename}"
        data = (HERE / filename).read_bytes()
        workspace.workspace.upload(path, data, format=ImportFormat.AUTO, overwrite=True)
        with workspace.workspace.download(path, format=ExportFormat.AUTO) as saved:
            if saved.read() != data:
                raise ValueError(f"Archivo distinto en el workspace: {path}")
    if existing:
        job_id = existing[0].job_id
        workspace.jobs.reset(job_id=job_id, new_settings=JobSettings(**spec))
    else:
        job_id = workspace.jobs.create(**spec).job_id
    print(f"{spec['name']}: {workspace.config.host}/jobs/{job_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("job", choices=FILES)
    parser.add_argument("--epp-endpoint", type=endpoint)
    parser.add_argument("--yoloe-endpoint", type=endpoint)
    options = parser.parse_args()
    if options.job == "review" and (options.epp_endpoint or options.yoloe_endpoint):
        parser.error("Los endpoints corresponden a prelabel")
    deploy(WorkspaceClient(profile=options.profile), options)
