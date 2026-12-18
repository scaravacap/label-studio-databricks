"""Nombres compartidos por los instaladores locales y las tareas serverless."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


CHECKPOINTS = {
    "epp": ("yolo11m_safety.pt", "f53324f39d76da6017d41038e74f95b3dceb33524738721e03f69f3ea58a1ece"),
    "sam": ("sam2.1_t.pt", "3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3"),
    "yoloe": ("yoloe-26l-seg.pt", "a612d2d505f24e14d87ec82d688b823b6cb600646664f16125ce6c84ce360da9"),
    "clip": ("mobileclip2_b.ts", "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f"),
}
CONTROLS = {"obra_02", "obra_03", "obra_05"}


def controls(rows, volume):
    reserved = [row for row in rows if row["group"] == "epp" and row["split"] == "eval"]
    if len(reserved) != len(CONTROLS) or {row["id"] for row in reserved} != CONTROLS:
        raise ValueError("El manifiesto debe reservar obra_02, obra_03 y obra_05 en eval")
    paths = {str(volume / "epp" / f"{name}.jpg") for name in CONTROLS}
    for row in rows:
        path = Path(row["path"])
        if ".." in path.parts or not path.is_relative_to(volume):
            raise ValueError(f"Imagen fuera del volumen: {path}")
        if row["id"] in CONTROLS or str(path) in paths:
            if row not in reserved or path != volume / "epp" / f"{row['id']}.jpg":
                raise ValueError(f"Control de EPP mal asignado: {path}")
    return reserved


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, kind):
    filename, digest = CHECKPOINTS[kind]
    if path.name != filename or sha256(path) != digest:
        raise ValueError(f"Nombre o SHA-256 incorrecto: {filename}")
    return path


def endpoint(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,63}", value):
        raise ValueError("Nombre de endpoint no válido")
    return value


def arguments(parser, *, local=True):
    if local:
        parser.add_argument("--profile", required=True)
        parser.add_argument("--experiment", help="Ruta absoluta del experimento de MLflow")
    for key in ("app-name", "catalog", "schema"):
        parser.add_argument(f"--{key}", required=True)


@dataclass(frozen=True)
class Config:
    app_name: str
    catalog: str
    schema: str

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]*", self.app_name):
            raise ValueError("Nombre de app no válido")
        for value in (self.catalog, self.schema):
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
                raise ValueError("Usa letras, números, guiones o guiones bajos en catálogo y esquema")

    @property
    def prefix(self):
        return self.app_name.replace("-", "_")

    def samples(self, volume):
        return Path("/Volumes", self.catalog, self.schema, f"{self.prefix}_{volume}", "samples")

    def table(self, suffix):
        return f"`{self.catalog}`.`{self.schema}`.`{self.prefix}_{suffix}`"

    def home(self, workspace):
        return f"/Users/{workspace.current_user.me().user_name}/{self.app_name}-pipeline"

    def experiment(self, workspace, custom):
        path = custom or f"{self.home(workspace)}/vision"
        if not path.startswith("/") or ".." in Path(path).parts or path.endswith("/"):
            raise ValueError("Indica una ruta absoluta de experimento")
        workspace.workspace.mkdirs(str(Path(path).parent))
        return path
