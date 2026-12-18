"""Prepara las muestras en disco o las copia a dos volúmenes existentes."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
BATCHES = ("pose", "referencias", "epp", "bobinas", "cunas", "sam")
REFERENCES = {"bobinas_01": "bobina_acero_v1", "cunas_01": "cuna_rueda_v1"}


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if not path.is_file():
            raise


def _write_json(path: Path, value) -> None:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    _write(path, (text + "\n").encode("utf-8"))


def _prepare(root: Path, images: str) -> None:
    volume = images.replace(".", "/")
    target = root / "images"
    samples = target / "samples"
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in manifest}
    for row in manifest:
        relative = row["path"].removeprefix("/Volumes/{images}/")
        if not re.fullmatch(r"(epp/obra_\d{2}|samples/(epp|bobinas|cunas|sam)/\d{2})\.jpg", relative):
            raise ValueError(f"Ruta de muestra no válida: {relative}")
        jpeg = (ROOT / relative.removeprefix("samples/")).read_bytes()
        if hashlib.sha256(jpeg).hexdigest() != row["sha256"]:
            raise ValueError(f"No coincide el SHA-256 de {relative}")
        _write(target / relative, jpeg)
        row["path"] = f"/Volumes/{volume}/{relative}"
    _write_json(samples / "manifest.json", manifest)

    # El vídeo y sus fotogramas no forman parte del conjunto de 40 imágenes.
    _write(samples / "epp/obra.mp4", (ROOT / "epp/obra.mp4").read_bytes())
    for index in (0, 24, 72, 96, 120, 144, 168):
        name = f"frames/nvr_{index:05d}.jpg"
        _write(samples / name, (ROOT / name).read_bytes())

    for slug in BATCHES:
        name = f"batches/{slug}.json"
        tasks = json.loads((ROOT / name).read_text(encoding="utf-8"))
        for task in tasks:
            data = task["data"]
            data["image"] = data["image"].replace("{images}", quote(volume))
        _write_json(samples / name, tasks)

    references = root / "exchange/samples/references"
    for key, concept in REFERENCES.items():
        row = by_id[key]
        url = "/vol/" + quote(row["path"].removeprefix("/Volumes/"))
        _write_json(references / f"{concept}.json", {"image": url, "box": row["box"]})


def seed(profile: str, images: str, exchange: str) -> None:
    """Copia solo los archivos ausentes. Los volúmenes usan catálogo.esquema.volumen."""
    cli = ["databricks", "-p", profile, "fs"]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        _prepare(root, images)
        for folder, volume, subdir in (
            ("images", images, "epp"),
            ("images", images, "samples"),
            ("exchange", exchange, "samples/references"),
        ):
            destination = f"dbfs:/Volumes/{volume.replace('.', '/')}/{subdir}"
            subprocess.run([*cli, "mkdirs", destination], check=True)
            subprocess.run([*cli, "cp", "-r", str(root / folder / subdir), destination], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, help="Genera images/ y exchange/ sin usar la CLI.")
    parser.add_argument("--images", help="Volumen de imágenes: catálogo.esquema.volumen.")
    parser.add_argument("--exchange", help="Volumen de intercambio para la copia remota.")
    parser.add_argument("--profile", help="Perfil de la CLI para la copia remota.")
    args = parser.parse_args()
    if args.local_dir is not None:
        _prepare(args.local_dir, args.images or "catalog.schema.images")
    elif args.profile and args.images and args.exchange:
        seed(args.profile, args.images, args.exchange)
    else:
        parser.error("Usa --local-dir o indica --profile, --images y --exchange.")


if __name__ == "__main__":
    main()
