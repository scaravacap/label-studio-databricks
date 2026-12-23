"""Fotogramas del clip de EPP para el prelabel por lotes."""

import json

import cv2
import numpy as np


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


def run(config, scenario):
    """Escribe los fotogramas y su manifiesto; prelabel.sql solo infiere lo que lista."""
    if scenario not in ("all", "epp"):
        print(f"{scenario}: sin fotogramas")
        return
    root = config.samples("images")
    rows = list(frames(root))
    (root / "frames/frames.json").write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    print(f"{len(rows)} fotogramas")
