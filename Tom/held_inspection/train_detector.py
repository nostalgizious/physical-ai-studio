"""Fit YOLO to the held instance using checked side boxes and wrist pseudo-boxes."""

import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from ultralytics import YOLO

from Tom.duplo_auto.pipeline import WEIGHTS

from .dataset import OUT, frame_path, records


def read_boxes(path: Path) -> dict[int, np.ndarray | None]:
    """Read manually marked side-view targets in thumbnail coordinates."""
    boxes = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        n, *coords = map(float, line.split())
        boxes[int(n)] = None if len(coords) == 1 else np.array(coords) / [200, 112, 200, 112]
    return boxes


def from_corners(box: list[float]) -> np.ndarray:
    """Convert normalized detector corners to a center and extent."""
    x, y, r, b = box[:4]
    return np.array([(x + r) / 2, (y + b) / 2, r - x, b - y])


def wrist_candidate(candidates: list[list[float]]) -> np.ndarray | None:
    """Select a teacher proposal consistent with the wrist gripper geometry."""
    choices = []
    for det in candidates:
        box = from_corners(det)
        x, y, w, h = box
        if 0.41 < x < 0.64 and 0.48 < y < 0.94 and 0.125 < w < 0.34 and 0.16 < h < 0.61:
            cost = 3 * abs(x - 0.53) + abs(y - 0.74) + abs(w - 0.215) - 0.12 * det[4]
            choices.append((cost, box))
    return min(choices, key=lambda x: x[0])[1] if choices else None


def prepare() -> Path:
    """Prepare held-target labels and the YOLO dataset configuration."""
    candidates = json.loads((OUT / "candidates.json").read_text())
    side = read_boxes(Path(__file__).with_name("side_boxes.txt"))
    side.update({491: None, 492: None})
    data = OUT / "detection"
    for split in ("train", "validation"):
        for part in ("images", "labels"):
            (data / part / split).mkdir(parents=True, exist_ok=True)

    def write(row: dict, role: str, box: np.ndarray | None, negative_strip: bool = False) -> None:
        split = row["split"]
        stem = f"{row['number']:03}_{role}" + ("_plate" if negative_strip else "")
        dst = data / "images" / split / (stem + ".jpg")
        if negative_strip:
            image = cv.imread(str(frame_path(row, role)))
            h = image.shape[0]
            # Background-only region below the inspected side gripper.
            cv.imwrite(str(dst), image[int(h * 0.73) :, :])
        else:
            shutil.copyfile(frame_path(row, role), dst)
        label = "" if box is None else "0 " + " ".join(f"{v:.6f}" for v in box) + "\n"
        (data / "labels" / split / (stem + ".txt")).write_text(label)

    for r in records():
        n = r["number"]
        if r["split"] == "test":
            continue
        for role in ("wrist", "side"):
            dets = candidates[f"{n}_{role}"]
            if role == "wrist":
                box = wrist_candidate(dets)
                if n >= 485:
                    box = None
                elif box is None:
                    continue
            elif n in side:
                box = side[n]
            elif n <= 480 and r["split"] == "train":
                ref = side.get(5 * ((n - 1) // 5) + 3)
                if ref is None or ref[1] > 0.60:
                    continue
                choices = [from_corners(d) for d in dets]
                choices = [
                    b
                    for b in choices
                    if np.linalg.norm(b[:2] - ref[:2]) < 0.075
                    and np.all(b[2:] > 0.60 * ref[2:])
                    and np.all(b[2:] < 1.65 * ref[2:])
                ]
                if not choices:
                    continue
                box = min(choices, key=lambda b: np.linalg.norm(b - ref))
            else:
                continue
            write(r, role, box)
            if (
                role == "side"
                and box is not None
                and box[1] + box[3] / 2 < 0.65
                and n % 5 == 3
                and r["split"] == "train"
            ):
                write(r, role, None, True)
    yaml = data / "held.yaml"
    yaml.write_text(
        f"path: {data.resolve().as_posix()}\ntrain: images/train\nval: images/validation\nnames: [held_duplo]\n",
    )
    return yaml


if __name__ == "__main__":
    if (OUT / "yolo").exists():
        raise FileExistsError("Detector run exists. Set DUPLO_INSPECTION_OUTPUT to a fresh experiment folder.")
    torch.set_num_threads(5)
    yaml = prepare()
    # Reuse the generic DUPLO backbone; the new detection head learns only the gripped instance.
    model = YOLO("yolo11n.yaml").load(str(WEIGHTS))
    model.train(
        data=str(yaml),
        project=str(OUT),
        name="yolo",
        epochs=14,
        patience=5,
        imgsz=384,
        batch=8,
        workers=0,
        device="cpu",
        freeze=10,
        optimizer="AdamW",
        lr0=0.0018,
        seed=307,
        mosaic=0.15,
        close_mosaic=3,
        fliplr=0.2,
        scale=0.15,
        translate=0.04,
        plots=False,
        amp=False,
        verbose=False,
        exist_ok=False,
    )
