"""Extract candidate brick boxes from the earlier independent segmentation model."""

import json

import torch
from ultralytics import YOLO

from Tom.duplo_auto.pipeline import WEIGHTS

from .dataset import OUT, ROLES, frame_path, records


def prepare() -> None:
    """Propose localization labels on development frames with the earlier brick segmenter."""
    torch.set_num_threads(5)
    model = YOLO(WEIGHTS)
    items = [(r, c) for r in records() if r["split"] != "test" for c in ROLES]
    candidates = {}
    for i in range(0, len(items), 8):
        batch = items[i : i + 8]
        results = model.predict(
            [str(frame_path(r, c)) for r, c in batch],
            imgsz=480,
            conf=0.12,
            iou=0.45,
            verbose=False,
            device="cpu",
        )
        for result, (row, role) in zip(results, batch, strict=True):
            candidates[f"{row['number']}_{role}"] = [
                [*map(float, box), float(score)]
                for box, score in zip(result.boxes.xyxyn, result.boxes.conf, strict=True)
            ]
    (OUT / "candidates.json").write_text(json.dumps(candidates))


if __name__ == "__main__":
    prepare()
