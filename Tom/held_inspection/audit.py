"""Measure targeting, visual similarity and sensitivity to capture conditions after freezing the model."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from .dataset import OUT, ROLES, ROOT, frame_path, records
from .experiment import dump, evaluate
from .model import WRIST_ROI, HeldInspector, crop_box, proxy


def overlap(a: list[float], b: list[float]) -> float:
    """Measure intersection over union for two corner-format boxes."""
    x, y = max(a[0], b[0]), max(a[1], b[1])
    r, s = min(a[2], b[2]), min(a[3], b[3])
    intersect = max(0, r - x) * max(0, s - y)
    return intersect / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersect)


def location(boxes: dict) -> dict:
    """Measure held-target selection against independent thumbnail annotations."""
    source = Path(__file__).with_name("holdout_boxes.txt")
    reports = {}
    for i, role in enumerate(ROLES):
        ious, absent, false_target = [], 0, 0
        for line in source.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            n, *coords = map(int, line.split())
            x, y, w, h = coords[4 * i : 4 * i + 4]
            predicted = boxes[f"{n}_{role}"]
            if w == 0:
                absent += 1
                false_target += int(predicted is not None)
                continue
            expected = [(x - w / 2) / 200, (y - h / 2) / 112, (x + w / 2) / 200, (y + h / 2) / 112]
            ious.append(0 if predicted is None else overlap(expected, predicted))
        reports[role] = {
            "labeled_targets": len(ious),
            "iou_at_least_half": sum(v >= 0.5 for v in ious),
            "median_iou": float(np.median(ious)),
            "absent": absent,
            "false_targets": false_target,
        }
    return reports


def similarity(rows: list[dict], table: list[dict]) -> dict:
    """Check identical frames and performance on visually more distant crops."""
    by_split = {s: set() for s in ("train", "validation", "test")}
    thumbs = {}
    for r in rows:
        for c in ROLES:
            by_split[r["split"]].add(hashlib.sha256(frame_path(r, c).read_bytes()).digest())
        image = cv.imread(str(frame_path(r, "wrist")))
        thumbs[r["number"]] = cv.resize(crop_box(image, WRIST_ROI), (32, 32), interpolation=cv.INTER_AREA).astype(float)
    training = [r for r in rows if r["split"] == "train"]
    distances = {}
    for r in table:
        if r["truth"] is None:
            continue
        d = [np.mean(np.abs(thumbs[r["number"]] - thumbs[t["number"]])) for t in training if t["color"] == r["color"]]
        distances[r["number"]] = min(d)
    med = float(np.median(list(distances.values())))
    far = [r for r in table if distances.get(r["number"], -1) >= med]
    return {
        "exact_test_frame_matches_with_train": len(by_split["test"] & by_split["train"]),
        "exact_test_frame_matches_with_validation": len(by_split["test"] & by_split["validation"]),
        "median_nearest_training_pixel_distance_0_to_255": med,
        "farther_half": evaluate(far),
    }


def run() -> None:
    """Exercise the frozen runtime on original images and fixed perturbations."""
    cv.setNumThreads(1)
    test = json.loads((OUT / "test.json").read_text())
    model = HeldInspector(OUT)
    rows = records()
    held = [r for r in rows if r["split"] == "test"]
    table = test["poses"]
    splits = {s: {r["group"] for r in rows if r["split"] == s} for s in ("train", "validation", "test")}
    assert not (splits["train"] & splits["test"])
    assert not (splits["validation"] & splits["test"])
    assert not (splits["train"] & splits["validation"])
    report = {
        "target_location": location(test["boxes"]),
        "nearest_neighbor": similarity(rows, table),
        "group_counts": {s: len(g) for s, g in splits.items()},
        "sessions": dict(Counter(r["session"] for r in rows)),
    }
    lut = np.uint8(255 * (np.arange(256) / 255) ** 1.25)
    perturbations = {
        "original_png": lambda im: im,
        "darker": lambda im: cv.LUT(im, lut),
        "motion_blur": lambda im: cv.blur(im, (7, 1)),
    }
    for name, transform in perturbations.items():
        results = []
        for r, row in zip(held, table, strict=True):
            assert r["number"] == row["number"]
            images = [transform(proxy(cv.imread(str(ROOT / r["paths"][c])))) for c in ROLES]
            views, _ = model.inspect(*images)
            results.append(dict(row, scores={c: v["margin"] for c, v in views.items() if v is not None}))
        report[name] = evaluate(results)
        print(name, report[name], flush=True)
    dump("audit.json", report)


if __name__ == "__main__":
    run()
