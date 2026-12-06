"""Identify the held brick's color on the original BGR crop for each rig camera."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .dataset import PRIMARY, ROLES, frame_path, records

PALETTE = ("Red", "Blue", "White", "Yellow")
PROFILE = Path(__file__).with_name("rig_colors.json")


def color_sample(patch: np.ndarray) -> np.ndarray:
    """Measure the central surface, downweighting lightness to tolerate shadows."""
    h, w = patch.shape[:2]
    center = patch[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    lab = cv.cvtColor(center, cv.COLOR_BGR2LAB)
    return np.median(lab, axis=(0, 1)) * [0.12, 1.0, 1.0]


def detect_color(patch: np.ndarray, references: dict) -> str | None:
    """Return an in-range, unambiguous color estimate from this camera."""
    sample = color_sample(patch)
    distances = sorted((float(np.linalg.norm(sample - ref["center"])), name) for name, ref in references.items())
    (first, name), (second, _) = distances[:2]
    if first > references[name]["radius"] or first >= 0.8 * second:
        return None
    return name


def held_color(views: dict) -> str | None:
    """Resolve the two estimates, preserving uncertainty if the cameras disagree."""
    targets = [view for view in views.values() if view is not None]
    if not targets:
        return None
    names = {view["color"] for view in targets if view["color"] is not None}
    return names.pop() if len(names) == 1 else "Uncertain"


def fit() -> None:
    """Calibrate each camera using labeled training poses and its detected target boxes."""
    from .model import crop_box

    boxes = json.loads((PRIMARY / "development_boxes.json").read_text())
    rows = [r for r in records() if r["split"] == "train" and r["condition"] in ("Healthy", "Defective")]
    profile = {}
    for role in ROLES:
        groups = {name: [] for name in PALETTE}
        for row in rows:
            box = boxes.get(f"{row['number']}_{role}")
            if box is not None and row["labels"][role] in ("visible_defect", "no_visible_defect"):
                frame = cv.imread(str(frame_path(row, role)))
                groups[row["color"]].append(color_sample(crop_box(frame, box)))
        profile[role] = {}
        for name, points in groups.items():
            if not points:
                raise ValueError(f"No training crops for {role} {name}")
            center = np.median(points, axis=0)
            distances = np.linalg.norm(np.asarray(points) - center, axis=1)
            radius = max(10.0, float(np.percentile(distances, 95)) * 1.4)
            profile[role][name] = {"center": center.round(2).tolist(), "radius": round(radius, 2)}
    PROFILE.write_text(json.dumps(profile, indent=2))


if __name__ == "__main__":
    fit()
