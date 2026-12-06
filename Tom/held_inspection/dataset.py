"""Freeze grouped splits and prepare proxy RGB frames for the held-brick experiment."""

import json
import os
import random
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv

ROOT = Path(__file__).resolve().parents[2] / "data/teleop_capture"
PRIMARY = ROOT / "held_inspection_v1"
OUT = Path(os.environ.get("DUPLO_INSPECTION_OUTPUT", PRIMARY))
FRAMES = PRIMARY / "frames"
ROLES = ("wrist", "side")


def records() -> list[dict]:
    """Read paired review rows and immutable split assignments."""
    return json.loads((OUT / "manifest.json").read_text())


def frame_path(row: dict, role: str) -> Path:
    """Resolve the standardized RGB view for a reviewed pose."""
    return FRAMES / f"{row['number']:03}_{role}.jpg"


def prepare() -> None:
    """Group the guided poses, assign splits and resize the original RGB frames."""
    OUT.mkdir(exist_ok=True)
    target = OUT / "manifest.json"
    if target.exists():
        raise FileExistsError("Use the existing frozen manifest for this experiment.")
    with sqlite3.connect(f"{(ROOT / 'view_labels.sqlite3').as_uri()}?mode=ro", uri=True) as db:
        labels = {(p, c): v for p, c, v in db.execute("SELECT pose_id,camera,visible_label FROM labels")}
    rows, groups = [], defaultdict(list)
    for path in sorted((ROOT / "captures").glob("*/capture.json")):
        r = json.loads(path.read_text())
        n = r["guided_shot"]["number"]
        # A contiguous 5-view set is indivisible. The empty-gripper plate changes every two poses.
        group = (n - 1) // 5 if n <= 490 else 98 + (n - 491) // 2
        row = {
            "number": n,
            "pose": r["pose_id"],
            "session": r["session"],
            "color": r["color"],
            "condition": r["condition"],
            "group": group,
            "labels": {c: labels[r["pose_id"], c] for c in ROLES},
            "paths": {c: (path.parent / r["cameras"][c]["rgb"]).relative_to(ROOT).as_posix() for c in ROLES},
        }
        rows.append(row)
        groups[r["color"] if n <= 480 else "", r["condition"]].append(group)
    rows.sort(key=lambda r: r["number"])
    assert [r["number"] for r in rows] == list(range(1, 501))
    split = {}
    rng = random.Random(307)
    for (_, condition), ids in groups.items():
        ids = sorted(set(ids))
        # Reserve adjacent sets as a block within a condition to reduce neighboring-frame leakage.
        n = len(ids)
        nv, nt = {"Healthy": (3, 4), "Defective": (1, 2), "Empty scene": (0, 1), "Brick on plate": (1, 2)}[condition]
        start = rng.randrange(n)
        ids = ids[start:] + ids[:start]
        for j, group in enumerate(ids):
            split[group] = "test" if j < nt else "validation" if j < nt + nv else "train"
    for row in rows:
        row["split"] = split[row["group"]]
    FRAMES.mkdir(exist_ok=True)

    def convert(row: dict) -> None:
        for role in ROLES:
            im = cv.imread(str(ROOT / row["paths"][role]))
            h, w = im.shape[:2]
            small = cv.resize(im, (768, round(768 * h / w)), interpolation=cv.INTER_AREA)
            if not cv.imwrite(str(frame_path(row, role)), small, [cv.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError("Cannot write inspection frame")

    cv.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(convert, rows))
    target.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    prepare()
