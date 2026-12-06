"""Check automatic counting on annotated rig frames and mixed-count segmentation validation scenes."""

import argparse
import json
from pathlib import Path
from statistics import mean

import cv2 as cv
import numpy as np

from .pipeline import WEIGHTS, WORK, DuploFilter
from .prepare_detector import HERE, RECORDING


def iou(a: tuple, b: tuple) -> float:
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (total - intersection)


def evaluate(segmenter: DuploFilter, recording: Path, validation: Path) -> dict:
    rows = []
    audit = []
    for name, frames in json.loads((HERE / "rig_examples.json").read_text()).items():
        cap = cv.VideoCapture(str(recording / name))
        try:
            for index, *bounds in frames["check"]:
                cap.set(cv.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Cannot read {name} frame {index}")
                h, w = frame.shape[:2]
                truth = tuple(a * b for a, b in zip(bounds, [w / 320, h / 240] * 2, strict=False))
                bricks = segmenter.detect(frame)
                overlap = max((iou(truth, brick.box) for brick in bricks), default=0) if truth else None
                rows.append(
                    dict(
                        source=name,
                        frame=index,
                        expected=int(bool(bounds)),
                        detected=len(bricks),
                        best_box_iou=overlap,
                        matched=bool(overlap is not None and overlap >= 0.5),
                        boxes=[b.box for b in bricks],
                    )
                )
            for index, expected in frames["audit_counts"]:
                cap.set(cv.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Cannot read {name} frame {index}")
                audit.append(dict(source=name, frame=index, expected=expected, detected=len(segmenter.detect(frame))))
        finally:
            cap.release()
    counts = []
    for path in sorted((validation / "images/val").glob("composite*.jpg")):
        labels = (validation / "labels/val" / path.with_suffix(".txt").name).read_text().splitlines()
        counts.append(dict(file=path.name, expected=len(labels), detected=len(segmenter.detect(cv.imread(str(path))))))
    report = dict(
        rig_frames=len(rows),
        rig_correct_counts=sum(r["expected"] == r["detected"] for r in rows),
        rig_box_matches=sum(r["matched"] for r in rows),
        rig_visible=sum(r["expected"] for r in rows),
        rig_extra_detections=sum(r["detected"] - int(r["matched"]) for r in rows),
        rig_examples=rows,
        additional_frames=audit,
        additional_correct_counts=sum(row["expected"] == row["detected"] for row in audit),
        composites=counts,
    )
    if counts:
        report.update(
            composite_exact_counts=sum(r["expected"] == r["detected"] for r in counts),
            composite_mean_absolute_error=mean(abs(r["expected"] - r["detected"]) for r in counts),
        )
    blank = np.full((480, 640, 3), 118, np.uint8)
    report["blank_count"] = len(segmenter.detect(blank))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=RECORDING)
    parser.add_argument("--detector", type=Path, default=WEIGHTS)
    parser.add_argument("--data", type=Path, default=WORK / "detector_data")
    parser.add_argument("--output", type=Path, default=WORK / "count_check.json")
    args = parser.parse_args()
    report = evaluate(DuploFilter(args.detector), args.recordings, args.data)
    args.output.write_text(json.dumps(report, indent=2))
    print({key: value for key, value in report.items() if not isinstance(value, list)})
