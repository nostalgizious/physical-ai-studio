"""Measure paired decisions, missing targets and single-view visibility for the frozen surface heads."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2 as cv
import numpy as np

from .brick_color import held_color
from .dataset import PRIMARY, ROLES, ROOT, frame_path, records
from .model import HeldInspector, combine, proxy
from .train_surface import DEST, RECALL, calibrated_cut


def signature(heads: dict) -> str:
    """Identify the exact pair of scoring heads and operating thresholds."""
    return hashlib.sha256(json.dumps(heads, sort_keys=True).encode()).hexdigest()


def write_release_file(path: Path, value: str) -> None:
    """Publish one complete file, including on Windows."""
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp.write(value)
    pending = Path(tmp.name)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def summarize(rows: list[dict]) -> dict:
    """Include incomplete poses in the denominators and count independent camera detections."""
    outcomes, colors, views, visibility = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        outcomes[f"{row['truth']}/{row['verdict']}"] += 1
        if row["truth"] != "empty":
            colors["correct" if row["expected_color"] == row["detected_color"] else "uncertain_or_wrong"] += 1
        for role in ROLES:
            v = row["views"][role]
            decision = "missing" if v is None else "alert" if v["margin"] >= 0 else "clear"
            views[f"{role}/{row['labels'][role]}/{decision}"] += 1
        if row["truth"] == "Defective":
            visible = "+".join(c for c in ROLES if row["labels"][c] == "visible_defect")
            visibility[f"{visible}/{row['verdict']}"] += 1
    return dict(
        outcomes=dict(outcomes), colors=dict(colors), by_view=dict(views), visible_defect_poses=dict(visibility)
    )


def recalibrate_baseline() -> None:
    """Fit a threshold-only comparison using the incumbent's saved validation margins."""
    original = json.loads((PRIMARY / "paired_inspection.json").read_text())["validation"]["poses"]
    cuts = {}
    for role in ROLES:
        rows = [
            r
            for r in original
            if r["views"][role] is not None and r["labels"][role] in ("visible_defect", "no_visible_defect")
        ]
        y = np.array([r["labels"][role] == "visible_defect" for r in rows])
        s = np.array([r["views"][role]["margin"] for r in rows])
        cuts[role] = calibrated_cut(y, s, s, RECALL[role])
    (DEST / "baseline_cutoffs.json").write_text(json.dumps(cuts, indent=2))


def threshold_only(rows: list[dict]) -> list[dict]:
    """Replay the existing model's margins with the validation-only camera thresholds."""
    cuts = json.loads((DEST / "baseline_cutoffs.json").read_text())
    output = []
    for row in rows:
        views = {c: None if v is None else dict(v, margin=v["margin"] - cuts[c]) for c, v in row["views"].items()}
        score = combine({c: v["margin"] for c, v in views.items() if v is not None})
        verdict = "incomplete" if score is None else "alert" if score >= 0 else "clear"
        output.append(dict(row, views=views, score=score, verdict=verdict))
    return output


def measure(split: str, native: bool, session_holdout: bool = False, stress: str | None = None) -> dict:
    """Run the exact GUI inference path on paired photo frames."""
    cv.setNumThreads(1)
    output = DEST
    dataset = records()
    if session_holdout:
        output = DEST / "red_session"
        deployment = {
            "model_folder": "../../session_transfer",
            "camera_model_folders": {"wrist": "../../session_luminance", "side": "../../session_transfer"},
            "surface_folder": ".",
        }
        spec = output / "deployment.json"
        spec.write_text(json.dumps(deployment, indent=2))
        inspector = HeldInspector(spec)
        dataset = json.loads((PRIMARY / "session_transfer/manifest.json").read_text())
    else:
        inspector = HeldInspector(surface_folder=DEST)
    rows, times = [], []
    gamma = np.uint8(255 * (np.arange(256) / 255) ** 1.25)
    for r in dataset:
        if r["split"] != split:
            continue
        frames = [cv.imread(str(ROOT / r["paths"][c] if native or stress else frame_path(r, c))) for c in ROLES]
        if stress:
            frames = [proxy(frame) for frame in frames]
            frames = [cv.LUT(frame, gamma) if stress == "dim" else cv.blur(frame, (7, 1)) for frame in frames]
        t = perf_counter()
        views, score = inspector.inspect(*frames)
        times.append((perf_counter() - t) * 1000)
        truth = r["condition"] if r["condition"] in ("Healthy", "Defective") else "empty"
        rows.append(
            dict(
                pose=r["number"],
                labels=r["labels"],
                truth=truth,
                expected_color=r["color"],
                detected_color=held_color(views),
                verdict="incomplete" if score is None else "alert" if score >= 0 else "clear",
                score=score,
                views={
                    c: None if v is None else {"margin": v["margin"], "color": v["color"]} for c, v in views.items()
                },
            )
        )
    result = dict(
        surface_signature=signature(inspector.surface_heads),
        new=summarize(rows),
        median_pair_ms=float(np.median(times)),
        poses=rows,
    )
    if not session_holdout:
        old = json.loads((PRIMARY / "paired_inspection.json").read_text())[split]["poses"]
        result.update(previous_standardized=summarize(old), recalibrated_standardized=summarize(threshold_only(old)))
    file = output / f"{split}_{stress or ('native' if native else 'standardized')}.json"
    file.write_text(json.dumps(result, indent=2))
    print(split, native, result["new"], flush=True)
    return result


def activate() -> None:
    """Enable the evaluated heads only against the camera models used to train them."""
    file = PRIMARY / "deployment.json"
    config = json.loads(file.read_text())
    if config["camera_model_folders"] != {"wrist": "four_color_luminance", "side": "."}:
        raise ValueError("The selected camera backbones differ from the surface training backbones.")
    validation = json.loads((DEST / "validation_standardized.json").read_text())
    current, baseline = (validation[k]["outcomes"] for k in ("new", "previous_standardized"))
    if current.get("Defective/alert", 0) < baseline.get("Defective/alert", 0) or current.get(
        "Healthy/alert", 0
    ) >= baseline.get("Healthy/alert", 0):
        raise ValueError("Validation does not support replacing the current scoring rule.")
    heads = {c: json.loads((DEST / f"{c}.json").read_text()) for c in ROLES}
    digest = signature(heads)
    if digest != validation.get("surface_signature"):
        raise ValueError("Run validation with the current wrist and side heads before activation.")
    release = DEST / "releases" / digest[:16]
    release.mkdir(parents=True, exist_ok=True)
    for role, head in heads.items():
        write_release_file(release / f"{role}.json", json.dumps(head, indent=2))
    config.update(surface_folder=release.relative_to(PRIMARY).as_posix(), surface_validation=validation["new"])
    write_release_file(file, json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("validation", "test", "activate"))
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--session-holdout", action="store_true")
    parser.add_argument(
        "--stress", choices=("dim", "blur"), help="Exercise the frozen inspector on altered lossless frames"
    )
    args = parser.parse_args()
    if args.split == "activate":
        activate()
    else:
        if args.split == "validation" and not args.session_holdout:
            recalibrate_baseline()
        measure(args.split, args.native, args.session_holdout, args.stress)
