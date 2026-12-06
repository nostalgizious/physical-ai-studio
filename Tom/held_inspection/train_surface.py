"""Compare and freeze local defect scorers on training and validation poses only."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .dataset import PRIMARY, ROLES, ROOT, frame_path
from .model import appearance_input, crop_box, inputs, load_core
from .surface_model import GRID, evidence_grid, feature_grids, surface_score

DEST = PRIMARY / "surface_v2"
RECALL = {"wrist": 1.0, "side": 0.875}


def points(role: str) -> dict[int, np.ndarray]:
    """Read hand-marked training strokes in normalized crop coordinates."""
    result = {}
    for line in Path(__file__).with_name("mark_points.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            number, *xy = line.split()
            coords = xy[:2] if role == "wrist" else xy[2:]
            if coords[0] != "-":
                result[int(number)] = np.asarray(coords, dtype=float) / 100
    return result


def build(role: str, session_holdout: bool) -> tuple[list, np.ndarray, int]:
    """Keep both renderings of each pose together and share the YOLO boxes used in deployment."""
    dataset = PRIMARY / "session_transfer" if session_holdout else PRIMARY
    boxes = json.loads((dataset / "development_boxes.json").read_text())
    marks = points(role)
    folder = (
        PRIMARY / ("session_luminance" if session_holdout else "four_color_luminance") if role == "wrist" else dataset
    )
    bank = load_core(folder / f"patchcore_{role}.pt")
    items, patches, grids = [], [], []
    for r in json.loads((dataset / "manifest.json").read_text()):
        n = r["number"]
        if r["split"] == "test":
            continue
        box = boxes[f"{n}_{role}"]
        label = r["labels"][role]
        if (
            box is None
            or label not in ("visible_defect", "no_visible_defect")
            or r["condition"] not in ("Healthy", "Defective")
        ):
            continue
        for native in (False, True):
            path = ROOT / r["paths"][role] if native else frame_path(r, role)
            patch = crop_box(cv.imread(str(path)), box)
            items.append(
                dict(
                    number=n,
                    group=r["group"],
                    train=r["split"] == "train",
                    color=r["color"],
                    positive=label == "visible_defect",
                    native=native,
                    point=marks.get(n),
                )
            )
            patches.append(patch)
    for i in range(0, len(patches), 8):
        part = patches[i : i + 8]
        x = inputs([appearance_input(patch, role == "wrist") for patch in part])
        grid, local_end = feature_grids(bank, part, x)
        grids.append(grid.astype(np.float16))
    return items, np.concatenate(grids), local_end


def head_for(features: np.ndarray, items: list, ids: np.ndarray, start: int, end: int) -> dict:
    """Fit from verified positive locations and normal regions, then mine normal false detections."""
    rng = np.random.default_rng(703)
    yy, xx = np.mgrid[:GRID, :GRID]
    negatives, positives, normal_ids = [], [], []
    for i in ids:
        row = items[i]
        if row["positive"]:
            if row["point"] is not None:
                x, y = row["point"] * GRID - 0.5
                mask = (xx - x) ** 2 + (yy - y) ** 2 <= 1.55**2
                positives.append(features[i, mask, start:end])
        else:
            normal_ids.append(i)
            y, x = rng.integers(1, GRID - 1, size=(2, 48))
            negatives.append(features[i, y, x, start:end])
    pos = np.concatenate(positives).astype(np.float32)
    neg = np.concatenate(negatives).astype(np.float32)
    base = np.vstack((pos, neg))
    mean, scale = base.mean(0), np.maximum(base.std(0), 1e-3)
    for step in range(2):
        data = np.vstack((pos, neg))
        labels = np.arange(len(data)) < len(pos)
        lr = LogisticRegression(C=0.04, class_weight="balanced", max_iter=400).fit(
            np.clip((data - mean) / scale, -6, 6), labels
        )
        head = dict(
            start=start,
            end=end,
            mean=mean.tolist(),
            scale=scale.tolist(),
            coef=lr.coef_[0].tolist(),
            bias=float(lr.intercept_[0]),
        )
        if step == 0:
            hard = []
            for offset in range(0, len(normal_ids), 16):
                part = features[normal_ids[offset : offset + 16]]
                evidence = evidence_grid(part, head)[:, 1:-1, 1:-1].reshape(len(part), -1)
                peaks = np.argpartition(evidence, -6, axis=1)[:, -6:]
                pixels = part[:, 1:-1, 1:-1, start:end].reshape(len(part), -1, end - start)
                hard.append(pixels[np.arange(len(part))[:, None], peaks].reshape(-1, end - start))
            neg = np.vstack((neg, np.concatenate(hard)))
    return head


def predict(features: np.ndarray, ids: np.ndarray, head: dict) -> np.ndarray:
    """Stream image scores in bounded batches."""
    return np.concatenate([
        surface_score(evidence_grid(features[ids[i : i + 16]], head)) for i in range(0, len(ids), 16)
    ])


def calibrated_cut(labels: np.ndarray, scores: np.ndarray, native: np.ndarray, recall: float) -> float:
    """Maximize balanced accuracy at the required recall under the worse of both resolutions."""
    worst = np.where(labels, np.minimum(scores, native), np.maximum(scores, native))
    levels = np.unique(worst)
    cuts = np.r_[levels[0] - 1e-5, (levels[1:] + levels[:-1]) / 2]
    choices = []
    for cutoff in cuts:
        sensitivity = float((worst[labels] >= cutoff).mean())
        if sensitivity >= recall:
            specificity = float((worst[~labels] < cutoff).mean())
            choices.append((sensitivity + specificity, sensitivity, cutoff))
    return float(max(choices)[2])


def counts(y: np.ndarray, s: np.ndarray, cut: float) -> dict:
    alarms = s >= cut
    return dict(
        tp=int(sum(y & alarms)),
        fp=int(sum(~y & alarms)),
        fn=int(sum(y & ~alarms)),
        tn=int(sum(~y & ~alarms)),
        auroc=float(roc_auc_score(y, s)),
    )


def fit(role: str, session_holdout: bool = False) -> None:
    items, features, local_end = build(role, session_holdout)
    train = np.array([r["train"] for r in items])
    native = np.array([r["native"] for r in items])
    y = np.array([r["positive"] for r in items])
    ids = np.flatnonzero(train)
    val = np.flatnonzero(~train & ~native)
    groups = np.array([r["group"] for r in items])
    strata = [f"{items[i]['color']}_{y[i]}" for i in ids]
    folds = list(StratifiedGroupKFold(4, shuffle=True, random_state=880).split(ids, strata, groups[ids]))
    candidates, reports = [], []
    for name, start, end in (
        ("contrast", 0, local_end),
        ("frozen_cnn", local_end, features.shape[-1]),
        ("contrast_cnn_patchcore", 0, features.shape[-1]),
    ):
        oof = np.zeros(len(items))
        for fit_ids, check_ids in folds:
            head = head_for(features, items, ids[fit_ids], start, end)
            oof[ids[check_ids]] = predict(features, ids[check_ids], head)
        head = head_for(features, items, ids, start, end)
        scores = predict(features, val, head)
        cv_ids = np.flatnonzero(train & ~native)
        native_scores = predict(features, val + 1, head)
        cut = calibrated_cut(y[val], scores, native_scores, RECALL[role])
        v, cross = counts(y[val], scores, cut), counts(y[cv_ids], oof[cv_ids], cut)
        nv = counts(y[val], native_scores, cut)
        head.update(
            center=cut,
            spread=max(0.01, float(np.percentile(oof[cv_ids], 90) - np.percentile(oof[cv_ids], 10))),
            heat_low=float(np.median(scores[~y[val]])),
            heat_high=max(cut + 0.25, float(np.median(scores[y[val]]))),
            strategy=name,
        )
        reports.append(dict(strategy=name, validation=v, original_validation=nv, grouped_train=cross, cutoff=cut))
        # Select on both resolutions, with grouped out-of-fold specificity as a tie breaker.
        key = (v["fp"] + nv["fp"] + 4 * (v["fn"] + nv["fn"]), -cross["auroc"], -v["auroc"])
        candidates.append((key, head))
        print(role, reports[-1], flush=True)
    winner = min(candidates, key=lambda c: c[0])[1]
    output = DEST / "red_session" if session_holdout else DEST
    output.mkdir(exist_ok=True, parents=True)
    (output / f"{role}.json").write_text(json.dumps(winner, indent=2))
    (output / f"{role}_validation.json").write_text(json.dumps(reports, indent=2))
    print("Selected", role, winner["strategy"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument(
        "--session-holdout", action="store_true", help="Exclude the complete red session from fitting and calibration"
    )
    torch.set_num_threads(3)
    cv.setNumThreads(1)
    args = parser.parse_args()
    fit(args.role, args.session_holdout)
