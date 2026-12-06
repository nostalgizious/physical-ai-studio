"""Fit on train, compare on validation, then evaluate a frozen decision rule on held-out sets."""

import argparse
import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO

from .dataset import OUT, ROLES, frame_path, records
from .model import (
    WRIST_ROI,
    appearance,
    appearance_input,
    combine,
    crop_box,
    detections,
    fit_core,
    held_box,
    inputs,
    load_core,
    paired_settings,
    value,
)


def dump(name: str, data: dict) -> None:
    """Write a readable metrics or model-configuration artifact."""
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False))


def prepare_boxes(rows: list[dict]) -> dict:
    """Run the deployed targeting logic on a partition of complete poses."""
    model = YOLO(str(OUT / "held_yolo.pt"))
    items = [(r, c) for r in rows for c in ROLES]
    boxes = {}
    for i in range(0, len(items), 8):
        part = items[i : i + 8]
        preds = detections(model, [cv.imread(str(frame_path(r, c))) for r, c in part])
        for (r, c), p in zip(part, preds, strict=True):
            boxes[f"{r['number']}_{c}"] = held_box(p, c)
    return boxes


def patches_for(rows: list[dict], boxes: dict, variant: str) -> tuple[list, list]:
    """Assemble camera crops and their source rows for one strategy."""
    role = "wrist" if variant == "fixed" else variant
    images, items = [], []
    for r in rows:
        box = boxes[f"{r['number']}_{role}"]
        if box is None and variant != "fixed":
            continue
        patch = crop_box(cv.imread(str(frame_path(r, role))), WRIST_ROI if variant == "fixed" else box)
        images.append(patch)
        items.append((r, box))
    return images, items


@torch.inference_mode()
def features(rows: list[dict], boxes: dict, variant: str, fit: bool, luminance: bool = False) -> dict:
    """Fit or restore one normal memory and measure the resulting appearance features."""
    patches, items = patches_for(rows, boxes, variant)
    patches = [appearance_input(p, luminance) for p in patches]
    role = "wrist" if variant == "fixed" else variant
    path = OUT / f"patchcore_{variant}.pt"
    normal = [
        p
        for p, (r, box) in zip(patches, items, strict=True)
        if r["split"] == "train"
        and r["condition"] == "Healthy"
        and r["labels"][role] == "no_visible_defect"
        and box is not None
    ]
    model = fit_core(normal, path) if fit else load_core(path)
    out = {}
    for i in range(0, len(patches), 6):
        part = patches[i : i + 6]
        maps = model(inputs(part)).anomaly_map[:, 0].numpy()
        for patch, heat, (row, _) in zip(part, maps, items[i : i + 6], strict=True):
            out[row["number"]] = appearance(patch, heat).tolist()
    memory = f"fit on {len(normal)} healthy crops" if fit else "loaded frozen memory"
    print(f"{variant}: {memory}, scored {len(out)} crops", flush=True)
    return out


def metrics(labels: list, scores: list, threshold: float) -> dict:
    """Compute confusion counts and threshold-independent ranking for scored examples."""
    truth = np.asarray(labels, dtype=bool)
    values = np.asarray(scores)
    tn, fp, fn, tp = confusion_matrix(truth, values >= threshold, labels=[False, True]).ravel().tolist()
    return {
        "n": len(truth),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "recall": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "auroc": float(roc_auc_score(truth, values)) if len(set(truth)) == 2 else None,
    }


def threshold(labels: list, scores: list) -> float:
    """Pick the validation cutoff by balanced accuracy and then sensitivity."""
    cuts = np.unique(scores)
    scores = np.asarray(scores)
    truth = np.asarray(labels, dtype=bool)
    return float(
        max(
            cuts,
            key=lambda t: (np.mean(scores[truth] >= t) + np.mean(scores[~truth] < t), np.mean(scores[truth] >= t), t),
        ),
    )


def rank(m: dict) -> tuple[float, float]:
    """Rank candidates using their operating point and AUROC."""
    return ((m["recall"] + m["specificity"]) / 2, m["auroc"])


def samples(rows: list[dict], split: str, role: str, boxes: dict, data: dict) -> tuple[np.ndarray, list]:
    """Take only confirmed visible labels with a localized target in the requested partition."""
    subset = [
        r
        for r in rows
        if r["split"] == split
        and r["number"] in data
        and boxes[f"{r['number']}_{role}"] is not None
        and r["labels"][role] in ("visible_defect", "no_visible_defect")
    ]
    return np.asarray([data[r["number"]] for r in subset]), [r["labels"][role] == "visible_defect" for r in subset]


def fit_views(rows: list[dict], boxes: dict, feature_db: dict) -> tuple[dict, list]:
    """Compare local appearance scores and select each camera's rule on validation."""
    all_reports = []
    best = {}
    for role in ROLES:
        for variant in ("wrist", "fixed") if role == "wrist" else ("side",):
            data = feature_db[variant]

            x, y = samples(rows, "train", role, boxes, data)
            xv, yv = samples(rows, "validation", role, boxes, data)
            std = StandardScaler().fit(x)
            cfgs = [{"kind": "patchcore", "index": i} for i in (1, 4)]
            for indices, name in [(list(range(6, len(x[0]))), "surface"), (list(range(len(x[0]))), "hybrid")]:
                z = np.clip(std.transform(x), -8, 8)
                lr = LogisticRegression(C=0.15, class_weight="balanced", max_iter=500).fit(z[:, indices], y)
                coef = np.zeros(x.shape[1])
                coef[indices] = lr.coef_[0]
                cfgs.append(
                    {
                        "kind": name,
                        "mean": std.mean_.tolist(),
                        "scale": std.scale_.tolist(),
                        "coef": coef.tolist(),
                        "bias": float(lr.intercept_[0]),
                    },
                )
            for cfg in cfgs:
                values = [value(row, cfg) for row in xv]
                center = threshold(yv, values)
                spread = max(0.01, float(np.percentile(values, 85) - np.percentile(values, 15)))
                result = metrics(yv, values, center)
                cfg.update(
                    crop=variant,
                    center=center,
                    spread=spread,
                    heat_high=float(np.median(x[:, 2]) + 2 * np.std(x[:, 2])),
                    heat_low=float(np.median(x[:, 0]) * 0.6),
                )
                all_reports.append(dict(camera=role, crop=variant, kind=cfg["kind"], index=cfg.get("index"), **result))
                if cfg["kind"] != "surface" and (role not in best or rank(result) > rank(best[role][0])):
                    best[role] = (result, cfg)
    return {c: best[c][1] for c in ROLES}, all_reports


def per_pose(rows: list[dict], boxes: dict, data: dict, settings: dict) -> list[dict]:
    """Normalize per-view scores and assemble them with independent review labels."""
    table = []
    for r in rows:
        scores = {}
        for role in ROLES:
            cfg = settings[role]
            if boxes[f"{r['number']}_{role}"] is not None:
                f = data[cfg["crop"]][r["number"]]
                scores[role] = (value(f, cfg) - cfg["center"]) / cfg["spread"]
        vis = list(r["labels"].values())
        truth = True if "visible_defect" in vis else False if "no_visible_defect" in vis else None
        table.append(
            {
                "number": r["number"],
                "color": r["color"],
                "group": r["group"],
                "truth": truth,
                "labels": r["labels"],
                "scores": scores,
            },
        )
    return table


def evaluate(table: list[dict]) -> dict:
    """Measure classification and include coverage and abstentions in the report."""
    truth, values = [], []
    for row in table:
        v = combine(row["scores"])
        if v is not None and row["truth"] is not None:
            values.append(v)
            truth.append(row["truth"])
    report = metrics(truth, values, 0.0)
    positives = sum(r["truth"] is True for r in table)
    negatives = sum(r["truth"] is False for r in table)
    report.update(
        total_poses=len(table),
        unscored_positive=positives - sum(truth),
        unscored_negative=negatives - (len(truth) - sum(truth)),
        no_visible_target_or_uncertain=len(table) - positives - negatives,
        no_evidence_but_scored=sum(r["truth"] is None and combine(r["scores"]) is not None for r in table),
    )
    return report


def run_fit(detector: Path | None = None, luminance: bool = False) -> None:
    """Fit on development data and freeze the validation-selected operating point."""
    rows = [r for r in records() if r["split"] != "test"]
    weights = OUT / "held_yolo.pt"
    if (OUT / "operating_point.json").exists():
        raise FileExistsError("Decision rule already frozen. Use a separate experiment for further tuning.")
    # The primary run's highest-mAP epoch gave < .003 on genuine development
    # targets. Use the final trained checkpoint consistently across experiments.
    shutil.copyfile(detector or OUT / "yolo/weights/last.pt", weights)
    boxes = prepare_boxes(rows)
    dump("development_boxes.json", boxes)
    data = {v: features(rows, boxes, v, True, luminance) for v in ("wrist", "side", "fixed")}
    dump("development_features.json", data)
    cfg, reports = fit_views(rows, boxes, data)
    val = per_pose([r for r in rows if r["split"] == "validation"], boxes, data, cfg)
    cfg.update(fusion={"mode": "either_view"}, threshold=0.0, luminance=luminance)
    report = evaluate(val)
    dump("validation.json", {"views": reports, "paired": report, "poses": val})
    dump("operating_point.json", cfg)
    print("Validation", [(c, cfg[c]["crop"], cfg[c]["kind"]) for c in ROLES], report, flush=True)


def run_test() -> None:
    """Evaluate the locked configuration on the untouched pose groups."""
    rows = [r for r in records() if r["split"] == "test"]
    cfg = paired_settings(OUT)
    boxes = prepare_boxes(rows)
    data = {v: features(rows, boxes, v, False, cfg.get("luminance", False)) for v in {cfg[c]["crop"] for c in ROLES}}
    table = per_pose(rows, boxes, data, cfg)
    result = evaluate(table)
    view_metrics = {}
    for c in ROLES:
        labelled = [r for r in table if r["labels"][c] in ("visible_defect", "no_visible_defect")]
        usable = [r for r in labelled if c in r["scores"]]
        m = metrics([r["labels"][c] == "visible_defect" for r in usable], [r["scores"][c] for r in usable], 0)
        view_metrics[c] = dict(**m, reviewed_scorable=len(labelled))
    colors = {
        col: evaluate([r for r in table if r["color"] == col])
        for col in ("Red", "Blue", "White", "Yellow")
        if any(r["color"] == col for r in table)
    }
    dump(
        "test.json", {"overall": result, "by_camera": view_metrics, "by_color": colors, "poses": table, "boxes": boxes}
    )
    print("Held out", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "test"])
    parser.add_argument("--detector", type=Path, help="Reuse a detector fitted on this experiment's training groups")
    parser.add_argument("--luminance", action="store_true", help="Normalize brightness and omit color before PatchCore")
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    args = parser.parse_args()
    if args.stage == "fit":
        run_fit(args.detector, args.luminance)
    else:
        run_test()
