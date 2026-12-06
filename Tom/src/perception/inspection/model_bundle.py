"""Train and compare crop-based Anomalib models on the original labeled photo split."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
from anomalib.models import Padim, Patchcore
from sklearn.metrics import roc_auc_score

from perception.inspection.brick_crops import candidates, crop

PROJECT = Path(__file__).resolve().parents[4]
DATA = PROJECT / "data/anomaly/dataset1"
BUNDLE = DATA / "inspection_v1"


def build(name: str, pretrained: bool):
    common = dict(backbone="wide_resnet50_2", pre_trained=pretrained, post_processor=False,
                  evaluator=False, visualizer=False)
    if name == "PatchCore":
        return Patchcore(coreset_sampling_ratio=0.03, **common)
    if name == "PaDiM":
        return Padim(n_features=32, **common)
    raise ValueError(f"Unknown model {name}")


def tensor(frame: np.ndarray) -> torch.Tensor:
    small = cv.resize(frame, (256, 256), interpolation=cv.INTER_AREA)
    return torch.from_numpy(cv.cvtColor(small, cv.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255


@torch.inference_mode()
def inspect(model, frame: np.ndarray) -> tuple[float, np.ndarray]:
    out = model(tensor(frame).unsqueeze(0))
    score = float(out.pred_score.item())
    heat = out.anomaly_map.squeeze().cpu().numpy()
    if not np.isfinite(score) or not np.isfinite(heat).all():
        raise ValueError("Invalid model output")
    return score, heat


def load_bundle(folder: Path):
    report = json.loads((folder / "selection.json").read_text())
    name = report["selected"]
    model = build(name, False)
    model.load_state_dict(torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True))
    return model.eval(), report


def metrics(truth: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    flagged = scores >= threshold
    missed = int(np.sum(truth & ~flagged))
    false = int(np.sum(~truth & flagged))
    return dict(missed=missed, false_alarms=false, defects=int(truth.sum()), good=int((~truth).sum()),
                recall=float(1-missed/truth.sum()), specificity=float(1-false/(~truth).sum()),
                auroc=float(roc_auc_score(truth, scores)))


def prepare(dataset: Path, output: Path) -> dict:
    rng = random.Random(42)
    subsets = {"train": [], "validation": [], "test": []}
    inventory = []
    for directory in ("train/good", "test/good", "test/defect"):
        files = sorted((dataset / directory).glob("*.jpg"))
        if len(files) < 2:
            raise ValueError(f"Need at least two JPEGs in {directory}")
        rng.shuffle(files)
        for idx, path in enumerate(files):
            split = "train" if directory == "train/good" else ("validation" if idx < len(files)//2 else "test")
            img = cv.imread(str(path))
            objects = candidates(img) if img is not None else []
            entry = dict(file=str(path.relative_to(dataset)), split=split, box=None)
            inventory.append(entry)
            if not objects:
                continue
            obj = objects[0]  # Dataset1 contains one prominent colored brick on a neutral background.
            entry["box"] = obj.box
            patch = cv.resize(crop(img, obj), (256, 256), interpolation=cv.INTER_AREA)
            subsets[split].append((path.name, patch, directory.endswith("defect")))
    (output / "photo_manifest.json").write_text(json.dumps(inventory, indent=2))
    return subsets


@torch.no_grad()
def benchmark(dataset: Path, output: Path) -> None:
    """Select model and operating point on validation; evaluate the winner on test once."""
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    random.seed(42)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    subsets = prepare(dataset, output)
    print({k: len(v) for k, v in subsets.items()}, flush=True)
    reports = {}
    for name in ("PatchCore", "PaDiM"):
        started = perf_counter()
        model = build(name, True)
        model.train()
        model.model.feature_extractor.eval()
        for start in range(0, len(subsets["train"]), 4):
            batch = torch.stack([tensor(item[1]) for item in subsets["train"][start:start+4]])
            model.model(model.pre_processor(batch))
        model.fit()
        model.eval()
        scores, truth, peaks = [], [], []
        for _, patch, defect in subsets["validation"]:
            score, heat = inspect(model, patch)
            scores.append(score)
            truth.append(defect)
            peaks.append(float(heat.max()))
        scores, truth = np.array(scores), np.array(truth)
        # Highest threshold meeting the requested validation sensitivity maximizes specificity.
        threshold = max(float(t) for t in scores if np.mean(scores[truth] >= t) >= 0.95)
        reports[name] = dict(threshold=threshold, heat_max=float(np.percentile(peaks, 95)),
                             validation=metrics(truth, scores, threshold), seconds=round(perf_counter()-started, 1))
        torch.save(model.state_dict(), output / f"{name}.pt")
        print(name, reports[name], flush=True)
        del model
    name = max(reports, key=lambda n: (reports[n]["validation"]["specificity"], reports[n]["validation"]["recall"],
                                       reports[n]["validation"]["auroc"]))
    model = build(name, False).eval()
    model.load_state_dict(torch.load(output / f"{name}.pt", weights_only=True))
    scores = np.array([inspect(model, patch)[0] for _, patch, _ in subsets["test"]])
    truth = np.array([label for _, _, label in subsets["test"]])
    report = dict(selected=name, models=reports, test=metrics(truth, scores, reports[name]["threshold"]),
                  test_scores={row[0]: float(s) for row, s in zip(subsets["test"], scores)})
    (output / "selection.json").write_text(json.dumps(report, indent=2))
    print("Selected", name, report["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "patchcore_split")
    parser.add_argument("--output", type=Path, default=BUNDLE)
    args = parser.parse_args()
    benchmark(args.data, args.output)
