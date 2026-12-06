"""Fit Anomalib PatchCore on detector-masked healthy bricks, then calibrate and test."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import cv2 as cv
import numpy as np

from .pipeline import CONFIDENCE, DATA, MIN_SIDE, MODEL, WEIGHTS, DuploFilter, digest, patch_for, score_patch


def split_photos(dataset: Path, manifest: Path | None = None) -> Iterator[tuple[str, bool, Path]]:
    if manifest is not None:
        groups, seen = {}, set()
        for row in json.loads(manifest.read_text(encoding="utf-8-sig")):
            split, defect, group = row["split"], row["defect"], row["group"]
            path = (dataset / row["file"]).resolve()
            if not path.is_relative_to(dataset.resolve()) or path in seen or not path.is_file():
                raise ValueError(f"Invalid or repeated photo in the manifest: {path}")
            if (
                split not in {"train", "validation", "test"}
                or not isinstance(defect, bool)
                or (split == "train" and defect)
            ):
                raise ValueError(f"Invalid split or defect label for {path}")
            if not group or groups.setdefault(group, split) != split:
                raise ValueError(f"Empty group or group shared across splits: {group}")
            seen.add(path)
            yield split, defect, path
        return
    rng = random.Random(42)
    for group in ("train/good", "test/good", "test/defect"):
        paths = sorted(p for p in (dataset / group).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(paths) < 2:
            raise ValueError(f"Need at least two labeled photos in {dataset / group}")
        rng.shuffle(paths)
        for i, path in enumerate(paths):
            split = "train" if group == "train/good" else ("validation" if i < len(paths) // 2 else "test")
            yield split, group.endswith("defect"), path


def read_photo(path: Path) -> np.ndarray:
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read {path}")
    return image


def sample_video(path: Path, seconds: float) -> Iterator[tuple[int, np.ndarray]]:
    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot read {path}")
        fps = cap.get(cv.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"No frame rate for {path}")
        stride = max(1, round(seconds * fps))
        index = 0
        while cap.grab():
            if index % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise OSError(f"Cannot decode frame {index} of {path}")
                yield index, frame
            index += 1
    finally:
        cap.release()


def fit(
    dataset: Path, detector: Path, out: Path, videos: list[Path], stride: float, manifest: Path | None = None
) -> None:
    import torch
    from perception.inspection.model_bundle import build, metrics, tensor

    if stride <= 0:
        raise ValueError("The video sampling interval must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    segmenter = DuploFilter(detector)
    subsets = {"train": [], "validation": [], "test": []}
    inventory = []
    dataset = dataset.resolve()
    for split, defect, path in split_photos(dataset, manifest):
        frame = read_photo(path)
        bricks = segmenter.detect(frame)
        row = dict(file=path.relative_to(dataset).as_posix(), split=split, defect=defect, detected=len(bricks))
        inventory.append(row)
        # Image labels apply to the sole brick in these particular photos.
        if len(bricks) != 1 or bricks[0].status != "Unscored":
            row["skipped"] = bricks[0].status if len(bricks) == 1 else "Expected one brick"
            continue
        patch, mask, _ = patch_for(frame, bricks[0])
        directory = out / "filtered" / split / ("defect" if defect else "good")
        directory.mkdir(parents=True, exist_ok=True)
        if not cv.imwrite(str(directory / f"{len(inventory):04d}_{path.name}.png"), patch):
            raise OSError(f"Could not save filtered {path.name}")
        subsets[split].append((patch, mask, defect, row))
    print("Scorable photos", {k: len(v) for k, v in subsets.items()}, flush=True)
    model = build("PatchCore", True)
    model.train()
    model.model.feature_extractor.eval()
    batch = []
    n_fit = 0

    def collect(patch: np.ndarray) -> None:
        nonlocal n_fit
        batch.append(tensor(patch))
        n_fit += 1
        if len(batch) == 4:
            model.model(model.pre_processor(torch.stack(batch)))
            batch.clear()

    with torch.no_grad():
        for patch, _, _, _ in subsets["train"]:
            collect(patch)
        for path in videos:
            video_count = 0
            for idx, frame in sample_video(path, stride):
                for brick in segmenter.detect(frame):
                    if brick.status == "Unscored":
                        patch, _, _ = patch_for(frame, brick)
                        collect(patch)
                        video_count += 1
                        inventory.append(dict(file=str(path), frame=idx, box=brick.box, split="train", defect=False))
            if not video_count:
                raise ValueError(f"No scorable normal video examples in {path}")
        if not n_fit:
            raise ValueError("No scorable normal training bricks")
        if batch:
            model.model(model.pre_processor(torch.stack(batch)))
        model.fit()
        model.eval()
        report = dict(
            detector_sha256=digest(detector),
            detector_confidence=CONFIDENCE,
            min_side=MIN_SIDE,
            fit_instances=n_fit,
            model="Anomalib PatchCore",
            score="99th percentile inside foreground",
        )
        for split in ("validation", "test"):
            scores, labels = [], []
            for patch, mask, defect, row in subsets[split]:
                score, _ = score_patch(model, patch, mask)
                scores.append(score)
                labels.append(defect)
                row["score"] = score
            if len(set(labels)) != 2:
                raise ValueError(f"Need scorable healthy and defective examples in {split}")
            values, truth = np.array(scores), np.array(labels)
            if split == "validation":
                threshold = max(float(t) for t in values if np.mean(values[truth] >= t) >= 0.95)
                report.update(
                    threshold=threshold,
                    heat_low=float(np.quantile(values[~truth], 0.1)) * 0.5,
                    heat_high=max(threshold + 1, float(np.quantile(values, 0.95))),
                )
            report[split] = metrics(truth, values, report["threshold"])
            report[split]["input_photos"] = sum(row["split"] == split for row in inventory)
            report[split]["skipped"] = sum(row["split"] == split and "skipped" in row for row in inventory)
            print(split, report[split], flush=True)
        torch.save(model.state_dict(), out / "patchcore.pt")
        (out / "model.json").write_text(json.dumps(report, indent=2))
        (out / "photos.json").write_text(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA / "patchcore_split")
    parser.add_argument("--detector", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=MODEL)
    parser.add_argument(
        "--normal-video",
        type=Path,
        action="append",
        default=[],
        help="Recording with exclusively known-good bricks. May be repeated.",
    )
    parser.add_argument("--stride-seconds", type=float, default=1.0)
    parser.add_argument("--manifest", type=Path, help="JSON array of file, split, group and boolean defect fields")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh --output for this fit.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        fit(args.dataset, args.detector, bundle, args.normal_video, args.stride_seconds, args.manifest)
        bundle.rename(args.output)
