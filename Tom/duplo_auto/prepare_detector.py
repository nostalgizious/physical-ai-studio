"""Build a reproducible single-class polygon dataset for this project's first photos and rig."""

import argparse
import json
import random
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from .pipeline import DATA, WORK

HERE = Path(__file__).resolve().parent
RECORDING = Path.home() / "Downloads/data/20261205_180609"
SIZE = (480, 360)


def silhouette(image: np.ndarray, box: tuple | None = None, wrist: bool = False) -> np.ndarray:
    """Bootstrap a silhouette in the known single-brick tabletop or annotated rig region."""
    height, width = image.shape[:2]
    x, y, r, b = box or (0, 0, width, height)
    hue, sat, val = cv.split(cv.cvtColor(image[y:b, x:r], cv.COLOR_BGR2HSV))
    if box:
        colored = (hue >= 147) if wrist else ((hue >= 165) | (hue <= 9))
        selected = colored & (sat > (70 if wrist else 85)) & (val > 24)
    else:
        selected = (sat >= 66) & (val >= 32)
    selected = cv.morphologyEx(selected.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv.findContours(selected, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    mask = np.zeros((height, width), np.uint8)
    if contours:

        def rank(contour: np.ndarray) -> float:
            left, top, w, h = cv.boundingRect(contour)
            # Fingers and sleeves frequently enter photos from an edge.
            edge = left == 0 or top == 0 or left + w == r - x or top + h == b - y
            return cv.contourArea(contour) * (0.12 if edge and not box else 1)

        contour = max(contours, key=rank)
        if cv.contourArea(contour) > 12:
            cv.drawContours(mask, [contour + (x, y)], -1, 255, cv.FILLED)
    return mask


def write_scene(folder: Path, split: str, name: str, frame: np.ndarray, masks: list) -> None:
    height, width = frame.shape[:2]
    rows = []
    for mask in masks:
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv.contourArea)
        polygon = cv.approxPolyDP(contour, 0.65, True).reshape(-1, 2)
        if len(polygon) >= 3 and cv.contourArea(contour) >= 16:
            xy = (polygon / (width, height)).flatten()
            rows.append("0 " + " ".join(f"{v:.6f}" for v in xy))
    if not cv.imwrite(str(folder / "images" / split / f"{name}.jpg"), frame):
        raise OSError(f"Could not write {name}")
    (folder / "labels" / split / f"{name}.txt").write_text("\n".join(rows))


def read_rig(recording: Path, split: str):
    """Yield manually located reference frames with weak pixel masks."""
    config = json.loads((HERE / "rig_examples.json").read_text())
    for filename, examples in config.items():
        cap = cv.VideoCapture(str(recording / filename))
        try:
            for idx, *coords in examples[split]:
                cap.set(cv.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode {filename}, frame {idx}")
                frame = cv.resize(frame, SIZE)
                box = tuple(round(v * 1.5) for v in coords)
                mask = silhouette(frame, box, filename.startswith("Innomaker")) if box else None
                if mask is not None and not mask.any():
                    raise ValueError(f"Empty training mask for {filename} at {idx}")
                yield f"{filename.split('_')[0]}_{idx}", frame, mask
        finally:
            cap.release()


def add_source(frame: np.ndarray, mask: np.ndarray | None, chips: list, backgrounds: list) -> None:
    if mask is None:
        backgrounds.append(frame)
        return
    x, y, w, h = cv.boundingRect(mask)
    chips.append((frame[y : y + h, x : x + w].copy(), mask[y : y + h, x : x + w].copy()))
    backgrounds.append(cv.inpaint(frame, cv.dilate(mask, np.ones((7, 7), np.uint8)), 3, cv.INPAINT_TELEA))


def composite(rng: random.Random, scene: np.ndarray, chips: list, count: int) -> tuple:
    result = scene.copy()
    masks = []
    for _ in range(count):
        chip, mask = rng.choice(chips)
        size = rng.choice([rng.randint(20, 65), rng.randint(65, 145)])
        scale = size / max(mask.shape)
        chip = cv.resize(chip, None, fx=scale, fy=scale)
        mask = cv.resize(mask, (chip.shape[1], chip.shape[0]), interpolation=cv.INTER_NEAREST)
        if rng.random() < 0.5:
            chip, mask = cv.flip(chip, 1), cv.flip(mask, 1)
        h, w = mask.shape
        x, y = rng.randrange(result.shape[1] - w), rng.randrange(result.shape[0] - h)
        full = np.zeros(result.shape[:2], np.uint8)
        full[y : y + h, x : x + w] = mask
        if any(np.count_nonzero(full & old) > 0.15 * np.count_nonzero(old) for old in masks):
            continue
        for old in masks:
            old[full > 0] = 0
        cv.copyTo(chip, mask, result[y : y + h, x : x + w])
        masks.append(full)
    return result, masks


def prepare(dataset: Path, recording: Path | None, folder: Path) -> Path:
    rng = random.Random(42)
    photos = sorted((dataset / "train/good").glob("*.jpg"))
    if len(photos) < 10:
        raise ValueError("Expected at least ten single-brick training photos in train/good")
    rng.shuffle(photos)
    for split, paths in (("train", [p for i, p in enumerate(photos) if i % 6]), ("val", photos[::6])):
        for sub in ("images", "labels"):
            (folder / sub / split).mkdir(parents=True, exist_ok=False)
        chips, backgrounds, rig_backgrounds = [], [], []
        for path in paths:
            frame = cv.resize(cv.imread(str(path), cv.IMREAD_REDUCED_COLOR_4), SIZE)
            mask = silhouette(frame)
            if not mask.any():
                raise ValueError(f"No foreground in {path}")
            write_scene(folder, split, path.stem, frame, [mask])
            add_source(frame, mask, chips, backgrounds)
        if recording and split == "train":
            for name, frame, mask in read_rig(recording, "fit"):
                write_scene(folder, split, name, frame, [] if mask is None else [mask])
                add_source(frame, mask, chips, rig_backgrounds)
        for i in range(150 if split == "train" else 32):
            backgrounds_for_scene = rig_backgrounds if rig_backgrounds and rng.random() < 0.70 else backgrounds
            frame, masks = composite(rng, rng.choice(backgrounds_for_scene), chips, rng.choice([0, 1, 2, 2, 3, 4]))
            write_scene(folder, split, f"composite_{i:03}", frame, masks)
    config = folder / "duplo.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(path=folder.resolve().as_posix(), train="images/train", val="images/val", names={0: "duplo"})
        )
    )
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA / "patchcore_split")
    parser.add_argument("--recordings", type=Path, default=RECORDING if RECORDING.exists() else None)
    parser.add_argument("--output", type=Path, default=WORK / "detector_data")
    args = parser.parse_args()
    print(prepare(args.dataset, args.recordings, args.output))
