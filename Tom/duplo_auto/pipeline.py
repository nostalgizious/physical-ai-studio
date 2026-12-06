"""Segment a BGR camera frame and score every sufficiently resolved visible DUPLO."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2 as cv
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data/anomaly/dataset1"
WORK = DATA / "duplo_auto"
WEIGHTS = WORK / "segmenter/weights/best.pt"
MODEL = WORK / "anomaly"
FILL = 118
MIN_SIDE = 48
CONFIDENCE = 0.32
CROP_SIZE = 256


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass
class Brick:
    """The box is xyxy, with an exclusive far corner. Mask and heat use box-local pixels."""

    box: tuple[int, int, int, int]
    confidence: float
    mask: np.ndarray
    status: str = "Unscored"
    score: float | None = None
    heat: np.ndarray | None = None


@dataclass
class Inspection:
    bricks: list[Brick]
    threshold: float

    @property
    def count(self) -> int:
        return len(self.bricks)

    @property
    def status(self) -> str:
        if any(b.status == "Anomaly" for b in self.bricks):
            return "Anomaly detected"
        if not self.bricks:
            return "No DUPLO detected"
        if any(b.status != "Normal" for b in self.bricks):
            return "Closer view needed"
        return "No anomaly seen"


class DuploFilter:
    """Predict one binary foreground mask per visible brick, across all trained colors."""

    def __init__(self, weights: Path = WEIGHTS, confidence: float = CONFIDENCE):
        from ultralytics import YOLO

        if not weights.is_file():
            raise FileNotFoundError(f"Missing DUPLO segmenter: {weights}")
        self.model = YOLO(str(weights))
        if self.model.names != {0: "duplo"} or self.model.task != "segment":
            raise ValueError("Select the trained single-class DUPLO segmentation checkpoint.")
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[Brick]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size:
            raise ValueError("Expected a nonempty uint8 BGR camera frame")
        height, width = frame.shape[:2]
        scale = min(1, 640 / max(width, height))
        small = (
            cv.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv.INTER_AREA)
            if scale < 1
            else frame
        )
        output = self.model.predict(
            small, imgsz=480, conf=self.confidence, device="cpu", retina_masks=True, verbose=False
        )[0]
        if output.masks is None:
            return []
        found = []
        for pixels, confidence in zip(output.masks.data.cpu().numpy(), output.boxes.conf.tolist(), strict=True):
            pixels = pixels.astype(np.uint8)
            x, y, w, h = cv.boundingRect(pixels)
            if w == 0 or h == 0:
                continue
            sx, sy = width / pixels.shape[1], height / pixels.shape[0]
            left, top = int(x * sx), int(y * sy)
            right, bottom = min(width, int(np.ceil((x + w) * sx))), min(height, int(np.ceil((y + h) * sy)))
            mask = cv.resize(
                pixels[y : y + h, x : x + w], (right - left, bottom - top), interpolation=cv.INTER_NEAREST
            ).astype(bool)
            item = Brick((left, top, right, bottom), confidence, mask)
            at_edge = left <= 1 or top <= 1 or right >= width - 1 or bottom >= height - 1
            # A narrow sliver entering the frame has too little of the 2x2 silhouette to identify.
            if at_edge and min(w, h) < 0.35 * max(w, h):
                continue
            if min(right - left, bottom - top) < MIN_SIDE:
                item.status = "Too small"
            elif at_edge:
                item.status = "At frame edge"
            found.append(item)
        return sorted(found, key=lambda item: item.box[:2])


def patch_for(frame: np.ndarray, brick: Brick) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Place the full-resolution foreground on neutral gray with fixed square padding."""
    x, y, r, b = brick.box
    w, h = r - x, b - y
    side = max(1, round(1.16 * max(w, h)))
    scale = CROP_SIZE / side
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (CROP_SIZE - sw) // 2, (CROP_SIZE - sh) // 2
    roi = frame[y:b, x:r].copy()
    roi[~brick.mask] = FILL
    patch = np.full((CROP_SIZE, CROP_SIZE, 3), FILL, np.uint8)
    patch[top : top + sh, left : left + sw] = cv.resize(
        roi, (sw, sh), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    )
    mask = np.zeros((CROP_SIZE, CROP_SIZE), bool)
    mask[top : top + sh, left : left + sw] = (
        cv.resize(brick.mask.astype(np.uint8), (sw, sh), interpolation=cv.INTER_NEAREST) > 0
    )
    return patch, mask, (left, top, sw, sh)


def score_patch(model, patch: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray]:
    from perception.inspection.model_bundle import inspect

    _, raw = inspect(model, patch)
    heat = cv.resize(raw, (CROP_SIZE, CROP_SIZE))
    return float(np.percentile(heat[mask], 99)), heat


class DuploInspector:
    """Load once, then call inspect(frame_bgr) on any frame from the feed."""

    def __init__(self, detector: Path = WEIGHTS, bundle: Path = MODEL):
        import torch
        from perception.inspection.model_bundle import build

        torch.set_num_threads(min(6, torch.get_num_threads()))
        settings = json.loads((bundle / "model.json").read_text())
        if digest(detector) != settings["detector_sha256"]:
            raise ValueError("The anomaly model must be fitted with this segmentation checkpoint.")
        self.filter = DuploFilter(detector, settings["detector_confidence"])
        self.model = build("PatchCore", False)
        self.model.load_state_dict(torch.load(bundle / "patchcore.pt", weights_only=True, map_location="cpu"))
        self.model.eval()
        self.threshold = settings["threshold"]
        self.heat_high = settings["heat_high"]
        self.heat_low = settings["heat_low"]

    def inspect(self, frame_bgr: np.ndarray) -> Inspection:
        bricks = self.filter.detect(frame_bgr)
        for brick in bricks:
            if brick.status != "Unscored":
                continue
            patch, mask, (left, top, w, h) = patch_for(frame_bgr, brick)
            brick.score, heat = score_patch(self.model, patch, mask)
            brick.status = "Anomaly" if brick.score >= self.threshold else "Normal"
            warped = cv.resize(heat[top : top + h, left : left + w], brick.mask.shape[::-1])
            brick.heat = np.where(brick.mask, warped, 0).astype(np.float32)
        return Inspection(bricks, self.threshold)

    def inspect_feed(self, capture: cv.VideoCapture) -> Iterator[tuple[np.ndarray, Inspection]]:
        """Yield inspected frames until the supplied OpenCV capture ends. Caller owns capture."""
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame, self.inspect(frame)
