"""Capture normalized LEGO crops for anomaly-detection training and testing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrealsense2 as rs


@dataclass
class CaptureCounts:
    """Number of images saved in each dataset split."""

    train_good: int = 0
    test_good: int = 0
    test_defect: int = 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture one LEGO block inside a fixed inspection region.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/anomaly/brick_2x4_red"),
        help="Dataset root directory.",
    )
    parser.add_argument("--serial", help="Optional RealSense serial number.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--crop-width", type=int, default=280)
    parser.add_argument("--crop-height", type=int, default=200)
    parser.add_argument("--image-size", type=int, default=256)
    return parser.parse_args()


def _dataset_directories(root: Path) -> dict[str, Path]:
    directories = {
        "train_good": root / "train" / "good",
        "test_good": root / "test" / "good",
        "test_defect": root / "test" / "defect",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def _center_crop(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    image_height, image_width = image.shape[:2]
    width = min(width, image_width)
    height = min(height, image_height)
    left = (image_width - width) // 2
    top = (image_height - height) // 2
    right = left + width
    bottom = top + height
    return image[top:bottom, left:right], (left, top, right, bottom)


def _save_crop(crop: np.ndarray, directory: Path, image_size: int, label: str) -> Path:
    normalized = cv.resize(crop, (image_size, image_size), interpolation=cv.INTER_AREA)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    destination = directory / f"{label}_{timestamp}.png"
    if not cv.imwrite(str(destination), normalized):
        raise RuntimeError(f"OpenCV could not write {destination}")
    return destination


def _draw_overlay(
    image: np.ndarray,
    bounds: tuple[int, int, int, int],
    counts: CaptureCounts,
) -> None:
    left, top, right, bottom = bounds
    cv.rectangle(image, (left, top), (right, bottom), (0, 255, 255), 2)
    lines = (
        "Place one block inside the yellow region",
        "G: train/good   T: test/good   D: test/defect   Q: quit",
        f"Saved - train: {counts.train_good}  test good: {counts.test_good}  defects: {counts.test_defect}",
    )
    for index, line in enumerate(lines):
        cv.putText(
            image,
            line,
            (12, 28 + 26 * index),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )


def main() -> None:
    """Run the interactive RealSense anomaly-dataset collector."""
    args = _parse_args()
    if args.crop_width <= 0 or args.crop_height <= 0 or args.image_size <= 0:
        raise ValueError("Crop dimensions and image size must be positive.")

    directories = _dataset_directories(args.output.resolve())
    counts = CaptureCounts()
    pipeline = rs.pipeline()
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)

    pipeline.start(config)
    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            image = np.asanyarray(color_frame.get_data()).copy()
            crop, bounds = _center_crop(image, args.crop_width, args.crop_height)
            preview = image.copy()
            _draw_overlay(preview, bounds, counts)
            cv.imshow("LEGO anomaly dataset capture", preview)
            key = cv.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("g"):
                _save_crop(crop, directories["train_good"], args.image_size, "good")
                counts.train_good += 1
            elif key == ord("t"):
                _save_crop(crop, directories["test_good"], args.image_size, "good")
                counts.test_good += 1
            elif key == ord("d"):
                _save_crop(crop, directories["test_defect"], args.image_size, "defect")
                counts.test_defect += 1
    finally:
        pipeline.stop()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
