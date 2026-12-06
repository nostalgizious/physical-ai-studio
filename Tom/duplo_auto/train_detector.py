"""Fine-tune a one-class YOLO11 instance segmenter on DUPLO polygons."""

import argparse
import os
from pathlib import Path

from .pipeline import WORK


def train(data: Path, run: Path, base: str, epochs: int, device: str) -> None:
    from ultralytics import YOLO

    if run.exists():
        raise FileExistsError(f"Choose a fresh --run directory: {run}")
    model = YOLO(base)
    model.train(
        data=str(data.resolve()),
        project=str(run.parent.resolve()),
        name=run.name,
        epochs=epochs,
        imgsz=384,
        batch=8,
        workers=0,
        device=device,
        seed=42,
        freeze=10,
        optimizer="AdamW",
        lr0=0.0015,
        warmup_epochs=1,
        mosaic=0.35,
        close_mosaic=2,
        hsv_h=0.04,
        degrees=12,
        translate=0.08,
        scale=0.28,
        plots=False,
        amp=False,
        save=True,
        verbose=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORK / "detector_data/duplo.yaml")
    parser.add_argument("--run", type=Path, default=WORK / "segmenter")
    parser.add_argument(
        "--base",
        default=str(WORK / "assets/yolo11n-seg.pt") if (WORK / "assets/yolo11n-seg.pt").exists() else "yolo11n-seg.pt",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    train(args.data, args.run, args.base, args.epochs, args.device)
