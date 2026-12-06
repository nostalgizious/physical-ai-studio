"""Train and evaluate a PatchCore model on captured LEGO crops."""

from __future__ import annotations

import argparse
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the LEGO PatchCore baseline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/anomaly/brick_2x4_red"),
        help="Dataset root created by brick-capture-anomaly.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/brick_2x4_red/patchcore"),
        help="Training logs and checkpoints directory.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    return parser.parse_args()


def _image_count(directory: Path) -> int:
    extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
    return sum(path.suffix.lower() in extensions for path in directory.glob("*"))


def _validate_dataset(root: Path) -> None:
    required = {
        "training normal": root / "train" / "good",
        "test normal": root / "test" / "good",
        "test defect": root / "test" / "defect",
    }
    problems = [
        f"{label}: {directory}"
        for label, directory in required.items()
        if not directory.is_dir() or _image_count(directory) == 0
    ]
    if problems:
        details = "\n  ".join(problems)
        raise ValueError(f"Dataset directories are missing or empty:\n  {details}")


def main() -> None:
    """Train PatchCore and evaluate its image-level anomaly predictions."""
    args = _parse_args()
    data_root = args.data.resolve()
    _validate_dataset(data_root)

    # Keep camera and calibration tools importable without the optional ML stack.
    try:
        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
    except ImportError as exc:
        raise RuntimeError(
            'Anomalib is not installed. Run: python -m pip install "anomalib[cpu]"',
        ) from exc

    datamodule = Folder(
        name="brick_2x4_red",
        root=data_root,
        normal_dir="train/good",
        normal_test_dir="test/good",
        abnormal_dir="test/defect",
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.workers,
    )
    model = Patchcore()
    engine = Engine(default_root_dir=args.results.resolve())
    engine.fit(model=model, datamodule=datamodule)
    engine.test(model=model, datamodule=datamodule)


if __name__ == "__main__":
    main()
