# ruff: file-ignore[missing-copyright-notice, implicit-namespace-package]
"""Fine-tune Studio's pretrained SmolVLA on the three recorded SO-101 skills."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import TYPE_CHECKING

import lightning
import numpy as np
import pyarrow.parquet as pq
import torch
import wandb
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.utils import unflatten_dict
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities.seed import isolate_rng
from physicalai.data import DataModule, LeRobotDataModule
from physicalai.policies import SmolVLA
from physicalai.train import Trainer
from torchvision.transforms.v2 import ColorJitter

if TYPE_CHECKING:
    from collections.abc import Callable

    from lightning.pytorch.utilities.types import STEP_OUTPUT
    from physicalai.data import Dataset, Observation
    from physicalai.gyms import Gym

BASE_MODEL = "lerobot/smolvla_base"
CAMERA_SLOTS = {"top": 0, "wrist": 1, "side": 2}
# Three whole demonstrations per behavior. Episode 0 has the singleton prompt.
VALIDATION_IDS = [4, 26, 31, 36, 58, 67, 74, 81, 85]
TASK_IDS = {"approach": (0, 1), "green": (2,), "orange": (3,)}
JITTER = 0.08
TRAIN_EPOCHS = 4


def make_data(root: Path, batch_size: int, workers: int) -> tuple[DataModule, dict[str, int | list[int]]]:
    """Fit the shared input and target normalizers on the training episodes.

    Returns:
        Studio's datamodule and the split details recorded in W&B.

    Raises:
        ValueError: A validation episode is missing from the supplied export.
    """
    rows = pq.read_table(sorted((root / "meta/episodes").rglob("*.parquet"))).to_pylist()
    held_out = set(VALIDATION_IDS)
    episode_ids = {row["episode_index"] for row in rows}
    if not held_out <= episode_ids:
        msg = f"Fullpipe validation episodes missing from {root}: {sorted(held_out - episode_ids)}"
        raise ValueError(msg)
    training_ids = sorted(episode_ids - held_out)

    # The export's meta/stats.json includes validation. Pool the training episodes'
    # recorded moments with LeRobot's count-weighted aggregation for both readers.
    episode_stats = [
        unflatten_dict({k.removeprefix("stats/"): np.asarray(v) for k, v in row.items() if k.startswith("stats/")})
        for row in rows
        if row["episode_index"] not in held_out
    ]
    train_stats = aggregate_stats(episode_stats)

    def dataset(ids: list[int], transform: Callable | None = None) -> Dataset:
        raw = LeRobotDataset("local/fullpipe", root=root, episodes=ids, image_transforms=transform)
        raw.meta.stats = train_stats
        return LeRobotDataModule(dataset=raw).train_dataset

    # Green and orange select the destination. Vary illumination while preserving hue and geometry.
    train = dataset(training_ids, ColorJitter(brightness=JITTER, contrast=JITTER))
    val = dataset(VALIDATION_IDS)
    data = DataModule(
        train_dataset=train,
        val_eval_dataset=val,
        train_batch_size=batch_size,
        num_workers=workers,
    )
    split = {
        "train_episodes": len(training_ids),
        "validation_episodes": len(held_out),
        "validation_episode_ids": VALIDATION_IDS,
        "train_frames": len(train),
        "validation_frames": len(val),
    }
    return data, split


class FullpipeSmolVLA(SmolVLA):
    """Log errors for each behavior from the same prediction Studio uses for validation."""

    def validation_step(self, batch: Observation | Gym, batch_idx: int) -> torch.Tensor | dict[str, float]:
        """Compare checkpoints with the same denoising noise on each held-out batch.

        Returns:
            The native SmolVLA validation loss or rollout metrics.
        """
        with isolate_rng():
            torch.manual_seed(42 + batch_idx)
            return super().validation_step(batch, batch_idx)

    def log_action_error(self, batch: Observation, action_pred: torch.Tensor | float | None = None) -> None:
        """Average absolute joint errors over real action steps for each recorded behavior."""
        target = batch.action
        if not isinstance(target, torch.Tensor) or target.ndim != 3:  # ruff: ignore[magic-value-comparison]
            return
        if not isinstance(action_pred, torch.Tensor):
            action_pred = self.predict_action_chunk(batch)
        super().log_action_error(batch, action_pred)
        steps = min(self.config.n_action_steps, action_pred.shape[1], target.shape[1])
        errors = (action_pred[:, :steps, : target.shape[-1]].float() - target[:, :steps].float()).abs().mean(-1)
        padding = (batch.extra or {}).get("action_is_pad")
        valid = torch.ones_like(errors, dtype=torch.bool) if padding is None else ~padding[:, :steps]
        tasks = torch.as_tensor(batch.task_index, device=errors.device).reshape(-1, 1)
        for name, ids in TASK_IDS.items():
            mask = valid & torch.isin(tasks, tasks.new_tensor(ids))
            count = int(mask.sum())
            if count:
                self.log(
                    f"val/mae_{name}",
                    errors[mask].mean(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=count,
                )


class BatchProbe(Callback):
    """Measure training after the first optimizer update has allocated Adam's state."""

    def on_fit_start(self, trainer: Trainer, pl_module: SmolVLA) -> None:
        """Record the hardware assigned by Modal and start a new peak-memory measurement."""
        self.frames = 0
        device = pl_module.device
        torch.cuda.reset_peak_memory_stats(device)
        trainer.logger.experiment.summary.update({
            "gpu": torch.cuda.get_device_name(device),
            "gpu_capacity_gib": torch.cuda.get_device_properties(device).total_memory / 2**30,
        })

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: SmolVLA,
        outputs: STEP_OUTPUT,
        batch: Observation,
        batch_idx: int,
    ) -> None:
        """Count real examples and elapsed wall time for the two post-warmup updates."""
        del outputs
        torch.cuda.synchronize(pl_module.device)
        if batch_idx == 0:
            self.started = time.perf_counter()
            return
        self.frames += batch.action.shape[0]
        trainer.logger.experiment.summary["train_examples_per_second"] = self.frames / (
            time.perf_counter() - self.started
        )


def fit(args: argparse.Namespace) -> None:
    """Train with online metrics and select a checkpoint by held-out action prediction loss.

    Raises:
        torch.OutOfMemoryError: The selected physical batch exceeds available device memory.
    """
    lightning.seed_everything(42, workers=True)
    data, split = make_data(args.dataset, args.batch_size, args.workers)
    steps = TRAIN_EPOCHS * len(data.train_dataloader())
    warmup = max(1, round(0.05 * steps))
    floor_lr = args.lr / 10
    args.output.mkdir(parents=True, exist_ok=True)
    if args.probe:
        kind, short_steps = "batch-probe", 3
    elif args.smoke:
        kind, short_steps = "smoke", 1
    else:
        kind, short_steps = "finetune", 0
    config = dict(
        base_model=BASE_MODEL,
        camera_slots=CAMERA_SLOTS,
        seed=42,
        peak_lr=args.lr,
        final_lr=floor_lr,
        warmup_updates=warmup,
        schedule_updates=steps,
        max_optimizer_updates=short_steps or steps,
        max_epochs=1 if short_steps else TRAIN_EPOCHS,
        micro_batch=args.batch_size,
        effective_batch=args.batch_size,
        brightness_jitter=JITTER,
        contrast_jitter=JITTER,
        freeze_vision_encoder=True,
        train_expert_only=True,
        train_state_proj=True,
        **split,
    )
    with wandb.init(
        entity=args.entity,
        project=args.project,
        group="smolvla-fullpipe",
        job_type=kind,
        name=f"fullpipe-{kind}-{args.output.name}",
        dir=str(args.output),
        config=config,
    ) as run:
        run.define_metric("trainer/global_step")
        run.define_metric("*", step_metric="trainer/global_step", step_sync=True)
        logger = WandbLogger(experiment=run, save_dir=str(args.output), log_model=False)
        policy = FullpipeSmolVLA(
            pretrained_name_or_path=BASE_MODEL,
            image_key_reorder_map=CAMERA_SLOTS,
            num_cameras=3,
            freeze_vision_encoder=True,
            train_expert_only=True,
            train_state_proj=True,
            optimizer_lr=args.lr,
            scheduler_decay_lr=floor_lr,
            scheduler_warmup_steps=warmup,
            scheduler_decay_steps=steps,
        )
        best = ModelCheckpoint(
            dirpath=args.output / "checkpoints",
            filename="best",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
            enable_version_counter=False,
            save_on_train_epoch_end=False,
        )
        stop = EarlyStopping(monitor="val/loss", mode="min", patience=3, check_on_train_epoch_end=False)
        callbacks = [] if short_steps else [best, stop]
        if args.probe:
            callbacks.append(BatchProbe())
        trainer = Trainer(
            accelerator=args.accelerator,
            devices=1,
            precision="bf16-mixed",
            logger=logger,
            default_root_dir=str(args.output),
            callbacks=callbacks,
            enable_checkpointing=not short_steps,
            enable_progress_bar=False,
            max_epochs=1 if short_steps else TRAIN_EPOCHS,
            limit_train_batches=short_steps or 1.0,
            limit_val_batches=1 if short_steps else 1.0,
            val_check_interval=1.0 if short_steps else 0.5,
            log_every_n_steps=1 if short_steps else 10,
        )
        if not short_steps:
            run.summary["pretrained_val_loss"] = trainer.validate(policy, datamodule=data, verbose=False)[0]["val/loss"]
        try:
            trainer.fit(policy, datamodule=data)
        except torch.OutOfMemoryError:
            if args.probe:
                run.summary["batch_fits"] = False
            raise
        finally:
            if args.probe:
                run.summary["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
                run.summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        if args.probe:
            run.summary["batch_fits"] = True
        run.summary["optimizer_updates"] = trainer.global_step
        if best.best_model_score is not None:
            run.summary["best_val_loss"] = float(best.best_model_score)
            run.summary["best_checkpoint"] = best.best_model_path
        print(f"Finished {kind} at optimizer step {trainer.global_step}.", flush=True)  # ruff: ignore[print]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--accelerator", default="gpu")
    parser.add_argument("--entity", default="fsandco")
    parser.add_argument("--project", default="so101-duplo-inspection")
    short_runs = parser.add_mutually_exclusive_group()
    short_runs.add_argument(
        "--smoke",
        action="store_true",
        help="One optimizer update and one held-out batch with W&B.",
    )
    short_runs.add_argument(
        "--probe",
        action="store_true",
        help="Measure three full CUDA updates and one validation batch.",
    )
    fit(parser.parse_args())
