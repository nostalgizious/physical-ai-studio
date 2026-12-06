# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run the recurrent DUPLO inspection controller or replay a Studio recording."""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .twocam_deploy_contract import (
        ACTION_CLIP,
        CTRL_HIGH,
        CTRL_LOW,
        DELTA_SCALE,
        JOINT_NAMES,
        WRIST_RENDER_WH,
        WRIST_SIZE,
    )
    from .twocam_progress_clock import DECISION_S, ProgressClock
    from .twocam_rgb_height import RGBHeightMap
else:
    from twocam_deploy_contract import (
        ACTION_CLIP,
        CTRL_HIGH,
        CTRL_LOW,
        DELTA_SCALE,
        JOINT_NAMES,
        WRIST_RENDER_WH,
        WRIST_SIZE,
    )
    from twocam_progress_clock import DECISION_S, ProgressClock
    from twocam_rgb_height import RGBHeightMap


def six_floats(values, name):
    vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (6,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain six finite values in actuator order")
    return vector


def wrist_tensor(rgb):
    image = np.asarray(rgb)
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] == 0
        or abs(image.shape[1] / image.shape[0] - 16 / 9) > 0.02
    ):
        raise ValueError("Wrist camera requires a full 16:9 RGB uint8 frame (H, W, 3)")
    # Preserve the calibrated full optical field, then reproduce RigVision.wrist's
    # 72 -> 48 adaptive area pooling (including its overlapping fractional bins).
    optical = cv2.resize(image, WRIST_RENDER_WH, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(optical).permute(2, 0, 1)[None].float() / 255
    return (F.interpolate(tensor, size=WRIST_SIZE, mode="area") * 255).round().byte().numpy()


class Controller:
    """One physical handoff episode. All joint positions are simulator-frame radians."""

    def __init__(self, actor):
        self.actor = actor
        self.camera_every = actor.contract["camera_every"]
        self.cached_images = None
        self.estimator = RGBHeightMap(device="cpu")
        self.clock = ProgressClock(1, "cpu")
        self.scale = np.asarray(DELTA_SCALE, dtype=np.float32)
        self.low = np.asarray(CTRL_LOW, dtype=np.float32)
        self.high = np.asarray(CTRL_HIGH, dtype=np.float32)
        self.last_target = None
        self.raw_target = None
        self.hidden = np.zeros((1, 1, actor.hidden_size), dtype=np.float32)
        self.decisions = 0

    def reset(self, q_rad):
        self.last_target = six_floats(q_rad, "handoff position").copy()
        self.raw_target = self.last_target.copy()
        self.hidden.fill(0)
        self.cached_images = None
        self.clock.reset(torch.tensor([0]))
        self.decisions = 0

    def set_applied(self, target_rad):
        """Use the command actually sent when the hardware limits an endpoint."""
        if self.last_target is None:
            raise RuntimeError("Reset the controller at handoff first")
        self.last_target = six_floats(target_rad, "applied target").copy()

    def images(self, top_rgb, side_rgb, wrist_rgb):
        if self.cached_images is None or self.decisions % self.camera_every == 0:
            heightmap = self.estimator.from_rgb(top_rgb, side_rgb).numpy()
            self.cached_images = (heightmap, wrist_tensor(wrist_rgb))
        return self.cached_images

    def step(self, top_rgb, side_rgb, wrist_rgb, q_rad, qdot_rad_s):
        return self.step_inputs(*self.images(top_rgb, side_rgb, wrist_rgb), q_rad, qdot_rad_s)

    def step_inputs(self, heightmap, wrist, q_rad, qdot_rad_s):
        if self.last_target is None:
            raise RuntimeError("Reset the controller at handoff first")
        q = six_floats(q_rad, "measured position")
        qdot = six_floats(qdot_rad_s, "measured velocity")
        proprio = np.concatenate((q, qdot * 0.3, (self.last_target - q) / self.scale))[None]
        if self.decisions:
            # These velocities are measured after the PREVIOUS decision's motion.
            self.clock.update(torch.from_numpy(qdot[None]))
        try:
            action, hidden = self.actor.step(heightmap, wrist, proprio, self.clock.features().numpy(), self.hidden)
            if np.shape(action) != (1, 6) or np.shape(hidden) != self.hidden.shape:
                raise ValueError("Unexpected actor action or GRU state shape")
            if not np.isfinite(action).all() or not np.isfinite(hidden).all():
                raise ValueError("Nonfinite action or GRU state")
        except Exception:
            self.last_target = None  # An interrupted decision needs a fresh handoff.
            raise
        self.raw_target = q + np.clip(action[0], -ACTION_CLIP, ACTION_CLIP) * self.scale
        self.last_target = np.clip(self.raw_target, self.low, self.high)
        self.hidden = np.array(hidden, dtype=np.float32, copy=True)
        self.decisions += 1
        return self.last_target.copy()


@contextmanager
def recording_root(source: Path):
    if source.is_dir():
        yield source
        return
    with zipfile.ZipFile(source) as archive, TemporaryDirectory(prefix="twocam-replay-") as tmp:
        infos = [p for p in archive.namelist() if Path(p).parts[-2:] == ("meta", "info.json")]
        if len(infos) != 1:
            raise ValueError("Expected one Studio dataset with meta/info.json in the zip")
        root = Path(infos[0]).parents[1]
        for name in archive.namelist():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid dataset archive member {name!r}")
            if path.is_relative_to(root) and path.relative_to(root).parts[:1] in (("meta",), ("data",), ("videos",)):
                archive.extract(name, tmp)
        yield Path(tmp) / root


@dataclass(frozen=True)
class ReplayConfig:
    dataset: Path
    model: Path
    camera_only: bool = False
    hardware_config: Path | None = None
    backend: str = "openvino"
    device: str = "CPU"
    compare_checkpoint: Path | None = None
    episodes: list[int] | None = None
    steps: int = 64
    threads: int = 1
    report: Path | None = None


def replay(args: ReplayConfig):
    if __package__:
        from .twocam_export import load_actor, sha256
        from .twocam_rgb_replay import StudioRGB, timing_summary
    else:
        from twocam_export import load_actor, sha256
        from twocam_rgb_replay import StudioRGB, timing_summary

    if args.steps < 1 or args.threads < 1:
        raise ValueError("Steps and threads must be positive")
    if args.camera_only == (args.hardware_config is not None):
        raise ValueError("Choose one replay mode: camera-only or the recording arm's calibration")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    controller = Controller(load_actor(args.model, args.backend, args.device))
    reference = None
    source_sha = (
        json.loads((args.model / "manifest.json").read_text())["duplo_export"]["checkpoint"]["sha256"]
        if args.backend == "openvino"
        else sha256(args.model)
    )
    if args.compare_checkpoint:
        if sha256(args.compare_checkpoint) != source_sha:
            raise ValueError("The comparison checkpoint differs from the model's source")
        reference = Controller(load_actor(args.compare_checkpoint, "torch", "CPU"))
    calibration = None
    if args.hardware_config:
        if __package__:
            from .twocam_hardware import JointCalibration
        else:
            from twocam_hardware import JointCalibration
        calibration = JointCalibration.from_dict(json.loads(args.hardware_config.read_text())["joint_calibration"])

    records, processing_ms, inference_ms = [], [], []
    max_target_error = max_hidden_error = 0.0
    with recording_root(args.dataset) as root, closing(StudioRGB(root, include_state=calibration is not None)) as data:
        indices = None
        if calibration:
            names = data.info["features"]["observation.state"]["names"]
            expected = [f"{name}.pos" for name in JOINT_NAMES]
            if len(names) != len(set(names)) or set(names) != set(expected):
                raise ValueError(f"Unexpected recorded follower joint names {names}")
            indices = [names.index(name) for name in expected]
        episodes = args.episodes if args.episodes is not None else sorted(data.episodes)
        for episode in episodes:
            if episode not in data.episodes:
                raise ValueError(f"Unknown episode {episode}")
            length = int(data.episodes[episode]["length"])
            prior_q, prior_time, last_frame = None, None, -1
            for tick in range(int(np.ceil(length / data.fps / DECISION_S))):
                frame = round(tick * DECISION_S * data.fps)
                if frame >= length:
                    break
                if frame <= last_frame:
                    raise ValueError("Recording frame rate is too low for a 12.5 Hz replay")
                last_frame = frame
                images, meta = data.images(episode, frame, ("top", "side", "wrist"))
                timestamp = meta["episode_timestamp_s"]
                q = np.zeros(6, dtype=np.float32)
                if calibration:
                    normalized = np.asarray(data.rows[episode, frame]["observation.state"])[indices]
                    q = calibration.normalized_to_radians(normalized)
                if prior_q is None:
                    controller.reset(q)
                    if reference is not None:
                        reference.reset(q)
                    qdot = np.zeros(6, dtype=np.float32)
                else:
                    if timestamp <= prior_time:
                        raise ValueError("Non-increasing joint timestamp")
                    qdot = (q - prior_q) / (timestamp - prior_time)
                start = time.perf_counter()
                maps = controller.images(images["top"], images["side"], images["wrist"])
                encoded = time.perf_counter()
                target = controller.step_inputs(*maps, q, qdot)
                stop = time.perf_counter()
                inference_ms.append((stop - encoded) * 1000)
                processing_ms.append((stop - start) * 1000)
                if reference is not None:
                    expected = reference.step_inputs(*maps, q, qdot)
                    target_error = float(np.max(np.abs(target - expected)))
                    hidden_error = float(np.max(np.abs(controller.hidden - reference.hidden)))
                    max_target_error = max(max_target_error, target_error)
                    max_hidden_error = max(max_hidden_error, hidden_error)
                    if max(target_error, hidden_error) > 1e-4:
                        raise ValueError(
                            f"Replay parity failed at episode {episode} frame {frame}: "
                            f"target error {target_error:g} rad, hidden error {hidden_error:g}"
                        )
                records.append({
                    "episode": episode,
                    "frame": frame,
                    "timestamp_s": timestamp,
                    "target_rad": target.tolist(),
                    "inference_ms": inference_ms[-1],
                    "preprocess_and_inference_ms": processing_ms[-1],
                })
                prior_q, prior_time = q, timestamp
                if len(records) >= args.steps:
                    break
            if len(records) >= args.steps:
                break
    if not records:
        raise ValueError("The selected episodes contain no observations")
    summary = {
        "backend": args.backend,
        "device": args.device,
        "dataset": str(args.dataset.resolve()),
        "checkpoint_sha256": source_sha,
        "joint_feedback": "measured_normalized_with_calibration" if calibration else "synthetic_zero_radians",
        "requested_steps": args.steps,
        "decisions": len(records),
        "episodes": sorted({r["episode"] for r in records}),
        "inference_ms": timing_summary(inference_ms),
        "preprocess_and_inference_ms": timing_summary(processing_ms),
        "over_80ms": sum(t > DECISION_S * 1000 for t in processing_ms),
    }
    if args.hardware_config:
        summary["hardware_config_sha256"] = sha256(args.hardware_config)
    if reference is not None:
        summary["torch_comparison"] = {
            "max_target_error_rad": max_target_error,
            "max_hidden_error": max_hidden_error,
            "absolute_tolerance": 1e-4,
        }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".replay-", dir=args.report.parent) as tmp:
            staged = Path(tmp) / "report.json"
            staged.write_text(json.dumps({**summary, "frames": records}, indent=2, allow_nan=False) + "\n")
            staged.replace(args.report)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Studio LeRobot v3 dataset root or zip")
    parser.add_argument("--model", required=True, type=Path, help="Export directory or Torch checkpoint")
    parser.add_argument("--backend", choices=("openvino", "torch"), default="openvino")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--compare-checkpoint", type=Path, help="Compare every target and recurrent state to PyTorch")
    feedback = parser.add_mutually_exclusive_group(required=True)
    feedback.add_argument("--hardware-config", type=Path, help="Measured calibration of the recording arm")
    feedback.add_argument("--camera-only", action="store_true", help="Exercise recorded RGB with synthetic zero joints")
    parser.add_argument("--episodes", nargs="+", type=int)
    parser.add_argument("--steps", type=int, default=64, help="Maximum decisions across the chosen episodes")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--report", type=Path, help="Write targets and timing for each decision")
    print(json.dumps(replay(ReplayConfig(**vars(parser.parse_args()))), indent=2))


if __name__ == "__main__":
    main()
