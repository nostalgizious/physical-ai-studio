# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Select a demonstrated starting orientation from two depth images and a wrist contour."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from depth_geometry import DepthGeometry
from inspection_sensors import InspectionSensors, augment, wrist_contour
from torch import nn

PROGRAMS = ("upright", "side_pos_x", "request_reposition")
STARTS = ("upright", "side_west", "inverted", "side_east", "side_north", "side_south", "side_oblique")
PROFILES = ("clean", "reflection", "severe", "blackout")


def approach_features(packet: dict, geometry: DepthGeometry) -> tuple[np.ndarray, bool]:
    """Pool measured tabletop height and point density in the calibrated base frame."""
    depth = packet["depth"]
    center = geometry.on_table(depth)
    features = np.zeros((2, 2, 8, 8), dtype=np.float32)
    if center is None:
        return np.zeros(272, np.float32), False
    for i, (frame, view) in enumerate(zip(geometry.frames, depth, strict=True)):
        points = frame.points(view).reshape(-1, 3)
        points = points[np.isfinite(points).all(1) & (points[:, 2] > 0.003) & (points[:, 2] < 0.045)]
        indices = np.floor((points[:, :2] - center) / 0.006 + 4).astype(int)
        inside = np.all((indices >= 0) & (indices < 8), axis=1)
        x, y = indices[inside].T
        np.maximum.at(features[i, 0], (y, x), points[inside, 2] / 0.04)
        np.add.at(features[i, 1], (y, x), 0.25)
    shape = wrist_contour(packet["wrist_rgb"])[1]
    return np.r_[np.minimum(features.ravel(), 1.5), shape].astype(np.float32), True


class SupportClassifier(nn.Module):
    """Estimate whether the observed stud orientation admits a known command program."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(272, 96), nn.ELU(), nn.Dropout(0.12), nn.Linear(96, 48), nn.ELU(), nn.Linear(48, 3)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ApproachVision:
    """Require consecutive, confident camera readings before selecting an acquisition."""

    def __init__(self, model: SupportClassifier, geometry: DepthGeometry, thresholds: np.ndarray) -> None:
        self.model = model.eval()
        self.geometry, self.thresholds = geometry, thresholds
        self.last = "observe_again"
        self.count = 0
        self.last_time = None

    @classmethod
    def load(cls, path: Path, geometry: DepthGeometry) -> ApproachVision:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(saved["programs"]) != PROGRAMS:
            raise ValueError("Incompatible camera approach checkpoint")
        model = SupportClassifier()
        model.load_state_dict(saved["model"])
        return cls(model, geometry, np.array(saved["thresholds"]))

    def update(self, packet: dict, captured_at: float) -> str:
        if not np.isfinite(captured_at) or (self.last_time is not None and captured_at <= self.last_time):
            raise ValueError("Capture times must be finite and increasing")
        if self.last_time is not None and captured_at - self.last_time > 0.25:
            self.count = 0
        self.last_time = captured_at
        features, valid = approach_features(packet, self.geometry)
        with torch.inference_mode():
            scores = self.model(torch.from_numpy(features)).softmax(-1).numpy()
        i = int(scores.argmax())
        decision = PROGRAMS[i] if valid and scores[i] >= self.thresholds[i] else "observe_again"
        self.count = self.count + 1 if decision == self.last else 1
        self.last = decision
        return decision if self.count >= 2 else "observe_again"


def collect(
    args: argparse.Namespace,
    split: str,
    rows: np.ndarray,
    rigs: tuple[InspectionSensors, ...],
    geometry: DepthGeometry,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Settle separate physical starts and capture five registered camera packets at each."""
    import mujoco
    from side_pick import initialize_start

    model = mujoco.MjModel.from_xml_path(str(args.physics_scene))
    state = mujoco.MjData(model)
    amount = args.train_per_start if split == "train" else args.test_per_start
    features, labels, types, usable = [], [], [], []
    for k in range(amount):
        source = rows[k % len(rows)]
        for start_i, start in enumerate(STARTS):
            # Pair all orientations with the same observed arm approach in every split.
            joints = source[:6] + rng.uniform(-0.008, 0.008, 6)
            xy = source[6:8] + rng.uniform([-0.003, -0.006], [0.003, 0.006])
            yaw = rng.uniform(-0.11, 0.11)
            if start in ("upright", "inverted"):
                yaw += rng.integers(4) * np.pi / 2
                support = "upright" if start == "upright" else "studs_down"
            else:
                support = "side_pos_x"
                if start == "side_oblique":
                    yaw += np.pi + rng.choice([-1, 1]) * rng.uniform(0.5, 0.95)
                else:
                    yaw += {"side_west": np.pi, "side_east": 0.0, "side_north": np.pi / 2, "side_south": -np.pi / 2}[
                        start
                    ]
            initialize_start(model, support, xy, yaw)
            mujoco.mj_resetData(model, state)
            state.qpos[:6], state.ctrl[:] = joints, joints
            mujoco.mj_step(model, state, nstep=70)
            rig = rigs[(k + start_i) % len(rigs)]
            raw = rig.capture(state.qpos)
            episode_seed = int(rng.integers(2**31))
            x, v = [], []
            for profile in PROFILES:
                series = [approach_features(augment(raw, profile, episode_seed, j), geometry) for j in range(5)]
                x.append([item[0] for item in series])
                v.append([item[1] for item in series])
            features.append(x)
            usable.append(v)
            labels.append(min(start_i, 2))
            types.append(start)
    return np.asarray(features), np.asarray(labels), np.asarray(types), np.asarray(usable)


def run(args: argparse.Namespace) -> None:
    """Train on simulated placements and calibrate the command threshold on separate arm approaches."""
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    calibration = json.loads(args.calibration.read_text())
    geometry = DepthGeometry(calibration["camera_calibration"], calibration["tabletop_bias_xy_m"])
    with np.load(args.references, allow_pickle=False) as bank:
        states, splits = bank["qpos"][:, 0], bank["split"]
        train = states[rng.permutation(np.flatnonzero(splits == "train"))]
        test = states[rng.permutation(np.flatnonzero(splits == "eval"))]
    with InspectionSensors(args.sensor_scene) as base, InspectionSensors(args.glossy_scene) as glossy:
        train_x, train_y, _, train_v = collect(args, "train", train, (base, glossy), geometry, rng)
        test_rng = np.random.default_rng(args.test_seed) if args.test_seed is not None else rng
        test_x, test_y, names, test_v = collect(args, "test", test, (base, glossy), geometry, test_rng)
    # Reserve entire arm placements from the training bank for rejection calibration.
    placement = np.repeat(np.arange(args.train_per_start) % len(train), len(STARTS))
    holdout = placement % 5 == 0
    shape = train_v.shape
    yy = np.broadcast_to(train_y[:, None, None], shape)
    xl = torch.from_numpy(train_x[train_v & ~holdout[:, None, None]])
    yl = torch.from_numpy(yy[train_v & ~holdout[:, None, None]].copy())
    xc = torch.from_numpy(train_x[holdout])
    model = SupportClassifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0002)
    weights = len(yl) / (3 * torch.bincount(yl).float())
    for _ in range(args.epochs):
        model.train()
        for ids in torch.randperm(len(xl)).split(256):
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(xl[ids]), yl[ids], weight=weights).backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        prob = model(xc).softmax(-1).numpy()
        test_probs = model(torch.from_numpy(test_x)).softmax(-1).numpy()
    pred = prob.argmax(-1)
    thresholds = np.full(3, 0.9)
    for i in range(2):
        wrong_frames = (pred == i) & (train_y[holdout, None, None] != i) & train_v[holdout]
        confidence = prob[..., i]
        if args.calibration_window == 2:
            wrong_frames = wrong_frames[..., 1:] & wrong_frames[..., :-1]
            confidence = np.minimum(confidence[..., 1:], confidence[..., :-1])
        wrong = confidence[wrong_frames]
        if len(wrong):
            thresholds[i] = max(0.90, float(wrong.max()) + 0.00001)
    torch.save(
        {"programs": PROGRAMS, "thresholds": thresholds.tolist(), "model": model.state_dict()},
        args.output / "approach.pt",
    )
    scores = {}
    for j, profile in enumerate(PROFILES):
        counts = Counter()
        by_start = {name: Counter() for name in STARTS}
        for index, y in enumerate(test_y):
            decisions = []
            for valid, scores_i in zip(test_v[index, j], test_probs[index, j], strict=True):
                top = int(scores_i.argmax())
                decisions.append(PROGRAMS[top] if valid and scores_i[top] >= thresholds[top] else "observe_again")
            decision = next(
                (b for a, b in zip(decisions, decisions[1:], strict=False) if a == b and a != "observe_again"),
                "observe_again",
            )
            if decision == PROGRAMS[y]:
                key = "correct_program" if y < 2 else "correct_reposition"
            elif decision == "observe_again":
                key = "deferred"
            elif decision == "request_reposition":
                key = "unnecessary_reposition"
            else:
                key = "wrong_program"
            counts[key] += 1
            by_start[names[index]][key] += 1
        scores[profile] = {"outcomes": dict(counts), "by_orientation": by_start}
    report = {
        "seed": args.seed,
        "test_seed": args.test_seed,
        "calibration_window": args.calibration_window,
        "independent_test_starts": len(test_y),
        "training_and_calibration_starts": len(train_y),
        "thresholds": thresholds.tolist(),
        "validation_arm_placements": int(len(np.unique(placement[holdout]))),
        "capture_profiles": PROFILES,
        "test_window_packets": 5,
        "scores": scores,
    }
    (args.output / "orientation_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    for profile, result in scores.items():
        print(profile, result["outcomes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("physics-scene", "sensor-scene", "glossy-scene", "calibration", "references", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-per-start", type=int, default=130)
    parser.add_argument("--test-per-start", type=int, default=36)
    parser.add_argument("--epochs", type=int, default=85)
    parser.add_argument("--seed", type=int, default=61391)
    parser.add_argument("--test-seed", type=int, help="Use a separate random generator for test poses and camera noise")
    parser.add_argument(
        "--calibration-window",
        type=int,
        choices=(1, 2),
        default=1,
        help="Calibrate on one packet or the two-packet agreement required at deployment",
    )
    args = parser.parse_args()
    if args.train_per_start < 2 or min(args.test_per_start, args.epochs) < 1:
        parser.error("Need at least two training placements per orientation, one test placement and one training epoch")
    run(args)
