# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Learn and evaluate camera evidence for a failed lift and a supported retry."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from grasp_retry import retry_decision
from inspection_sensors import FEATURE_DIM, InspectionSensors, augment, encode, quality
from torch import nn

STATES = ("on_table", "held_clear", "transition")
PROFILES = ("clean", "reflection", "severe", "blackout")
SAMPLE_DT = 0.08


class GraspVerifier(nn.Module):
    """Classify the synchronized depth and wrist evidence at a lift or recovery check."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURE_DIM))
        self.register_buffer("scale", torch.ones(FEATURE_DIM))
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, len(STATES)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(((features - self.mean) / self.scale).clamp(-8, 8))


class VisualLiftCheck:
    """Consume camera packets at the end of a commanded lift or supported recovery.

    A failed grasp requests recovery. A supported, stationary open-jaw recovery
    can offer a retry to the VLA. It takes a new explicit command to start one.
    """

    def __init__(self, model: GraspVerifier, *, threshold: float = 0.85) -> None:
        self.model = model.eval()
        self.threshold = threshold
        self.started = {"on_table": None, "held_clear": None}
        self.last_time: float | None = None

    @classmethod
    def load(cls, path: Path) -> VisualLiftCheck:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(saved["states"]) != STATES or saved["feature_dim"] != FEATURE_DIM:
            raise ValueError("Incompatible camera verifier checkpoint")
        model = GraspVerifier()
        model.load_state_dict(saved["model"])
        return cls(model, threshold=saved["threshold"])

    def update(self, raw: dict[str, np.ndarray], time_s: float, phase: str, jaw_rad: float, jaw_speed: float) -> str:
        """Run with two real metric depth images, wrist RGB and measured jaw encoders."""
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(encode(raw)))
        return self.decision(
            logits.softmax(-1).numpy(), bool(quality(raw)["usable"]), time_s, phase, jaw_rad, jaw_speed
        )

    def decision(
        self, probs: np.ndarray, usable: bool, time_s: float, phase: str, jaw_rad: float, jaw_speed: float
    ) -> str:
        """Require consistent, fresh camera evidence for at least 0.16 seconds."""
        if phase not in ("lift_check", "recovery_check"):
            raise ValueError("Expected an end-of-lift or supported recovery check")
        if self.last_time is not None and time_s <= self.last_time:
            raise ValueError("Camera timestamps must increase")
        continuous = self.last_time is not None and time_s - self.last_time <= 1.6 * SAMPLE_DT
        self.last_time = time_s
        if not continuous:
            self.started = dict.fromkeys(self.started)
        for i, state in enumerate(STATES[:2]):
            if usable and np.isfinite(probs[i]) and probs[i] >= self.threshold:
                if self.started[state] is None:
                    self.started[state] = time_s
            else:
                self.started[state] = None
        stable = {k for k, start in self.started.items() if start is not None and time_s - start >= 0.16 - 1e-6}
        if phase == "lift_check" and "held_clear" in stable:
            return "grasp_confirmed"
        if phase == "lift_check" and "on_table" in stable:
            return "failed_grasp"
        if phase == "recovery_check" and "on_table" in stable and jaw_rad >= 0.45 and abs(jaw_speed) <= 0.15:
            return "retry_available"
        return "observe_again"


class VisualRetryGate:
    """Translate camera decisions and an explicit VLA request into a new attempt ID."""

    def __init__(self, max_attempts: int = 2) -> None:
        if max_attempts < 1:
            raise ValueError("At least one attempt is needed")
        self.max_attempts = max_attempts
        self.attempt = 1
        self.state = "checking_lift"
        self.seen: set[str] = set()

    def observe(self, phase: str, decision: str) -> str:
        """Require a failed lift and independently confirmed open-jaw support before a retry."""
        if self.state == "checking_lift" and phase == "lift_check":
            if decision == "failed_grasp":
                self.state = "recover_to_support" if self.attempt < self.max_attempts else "exhausted"
            elif decision == "grasp_confirmed":
                self.state = "continue_inspection"
        elif self.state in ("recover_to_support", "retry_available") and phase == "recovery_check":
            self.state = "retry_available" if decision == "retry_available" else "recover_to_support"
        return self.state

    def request_retry(self, command: dict) -> dict:
        """Consume a unique request, leaving the supported part stationary until accepted."""
        reason = retry_decision(command, self.attempt, self.state, self.seen)
        if reason == "authorized":
            self.attempt += 1
            self.state = "checking_lift"
        return {"accepted": reason == "authorized", "reason": reason, "attempt_id": self.attempt, "state": self.state}


def capture_windows(trace: dict, event: dict) -> list[tuple[str, int, np.ndarray]]:
    """Sample five independent-in-time camera packets around each decision."""
    phases = trace["phase"]
    windows = []
    for attempt in event["attempts"]:
        i = attempt["attempt_index"]
        for kind, phase in (("lift_check", f"lift_check_{i}"), ("recovery_check", f"recovery_{i}_observe_supported")):
            idx = np.flatnonzero(phases == phase)
            if idx.size:
                windows.append((kind, i, idx[-17::4]))
        # Real contact transition frames teach the verifier to defer while moving.
        for phase in (f"attempt_{i}_pinch", f"lift_{i}", f"recovery_{i}_open"):
            idx = np.flatnonzero(phases == phase)
            if idx.size:
                windows.append((phase, i, idx[[len(idx) // 5, len(idx) // 2, 3 * len(idx) // 4]]))
    return windows


def collect(args: argparse.Namespace) -> None:
    """Render and label physical hard-start clips; all augmentations share the same label."""
    profiles = PROFILES if args.test else PROFILES[:3]
    records = {
        k: []
        for k in (
            "features",
            "usable",
            "label",
            "episode",
            "orientation",
            "attempt",
            "kind",
            "outcome",
            "time",
            "jaw",
            "jaw_speed",
            "profile",
        )
    }
    files = sorted(args.rollouts.glob("challenge-*.npz"))
    if not files:
        raise ValueError(f"No challenging-start episodes in {args.rollouts}")
    with InspectionSensors(args.scene) as rig:
        for episode, file in enumerate(files):
            event = json.loads(file.with_suffix(".json").read_text())
            with np.load(file, allow_pickle=False) as trace:
                for kind, attempt, indices in capture_windows(trace, event):
                    sample = rig.capture(trace["qpos"][indices])
                    for offset, i in enumerate(indices):
                        raw = {name: pixels[offset] for name, pixels in sample.items()}
                        t = trace["time_s"][i]
                        fixed, moving, table = trace["contacts"][i]
                        z = trace["qpos"][i, 8]
                        start_z = event["attempts"][attempt]["command"]["observed_pose_before_command"]["brick_pos_m"][
                            2
                        ]
                        label = (
                            0
                            if table and not (fixed or moving)
                            else (1 if fixed and moving and not table and z > 0.055 and z - start_z >= 0.045 else 2)
                        )
                        for profile in profiles:
                            pixels = augment(
                                raw, profile, seed=int(event["seed"]) + 17 * episode, step=round(t / SAMPLE_DT)
                            )
                            row = (
                                encode(pixels),
                                quality(pixels)["usable"],
                                label,
                                event["episode_id"],
                                event["start"],
                                attempt,
                                kind,
                                event["attempts"][attempt]["bilateral_lift_success"],
                                t,
                                trace["qpos"][i, 5],
                                trace["qvel"][i, 5],
                                profile,
                            )
                            for column, value in zip(records.values(), row, strict=True):
                                column.append(value)
            if (episode + 1) % 20 == 0:
                print(f"Captured {episode + 1}/{len(files)} hard-start episodes", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **{key: np.asarray(value) for key, value in records.items()})


def fit(args: argparse.Namespace) -> None:
    """Fit only on complete training-group episodes; keep a disjoint validation group."""
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with np.load(args.data, allow_pickle=False) as data:
        ids = rng.permutation(np.unique(data["episode"]))
        nval = max(1, len(ids) // 6)
        good = data["usable"] & (data["profile"] != "blackout")
        train = good & np.isin(data["episode"], ids[nval:])
        valid = good & np.isin(data["episode"], ids[:nval])
        x, y = torch.from_numpy(data["features"]), torch.from_numpy(data["label"]).long()
    model = GraspVerifier()
    model.mean.copy_(x[train].mean(0))
    model.scale.copy_(x[train].std(0).clamp_min(0.025))
    weights = torch.bincount(y[train], minlength=len(STATES)).float().clamp_min(1).rsqrt()
    loss_fn = nn.CrossEntropyLoss(weight=weights / weights.mean())
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best, log = float("inf"), []
    indices = torch.from_numpy(np.flatnonzero(train))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        for batch in indices[torch.randperm(len(indices))].split(256):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]), y[batch])
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            pred = model(x[valid])
            val = float(loss_fn(pred, y[valid]))
            acc = float((pred.argmax(-1) == y[valid]).float().mean())
        log.append({"epoch": epoch + 1, "validation_loss": val, "frame_accuracy": acc})
        if val < best:
            best = val
            torch.save(
                {
                    "model": model.state_dict(),
                    "states": STATES,
                    "feature_dim": FEATURE_DIM,
                    "threshold": 0.85,
                    "epoch": epoch + 1,
                    "seed": args.seed,
                },
                args.output,
            )
        model.train()
    summary = {
        "train_episodes": ids[nval:].tolist(),
        "validation_episodes": ids[:nval].tolist(),
        "train_packets": int(train.sum()),
        "validation_packets": int(valid.sum()),
        "epochs": log,
    }
    args.output.with_suffix(".training.json").write_text(json.dumps(summary, indent=2) + "\n")


def evaluate(args: argparse.Namespace) -> None:
    """Replay ordered camera packets at each decision and compare to measured contact outcomes."""
    monitor = VisualLiftCheck.load(args.checkpoint)
    with np.load(args.data, allow_pickle=False) as source:
        data = dict(source)
    training = json.loads(args.checkpoint.with_suffix(".training.json").read_text())
    known_ids = set(training["train_episodes"] + training["validation_episodes"])
    if known_ids.intersection(data["episode"]):
        raise ValueError("Test episodes overlap training or validation episodes")
    with torch.inference_mode():
        probabilities = monitor.model(torch.from_numpy(data["features"])).softmax(-1).numpy()
    summary, records = {}, []
    for profile in PROFILES:
        counts = Counter()
        gates: dict[str, VisualRetryGate] = {}
        seen = np.flatnonzero((data["profile"] == profile) & np.isin(data["kind"], ["lift_check", "recovery_check"]))
        windows: dict[tuple, list[int]] = {}
        for i in seen:
            key = data["episode"][i], int(data["attempt"][i]), data["kind"][i]
            windows.setdefault(key, []).append(i)
        for (episode, attempt, kind), indices in windows.items():
            check = VisualLiftCheck(monitor.model, threshold=monitor.threshold)
            for i in indices:
                decision = check.decision(
                    probabilities[i],
                    bool(data["usable"][i]),
                    data["time"][i],
                    kind,
                    data["jaw"][i],
                    data["jaw_speed"][i],
                )
            i = indices[-1]
            physical = bool(data["outcome"][i])
            expected = (
                ("grasp_confirmed" if physical else "failed_grasp")
                if kind == "lift_check"
                else (
                    "retry_available"
                    if all(data["label"][indices] == 0) and data["jaw"][i] >= 0.45
                    else "observe_again"
                )
            )
            counts[f"{kind}_windows"] += 1
            counts[f"{expected}_targets"] += 1
            counts[f"{expected}__{decision}"] += 1
            counts["false_grasp_confirmed"] += kind == "lift_check" and not physical and decision == "grasp_confirmed"
            counts["false_retry_available"] += decision == "retry_available" and expected != decision
            gate = gates.setdefault(episode, VisualRetryGate())
            # Later attempts in the recorded rollout require the camera-driven
            # gate to have actually authorized that attempt during replay.
            authorized = None
            if gate.attempt == attempt + 1:
                gate.observe(kind, decision)
                if kind == "recovery_check":
                    command = {
                        "command": "retry_grasp",
                        "attempt_id": gate.attempt,
                        "request_id": f"{episode}-{attempt}",
                    }
                    authorized = gate.request_retry(command)["accepted"]
                    counts["explicit_retries_authorized"] += authorized
                    counts["unsafe_retry_authorizations"] += authorized and (physical or expected != "retry_available")
            records.append({
                "episode": episode,
                "start": data["orientation"][i],
                "attempt": attempt,
                "phase": kind,
                "profile": profile,
                "physical_target": expected,
                "camera_decision": decision,
                "vla_retry_authorized": authorized,
            })
        summary[profile] = dict(counts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scores": summary, "windows": records}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--scene", type=Path, required=True)
    c.add_argument("--rollouts", type=Path, required=True)
    c.add_argument("--test", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("--epochs", type=int, default=36)
    f.add_argument("--seed", type=int, default=937)
    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", type=Path, required=True)
    for p in (f, e):
        p.add_argument("--data", type=Path, required=True)
    for p in (c, f, e):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"collect": collect, "fit": fit, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
