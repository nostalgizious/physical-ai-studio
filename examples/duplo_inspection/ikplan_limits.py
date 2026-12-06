# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The physical rig's joint range and speed constraints, for planning and for simulation.

The simulator moves the arm inside the MuJoCo model's ranges with no speed cap.
The real follower enforces the operator's measured ``safe_rad`` interval and
``max_velocity_rad_s`` per joint (``twocam_hardware.JointCalibration``): a target
outside them is clipped and a faster move is slowed at every servo tick. A policy
or plan that was only ever run in the unconstrained simulator therefore behaves
differently on the arm. ``JointLimits`` carries the rig's constraints to

* the IK planner: the imagined model's joint ranges are narrowed, so every IK
  solution and view pose lies inside them or the plan fails visibly
* plan playback: ``retime`` slows a planned target sequence where it exceeds the
  speed limits and keeps its path and its holds
* the simulator: ``servo`` applies the follower's clip and per-decision speed bound
  to any commanded target, so a tracker is scored under the rig's constraints
* audits: ``violations`` reports where a target sequence leaves them

    python ikplan_limits.py --rig RIG.json --references BANK.npz   # audit a reference bank
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from twocam_deploy_contract import CTRL_HIGH, CTRL_LOW, JOINT_NAMES

DECISION_S = 0.080


@dataclass(frozen=True)
class JointLimits:
    lower: np.ndarray  # rad, six joints in JOINT_NAMES order
    upper: np.ndarray
    max_velocity: np.ndarray  # rad/s

    @classmethod
    def from_rig(cls, path: Path) -> JointLimits:
        """The usable interval of a rig config: safe, model and calibrated ranges intersected."""
        from twocam_hardware import JointCalibration

        calibration = JointCalibration.from_path(path)
        return cls(calibration.lower_rad.copy(), calibration.upper_rad.copy(), calibration.max_velocity_rad_s.copy())

    @classmethod
    def from_degrees(cls, lower, upper, max_velocity) -> JointLimits:
        lower, upper = np.radians(np.asarray(lower, dtype=float)), np.radians(np.asarray(upper, dtype=float))
        velocity = np.radians(np.broadcast_to(np.asarray(max_velocity, dtype=float), (6,))).copy()
        if lower.shape != (6,) or upper.shape != (6,) or np.any(lower >= upper) or np.any(velocity <= 0):
            raise ValueError("Limits need six increasing joint intervals and positive speeds")
        return cls(np.maximum(lower, CTRL_LOW), np.minimum(upper, CTRL_HIGH), velocity)

    def to_payload(self) -> dict:
        """Plain lists, for worker processes and reports."""
        return {"lower": self.lower.tolist(), "upper": self.upper.tolist(), "max_velocity": self.max_velocity.tolist()}

    @classmethod
    def from_payload(cls, payload: dict | None) -> JointLimits | None:
        if payload is None:
            return None
        return cls(*(np.asarray(payload[key], dtype=float) for key in ("lower", "upper", "max_velocity")))

    def describe(self) -> dict:
        return {name: {"range_deg": [round(float(np.degrees(lo)), 1), round(float(np.degrees(hi)), 1)],
                       "max_deg_s": round(float(np.degrees(v)), 1)}
                for name, lo, hi, v in zip(JOINT_NAMES, self.lower, self.upper, self.max_velocity, strict=True)}

    # ------------------------------------------------------------------------------ planning
    def narrow(self, model) -> None:
        """Restrict a MuJoCo model's six arm joints and their position servos to these ranges."""
        for i, name in enumerate(JOINT_NAMES):
            joint, actuator = model.joint(name).id, model.actuator(name).id
            model.jnt_range[joint] = [max(model.jnt_range[joint, 0], self.lower[i]),
                                      min(model.jnt_range[joint, 1], self.upper[i])]
            model.actuator_ctrlrange[actuator] = [max(model.actuator_ctrlrange[actuator, 0], self.lower[i]),
                                                  min(model.actuator_ctrlrange[actuator, 1], self.upper[i])]

    # ------------------------------------------------------------------------------ playback
    def inside(self, targets: np.ndarray, tolerance: float = 1e-3) -> bool:
        targets = np.asarray(targets)
        return bool(np.all(targets >= self.lower - tolerance) and np.all(targets <= self.upper + tolerance))

    def retime(self, targets: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
        """Slow a per-decision target sequence where it exceeds the speed limits.

        The joint-space path and every hold are kept; only the time spent on fast
        segments grows. ``start`` is the command the first target follows.
        """
        targets = np.asarray(targets, dtype=float)
        step = self.max_velocity * DECISION_S
        current = targets[0].copy() if start is None else np.asarray(start, dtype=float).copy()
        out = []
        for target in targets:
            delta = target - current
            pieces = max(1, int(np.ceil(np.max(np.abs(delta) / step) - 1e-9)))
            for k in range(1, pieces + 1):
                out.append(current + delta * k / pieces)
            current = target
        return np.asarray(out)

    # ----------------------------------------------------------------------------- simulation
    def servo(self, target, last):
        """The follower's bound on one 80 ms command: clip to the range, then to the speed.

        Works on numpy arrays or torch tensors of shape [..., 6].
        """
        if isinstance(target, np.ndarray):
            step = self.max_velocity * DECISION_S
            return last + np.clip(np.clip(target, self.lower, self.upper) - last, -step, step)
        import torch

        lower, upper, velocity = (torch.as_tensor(v, device=target.device, dtype=target.dtype)
                                  for v in (self.lower, self.upper, self.max_velocity))
        step = velocity * DECISION_S
        clipped = torch.maximum(torch.minimum(target, upper), lower)
        return last + torch.maximum(torch.minimum(clipped - last, step), -step)

    # ---------------------------------------------------------------------------------- audit
    def violations(self, targets: np.ndarray, period_s: float = DECISION_S) -> dict:
        """Where a joint trajectory ``[T,6]`` leaves the range and speed constraints."""
        targets = np.asarray(targets, dtype=float)
        speed = np.abs(np.diff(targets, axis=0)) / period_s if len(targets) > 1 else np.zeros((1, 6))
        report = {}
        for i, name in enumerate(JOINT_NAMES):
            below, above = targets[:, i] < self.lower[i] - 1e-3, targets[:, i] > self.upper[i] + 1e-3
            fast = speed[:, i] > self.max_velocity[i] * 1.001
            report[name] = {
                "samples_outside_range": round(float((below | above).mean()), 4),
                "max_excess_deg": round(float(np.degrees(max(0.0, (self.lower[i] - targets[:, i]).max(),
                                                               (targets[:, i] - self.upper[i]).max()))), 1),
                "samples_too_fast": round(float(fast.mean()), 4),
                "peak_speed_deg_s": round(float(np.degrees(speed[:, i].max())), 1),
            }
        return report


def audit_bank(limits: JointLimits, references: Path) -> dict:
    """Range and speed violations of every reference clip a tracker is trained to follow."""
    with np.load(references, allow_pickle=False) as bank:
        qpos, lengths = bank["qpos"][:, :, :6], bank["lengths"]
    valid = np.arange(qpos.shape[1])[None] < lengths[:, None]
    outside = ((qpos < limits.lower - 1e-3) | (qpos > limits.upper + 1e-3)) & valid[..., None]
    speed = np.abs(np.diff(qpos, axis=1)) / 0.02
    fast = (speed > limits.max_velocity * 1.001) & valid[:, 1:, None]
    report = {"clips": len(lengths), "limits": limits.describe(), "joints": {}}
    for i, name in enumerate(JOINT_NAMES):
        values = qpos[..., i][valid]
        report["joints"][name] = {
            "reference_range_deg": [round(float(np.degrees(values.min())), 1), round(float(np.degrees(values.max())), 1)],
            "clips_leaving_range": int(outside[..., i].any(1).sum()),
            "samples_outside_range": round(float(outside[..., i].sum() / valid.sum()), 4),
            "clips_exceeding_speed": int(fast[..., i].any(1).sum()),
            "peak_speed_deg_s": round(float(np.degrees(speed[..., i][valid[:, 1:]].max())), 1),
            "p99_speed_deg_s": round(float(np.degrees(np.percentile(speed[..., i][valid[:, 1:]], 99))), 1),
        }
    report["clips_inside_all_ranges"] = int((~outside.any((1, 2))).sum())
    report["clips_inside_ranges_and_speeds"] = int((~outside.any((1, 2)) & ~fast.any((1, 2))).sum())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rig", type=Path, required=True, help="Hardware config with joint_calibration")
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_bank(JointLimits.from_rig(args.rig), args.references)
    text = json.dumps(report, indent=1)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
