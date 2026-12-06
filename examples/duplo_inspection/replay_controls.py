# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Replay saved commands in fresh physics, with optional errors in the starting brick position."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def replay_at_station(model: mujoco.MjModel, commands: np.ndarray, offset_y: float, station: np.ndarray) -> dict:
    """Measure object position during the final half second of a fresh controls-only rollout."""
    data = mujoco.MjData(model)
    brick = model.joint("brick_free")
    adr = int(brick.qposadr[0])
    data.qpos[adr + 1] += offset_y
    hold_steps = round(0.5 / model.opt.timestep)
    hold_xyz = []
    for i, ctrl in enumerate(commands):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)
        if i >= len(commands) - hold_steps:
            hold_xyz.append(data.qpos[adr : adr + 3].copy())
    positions = np.asarray(hold_xyz)
    errors = np.linalg.norm(positions - station, axis=1)
    drift = np.linalg.norm(positions - positions[0], axis=1)
    return {
        "within_15mm_entire_final_half_second": bool(errors.max() <= 0.015),
        "peak_error_in_hold_mm": float(errors.max() * 1000),
        "peak_drift_in_hold_mm": float(drift.max() * 1000),
        "final_position_m": positions[-1].tolist(),
    }


def main() -> None:
    """Compare each saved trajectory against the same commands with perturbed pickup conditions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = []
    for path in sorted(args.trials.glob("trial_*.json")):
        trial = json.loads(path.read_text(encoding="utf-8"))
        spec = mujoco.MjSpec.from_file(str(path.parent / trial["scene"]))
        model = spec.compile()
        for geom in spec.body("duplo_brick").geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                geom.contype = 1
                geom.conaffinity = 1
        stud_model = spec.compile()
        commands = np.asarray(trial["controls_rad"])
        station = np.asarray(trial["station_xyz_m"])
        open_jaw = commands.copy()
        open_jaw[:, model.actuator("gripper").id] = model.actuator("gripper").ctrlrange[1]
        results.append({
            "trial": path.stem,
            "nominal": replay_at_station(model, commands, 0.0, station),
            "positive_y_5mm": replay_at_station(model, commands, 0.005, station),
            "negative_y_5mm": replay_at_station(model, commands, -0.005, station),
            "open_jaw": replay_at_station(model, open_jaw, 0.0, station),
            "solid_stud_contacts": replay_at_station(stud_model, commands, 0.0, station),
        })
    if not results:
        parser.error(f"No trial files in {args.trials}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
