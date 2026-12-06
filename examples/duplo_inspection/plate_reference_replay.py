# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: file-ignore[implicit-namespace-package]
"""Replay the native six-brick reference servo commands in the mjlab PPO physics backend."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from mjlab.tasks.duplo_grasp.plate_physics import PlatePhysics

SERVO_TICKS = 4


@torch.inference_mode()
def replay(scene: Path, source: Path, destination: Path, device: str) -> None:  # ruff: ignore[too-many-locals]
    """Step all six free bodies from the recorded initial state and save auditable contacts.

    Raises:
        ValueError: The recorded command cadence differs from the plate task.
    """
    with np.load(source, allow_pickle=False) as bank:
        meta = {key: bank[key] for key in ("colors", "layout_seed", "lengths", "clip_ids", "split", "start_family")}
        dt = float(bank["physics_timestep_s"])
        substeps = int(bank["substeps"])
        if not np.isclose(dt, 0.005) or substeps != SERVO_TICKS:
            msg = "Expected measured 20 ms states with four 5 ms servo commands per interval"
            raise ValueError(msg)
        q0, v0, u0 = [
            torch.tensor(bank[k], device=device, dtype=torch.float32)
            for k in ("initial_qpos", "initial_qvel", "initial_ctrl")
        ]
        controls = torch.tensor(bank["controls"], device=device, dtype=torch.float32)
    count = len(meta["lengths"])
    length = int(meta["lengths"].max())
    sim = PlatePhysics(scene, count, device)
    sim.reset(torch.arange(count, device=device), q0, v0, torch.ones(count, device=device))
    sim.sim.data.ctrl[:] = u0
    qpos = np.empty((count, length, 48), np.float32)
    qvel = np.empty((count, length, 42), np.float32)
    contacts = np.empty((count, length, 6, 3), bool)
    started = time.monotonic()
    for frame in range(length):
        if frame:
            for tick in range(substeps):
                sim.step(controls[:, frame - 1, tick])
        sim.forward()
        qpos[:, frame] = sim.qpos.cpu().numpy()
        qvel[:, frame] = sim.qvel.cpu().numpy()
        contacts[:, frame] = sim.all_brick_contacts().cpu().numpy()
    times = np.arange(length) * (dt * substeps)
    valid = np.arange(length)[None] < meta["lengths"][:, None]
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        **meta,
        qpos=qpos,
        qvel=qvel,
        contacts=contacts[:, :, 0],
        all_contacts=contacts,
        time_s=np.broadcast_to(times, valid.shape),
        valid_state=valid,
        ctrl=torch.cat((u0[:, None], controls[:, : length - 1, -1]), dim=1).cpu().numpy(),
        case_ids=meta["clip_ids"],
    )
    record = {
        "backend": "mjlab PlatePhysics / MuJoCo Warp",
        "controls_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "cases": count,
        "states": int(valid.sum()),
        "physics_dt_s": dt,
        "state_dt_s": dt * substeps,
        "contact_capacity_fraction": sim.contact_capacity_fraction,
        "seconds": round(time.monotonic() - started, 3),
    }
    destination.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)  # ruff: ignore[print] -- CLI result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    replay(args.scene, args.source, args.output, args.device)
