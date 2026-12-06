# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Replay the unchanged nominal command bank on fresh six-body CPU MuJoCo layouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from plate_audit import MeasuredContacts
from plate_scene import sample_layout, set_appearance


def initialize(scene, references):
    global MODEL, CONTROLS, STATES, VELOCITIES, LENGTHS, TIPS, MONITOR
    MODEL = mujoco.MjModel.from_xml_path(str(scene))
    with np.load(references, allow_pickle=False) as bank:
        ix = np.flatnonzero(bank["split"] == "eval")
        CONTROLS, STATES, VELOCITIES = bank["controls"][ix], bank["qpos"][ix, 0], bank["qvel"][ix, 0]
        LENGTHS = bank["lengths"][ix]
    TIPS = np.array([MODEL.geom(name).id for name in ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")])
    MONITOR = MeasuredContacts(MODEL)


def solve_hover(data, offset):
    mujoco.mj_forward(MODEL, data)
    initial = data.geom_xpos[TIPS].mean(0)
    goal = initial + offset
    for _ in range(4):
        jac = np.empty((2, 3, MODEL.nv))
        for i, tip in enumerate(TIPS):
            mujoco.mj_jacGeom(MODEL, data, jac[i], None, tip)
        j = jac[:, :, :4].mean(0)
        error = goal - data.geom_xpos[TIPS].mean(0)
        change = j.T @ np.linalg.solve(j @ j.T + 5e-6 * np.eye(3), error)
        data.qpos[:4] = np.clip(data.qpos[:4] + change, *MODEL.jnt_range[:4].T)
        mujoco.mj_forward(MODEL, data)
    return data.geom_xpos[TIPS].mean(0) - initial


def simulate(job):
    case, seed = job
    clip = case % len(STATES)
    rng = np.random.default_rng(np.random.SeedSequence([seed, case]))
    center = STATES[clip, 6:].copy()
    center[:2] += rng.uniform([-0.002, -0.004], [0.002, 0.004])
    layout_seed = int(rng.integers(0, 2**31))
    layout = sample_layout(center, layout_seed, target_slot=case % 6)
    set_appearance(MODEL, layout.colors)
    data = mujoco.MjData(MODEL)
    data.qpos[:6] = STATES[clip, :6]
    data.qpos[6:] = layout.poses.ravel()
    data.qvel[:12] = VELOCITIES[clip]
    offset = solve_hover(data, rng.uniform([-0.003, -0.003, -0.012], [0.003, 0.003, 0.012]))
    data.ctrl[:] = data.qpos[:6]
    q, v, contacts, controls, times = [], [], [], [], []

    def record():
        q.append(data.qpos.copy())
        v.append(data.qvel.copy())
        contacts.append(MONITOR.read(MODEL, data)[0][0])
        times.append(data.time)
        controls.append(data.ctrl.copy())

    record()
    program = CONTROLS[clip, : int(LENGTHS[clip]) - 1].reshape(-1, 6)
    for start in range(0, len(program), 16):
        for command in program[start : start + 16]:
            data.ctrl[:] = command
            mujoco.mj_step(MODEL, data)
        mujoco.mj_forward(MODEL, data)
        record()
    return dict(
        qpos=q,
        qvel=v,
        contacts=contacts,
        ctrl=controls,
        time_s=times,
        colors=layout.colors,
        layout_seed=layout_seed,
        start_dz_m=offset[2],
    )


def run(args):
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.scene, args.references)) as pool:
        rows = list(pool.map(simulate, [(i, args.seed) for i in range(args.cases)]))
    length = max(len(r["time_s"]) for r in rows)
    data = {}
    for key in ("time_s", "qpos", "qvel", "contacts", "ctrl"):
        values = [np.asarray(r[key]) for r in rows]
        padded = np.zeros((len(rows), length, *values[0].shape[1:]), dtype=values[0].dtype)
        for i, value in enumerate(values):
            padded[i, : len(value)] = value
        data[key] = padded
    for key in ("layout_seed", "colors", "start_dz_m"):
        data[key] = np.asarray([r[key] for r in rows])
    data["valid_state"] = np.arange(length) < np.array([len(r["time_s"]) for r in rows])[:, None]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    print(f"Recorded {len(rows)} native control-only episodes in {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=36)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=418139)
    run(parser.parse_args())
