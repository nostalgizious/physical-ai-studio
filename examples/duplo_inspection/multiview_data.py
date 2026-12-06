# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Generate and independently certify full SO-101 inspection trajectories."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from face_visibility import FACE_NAMES, FaceVisibility
from regrasp_planner import MultiViewTrial
from trajectory import STATION

TARGET_QUAT = np.array([2**-0.5, 0, 0, -(2**-0.5)])  # wxyz, yaw -90 degrees


def rotation_degrees(quats: np.ndarray, target: np.ndarray) -> np.ndarray:
    dot = np.abs(np.asarray(quats) @ target)
    return np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))


def contiguous(mask: np.ndarray):
    indices = np.flatnonzero(mask)
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if len(indices) else []


def measure_hover(
    time: np.ndarray,
    qpos: np.ndarray,
    qvel: np.ndarray,
    phase: np.ndarray | None,
    airborne: np.ndarray,
) -> tuple[dict, bool]:
    """Measure an uninterrupted 0.48 s of final orientation, retention and stillness."""
    window = 0.48
    # Include the sample bracketing the beginning of the dwell at any recorder cadence.
    first = max(0, int(np.searchsorted(time, time[-1] - window + 1e-5, side="right")) - 1)
    tail = slice(first, None)
    position_error = np.linalg.norm(qpos[tail, 6:9] - STATION, axis=1)
    angle_error = rotation_degrees(qpos[tail, 9:13], TARGET_QUAT)
    positions = qpos[tail, 6:9]
    drift = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    handoff = {
        "measured_dwell_s": float(time[-1] - time[first]),
        "final_phase_ok": bool((phase is None or np.all(phase[tail] == "handoff")) and time[-1] - time[first] >= window - 1e-5),
        "continuous_airborne_pinch": bool(np.all(airborne[tail])),
        "max_position_error_m": float(position_error.max()),
        "max_rotation_error_deg": float(angle_error.max()),
        "max_drift_m": float(drift.max()),
        "max_linear_speed_m_s": float(np.linalg.norm(qvel[tail, 6:9], axis=-1).max()),
        "max_angular_speed_rad_s": float(np.linalg.norm(qvel[tail, 9:12], axis=-1).max()),
        "max_arm_speed_rad_s": float(np.abs(qvel[tail, :6]).max()),
    }
    stable = bool(
        handoff["final_phase_ok"]
        and handoff["continuous_airborne_pinch"]
        and handoff["max_position_error_m"] <= 0.025
        and handoff["max_rotation_error_deg"] <= 20
        and handoff["max_drift_m"] <= 0.003
        and handoff["max_linear_speed_m_s"] <= 0.02
        and handoff["max_angular_speed_rad_s"] <= 0.30
        and handoff["max_arm_speed_rad_s"] <= 0.20
    )
    return handoff, stable


def regrasp_windows(time, contacts, airborne):
    """Pair supported releases with distinct subsequent sustained lifts."""
    table_free = contacts[:, 2] & ~contacts[:, 0] & ~contacts[:, 1]
    # A lift, contact with the support while a jaw is still touching, complete
    # release, and a second lift must occur in order in one continuous episode.
    lifts = [
        (float(time[g[0]]), float(time[g[-1]])) for g in contiguous(airborne) if time[g[-1]] - time[g[0]] >= 0.24 - 1e-7
    ]
    releases, reacquired = [], []
    for g in contiguous(table_free):
        start, end = time[g[0]], time[g[-1]]
        if end - start < 0.24 - 1e-7 or not any(b < start for _, b in lifts):
            continue
        recent_support = (time < start) & (time >= start - 1.25) & contacts[:, 2] & contacts[:, :2].any(1)
        next_lift = next((a for a, _ in lifts if a > end), None)
        # A jaw can tap the supported brick several times before its next
        # sustained lift. Those free intervals belong to the same regrasp.
        if recent_support.any() and next_lift is not None and (not reacquired or next_lift != reacquired[-1]):
            releases.append([float(start), float(end)])
            reacquired.append(next_lift)
    return releases, reacquired


def certify(model, time, qpos, qvel, phase, contacts, stride=1, *, camera="inspection"):
    """Certify measured motion, windowed camera exposures, and a stopped handoff."""
    vision = FaceVisibility(model, camera)
    data = mujoco.MjData(model)
    airborne = contacts[:, 0] & contacts[:, 1] & ~contacts[:, 2] & (qpos[:, 8] > 0.055)
    releases, reacquired = regrasp_windows(time, contacts, airborne)
    shots, first_grip, first_seen = {}, {}, {}
    visible_union = {face: 0 for face in FACE_NAMES}
    # Direct-control students do not receive a program. Audit any stationary,
    # airborne capture from their measured poses without assigning a phase.
    at_view = np.abs(qvel[:, :6]).max(axis=1) <= 0.20 if phase is None else np.char.startswith(phase, "view_")
    for group in contiguous(at_view & airborne):
        vision.reset()
        for i in group[::stride]:
            data.qpos[:] = qpos[i]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_camlight(model, data)
            metrics = vision.update(data, time=float(time[i]))
            for face, obs in metrics.items():
                if vision.dwell[face] + 1e-8 < vision.min_dwell or not obs.passed:
                    continue
                grip = 1 + sum(acquired <= float(time[i]) for acquired in reacquired)
                first_grip.setdefault(face, grip)
                first_seen.setdefault(face, float(time[i]))
                visible_union[face] |= obs.visible_mask
                if face not in shots or obs.visible_pixels > shots[face]["visible_pixels"]:
                    shots[face] = {
                        "time_s": float(time[i]),
                        "state_index": int(i),
                        "phase": None if phase is None else str(phase[i]),
                        "grasp": grip,
                        "dwell_s": round(float(vision.dwell[face]), 4),
                        "visible_fraction": round(obs.visible_fraction, 4),
                        "normal_dot": round(obs.normal_dot, 4),
                        "visible_pixels": round(obs.visible_pixels, 1),
                    }
    handoff, stable = measure_hover(time, qpos, qvel, phase, airborne)
    missing = [face for face in FACE_NAMES if face not in shots]
    multigrasp = len(set(first_grip.values())) >= 2
    return {
        "duration_s": float(time[-1]),
        "shots": shots,
        "missing_faces": missing,
        "first_seen_on_grasp": first_grip,
        "first_seen_time_s": first_seen,
        "views_across_grasps": multigrasp,
        "surface_sample_coverage": {
            face: round(bits.bit_count() / vision.samples**2, 4) for face, bits in visible_union.items()
        },
        "supported_regrasps": releases,
        "reacquired_at_s": reacquired,
        "handoff": handoff,
        "stable_oriented_hover": stable,
        "ready_for_vla": bool(not missing and len(releases) >= 2 and multigrasp and stable),
    }


class ContactGroups:
    def __init__(self, model):
        self.brick = set(
            np.where(
                (model.geom_bodyid == model.body("duplo_brick").id)
                & ((model.geom_contype | model.geom_conaffinity) != 0)
            )[0]
        )
        self.fixed = {i for i in range(model.ngeom) if model.geom(i).name.startswith("fixed_jaw_")}
        self.moving = set(np.where(model.geom_bodyid == model.body("moving_jaw_so101_v1").id)[0])
        self.table = model.geom("table").id
        self.support = {self.table} | {
            i for i in range(model.ngeom) if (model.geom(i).name or "") == "plate_floor"
            or (model.geom(i).name or "").startswith("plate_lip_")
        }

    def read(self, model, data):
        result = np.zeros(3, dtype=bool)
        force = np.zeros(6)
        for j, (a, b) in enumerate(data.contact.geom):
            if a not in self.brick and b not in self.brick:
                continue
            other = b if a in self.brick else a
            if data.contact.dist[j] > 0:
                continue
            if other in self.support:
                result[2] = True
            elif other in self.fixed or other in self.moving:
                mujoco.mj_contactForce(model, data, j, force)
                if force[0] > 1e-5:
                    result[int(other in self.moving)] = True
        return result


def generate_one(job):
    scene, tmp, index, xy, yaw, split = job
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.qpos0[6:8] = xy
    model.qpos0[9:13] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    trial = MultiViewTrial(model)
    trial.run()
    frames = trial.frames
    time = np.asarray([0.0] + [f["time"] for f in frames])
    qpos = np.array([trial.initial_qpos] + [f["qpos"] for f in frames])
    qvel = np.array([trial.initial_qvel] + [f["qvel"] for f in frames])
    phase = np.array(["pregrasp"] + [f["phase"] for f in frames])
    controls = np.asarray(trial.controls_rad).reshape(-1, 4, 6)
    if len(controls) + 1 != len(time) or not np.allclose(np.diff(time), 0.02):
        raise ValueError("Reference samples must bracket four 5 ms control steps")
    # Recompute the contacts at the measured state, with the recorded control
    # and velocity. This includes stud/table contacts and separate jaw forces.
    data = mujoco.MjData(model)
    geoms = ContactGroups(model)
    contacts, tips = [], []
    for i in range(len(time)):
        data.qpos[:], data.qvel[:] = qpos[i], qvel[i]
        data.ctrl[:] = controls[max(0, i - 1), -1] if i else qpos[0, :6]
        mujoco.mj_forward(model, data)
        contacts.append(geoms.read(model, data))
        tips.append((data.geom_xpos[trial.fixed_id] + data.geom_xpos[trial.moving_id]) * 0.5)
    contacts = np.array(contacts)
    report = certify(model, time, qpos, qvel, phase, contacts, stride=4)
    report.update(clip_id=index, spawn_xy_m=xy, spawn_yaw_rad=yaw, split=split)
    np.savez_compressed(
        tmp / f"{index:04d}.npz",
        controls=controls.astype("f4"),
        qpos=qpos.astype("f4"),
        qvel=qvel.astype("f4"),
        tip_midpoint=np.asarray(tips, dtype="f4"),
        contacts=contacts,
        phase=phase,
    )
    return report


def generate(args):
    from tempfile import TemporaryDirectory

    rng = np.random.default_rng(args.seed)
    reports = []
    with TemporaryDirectory(prefix="duplo-multiview-") as tmp:
        jobs = [
            (
                args.scene,
                Path(tmp),
                i,
                [float(rng.uniform(0.220, 0.245)), float(rng.uniform(-0.012, 0.020))],
                float(rng.uniform(-0.14, 0.14)),
                "eval" if i % 5 == 0 else "train",
            )
            for i in range(args.trials)
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(generate_one, jobs):
                reports.append(row)
                print(
                    f"Clip {row['clip_id']}: {len(row['shots'])}/6 faces, "
                    f"{len(row['supported_regrasps'])} regrasp(s), hover {row['stable_oriented_hover']}",
                    flush=True,
                )
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "reference_audit.json").write_text(json.dumps(reports, indent=2) + "\n")
        eligible = [r for r in reports if r["ready_for_vla"] or r["split"] == "eval"]
        if not any(r["split"] == "train" for r in eligible):
            raise RuntimeError("No full-goal training references passed. See reference_audit.json")
        arrays = {key: [] for key in ("qpos", "qvel", "contacts", "tip_midpoint", "controls", "phase")}
        for row in eligible:
            with np.load(Path(tmp) / f"{row['clip_id']:04d}.npz", allow_pickle=False) as data:
                for key in arrays:
                    arrays[key].append(data[key])
        lengths = np.array([len(x) for x in arrays["qpos"]])
        for key, clips in arrays.items():
            padded = []
            for item, length in zip(clips, lengths, strict=True):
                padding = [(0, int(lengths.max() - length))] + [(0, 0)] * (item.ndim - 1)
                padded.append(np.pad(item, padding, mode="edge"))
            arrays[key] = np.stack(padded)
        np.savez_compressed(
            args.output / "references.npz",
            **arrays,
            lengths=lengths,
            split=np.array([r["split"] for r in eligible]),
            clip_ids=np.array([r["clip_id"] for r in eligible]),
            certified=np.array([r["ready_for_vla"] for r in eligible]),
            substeps=4,
            physics_timestep_s=0.005,
        )
    print(
        f"Generated {len(reports)} attempts. Certified "
        f"{sum(r['ready_for_vla'] for r in reports)}. Bank splits {dict(Counter(r['split'] for r in eligible))}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=49131)
    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
