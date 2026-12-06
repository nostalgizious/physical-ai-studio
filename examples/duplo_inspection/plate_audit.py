# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Independently score six-brick rollouts without an inspection program or policy inputs."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from multiview_data import certify, contiguous
from plate_scene import BODY_NAMES, PLATE_CENTER, PLATE_RADIUS, footprint, set_appearance
from plate_wandb import track


class MeasuredContacts:
    """Force-bearing jaw and support contacts for every independently moving part."""

    def __init__(self, model):
        bodies = [model.body(name).id for name in BODY_NAMES]
        self.slots = np.full(model.ngeom, -1)
        for slot, body in enumerate(bodies):
            self.slots[model.geom_bodyid == body] = slot
        self.jaw = np.full(model.ngeom, -1)
        self.support = np.zeros(model.ngeom, dtype=bool)
        self.arm = (model.geom_bodyid != 0) & (self.slots < 0)
        moving = model.body("moving_jaw_so101_v1").id
        for i in range(model.ngeom):
            name = model.geom(i).name or ""
            if name.startswith("fixed_jaw_"):
                self.jaw[i] = 0
            elif model.geom_bodyid[i] == moving:
                self.jaw[i] = 1
            self.support[i] = name in {"table", "plate_floor"} or name.startswith("plate_lip_")
        self.wrench = np.empty(6)

    def read(self, model, data):
        contacts = np.zeros((6, 3), bool)
        arm_touch = np.zeros(6, bool)
        geoms = data.contact.geom
        for k in np.flatnonzero((data.contact.dist <= 0) & ((self.slots[geoms] >= 0).any(axis=1))):
            a, b = geoms[k]
            for part, other in ((a, b), (b, a)):
                slot = self.slots[part]
                if slot < 0:
                    continue
                if self.support[other]:
                    contacts[slot, 2] = True
                elif self.arm[other]:
                    mujoco.mj_contactForce(model, data, k, self.wrench)
                    if self.wrench[0] > 1e-5:
                        arm_touch[slot] = True
                        if self.jaw[other] >= 0:
                            contacts[slot, self.jaw[other]] = True
        return contacts, arm_touch


def jaw_gaps(poses, axis):
    """Gap to the initial grasp corridor, signed in the closing and finger-width directions."""
    perp = np.array([-axis[1], axis[0]])
    frame = np.column_stack((axis, perp))
    projected = [(footprint(p) - poses[0, :2]) @ frame for p in poses]
    target = projected[0]
    lo = np.array([target[:, 0].min(), -0.010])
    hi = np.array([target[:, 0].max(), 0.010])
    return np.array([np.maximum(v.min(0) - hi, lo - v.max(0)).max() for v in projected[1:]])


def sustained(times, mask, duration=0.24):
    return [g for g in contiguous(mask) if times[g[-1]] - times[g[0]] >= duration - 1e-6]


def audit_row(model, row):
    time, qpos, qvel = row["time_s"], row["qpos"], row["qvel"]
    if qpos.shape != (len(time), 48) or qvel.shape != (len(time), 42) or len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError("Expected increasing timestamps and full six-brick states [T,48] and [T,42]")
    poses = qpos[:, 6:].reshape(-1, 6, 7)
    data = mujoco.MjData(model)
    monitor = MeasuredContacts(model)
    has_recorded_contacts = "contacts" in row
    contacts = row["contacts"].copy() if has_recorded_contacts else np.zeros((len(time), 3), bool)
    observed_all = row.get("all_contacts")
    all_contacts = observed_all.copy() if observed_all is not None else np.zeros((len(time), 6, 3), bool)
    arm_touch = np.zeros((len(time), 6), bool)
    jaw = [model.geom(n).id for n in ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")]
    early_end = len(time)
    if has_recorded_contacts:
        recorded_lifts = sustained(time, contacts[:, :2].all(1) & ~contacts[:, 2] & (poses[:, 0, 2] > 0.055))
        if recorded_lifts:
            early_end = int(recorded_lifts[0][0])
    for k in range(len(time)):
        # Acquisition contacts distinguish a shove from passive settling. Once
        # the target has lifted, inspect every high bystander for a wrong grasp.
        if k > early_end and has_recorded_contacts and (observed_all is not None or poses[k, 1:, 2].max() < 0.05):
            continue
        data.qpos[:], data.qvel[:] = qpos[k], qvel[k]
        data.ctrl[:] = row["ctrl"][k] if "ctrl" in row else qpos[k, :6]
        mujoco.mj_forward(model, data)
        replay_contacts, arm_touch[k] = monitor.read(model, data)
        if observed_all is None:
            all_contacts[k] = replay_contacts
        if not has_recorded_contacts:
            contacts[k] = all_contacts[k, 0]
        if k == 0:
            axis = np.diff(data.geom_xpos[jaw, :2], axis=0)[0]
            axis = axis / max(np.linalg.norm(axis), 1e-8)
    result = certify(model, time, qpos, qvel, None, contacts)
    held = contacts[:, :2].all(1) & ~contacts[:, 2] & (poses[:, 0, 2] > 0.055)
    lifts = sustained(time, held)
    gaps0 = jaw_gaps(poses[0], axis)
    blockers = np.flatnonzero(gaps0 < 0.008)
    end = int(lifts[0][0]) if lifts else len(time)
    cleared = []
    for j in blockers:
        touches = np.flatnonzero(arm_touch[:end, j + 1])
        if not len(touches):
            continue
        for k in range(touches[0], end):
            if (
                poses[k, j + 1, 2] > 0.035
                or np.linalg.norm(poses[k, j + 1, :2] - PLATE_CENTER) > PLATE_RADIUS
                or np.linalg.norm(poses[k, 0, :2] - poses[0, 0, :2]) > 0.008
                or np.linalg.norm(poses[k, j + 1, :2] - poses[0, j + 1, :2]) < 0.004
            ):
                continue
            gap = jaw_gaps(poses[k], axis)[j]
            if gap >= 0.008 and gap - gaps0[j] >= 0.004:
                cleared.append({
                    "slot": int(j + 1),
                    "time_s": float(time[k]),
                    "gain_mm": float(1000 * (gap - gaps0[j])),
                })
                break
    other_held = all_contacts[:, 1:, :2].all(2) & (~all_contacts[:, 1:, 2]) & (poses[:, 1:, 2] > 0.055)
    wrong = [j + 1 for j, h in enumerate(other_held.T) if sustained(time, h, 0.16)]
    off_plate = np.linalg.norm(poses[:, 1:, :2] - PLATE_CENTER, axis=-1) > PLATE_RADIUS
    result.update(
        target_lift=bool(lifts),
        target_max_z_m=float(poses[:, 0, 2].max()),
        geometrically_visible_faces=len(result["shots"]),
        target_slot_color=str(row["colors"][0]),
        layout_seed=int(row["layout_seed"]),
        start_dz_mm=float(row["start_dz_m"]) * 1000 if "start_dz_m" in row else None,
        approach_blockers=len(blockers),
        contacted_blockers=int(sum(arm_touch[:end, j + 1].any() for j in blockers)),
        measured_clearances=cleared,
        clearance_then_pick=bool(cleared and lifts),
        wrong_grasp_slots=wrong,
        distractor_centers_outside_rim=int(np.count_nonzero(off_plate.any(0))),
        physical_inspection=bool(result["ready_for_vla"] and not wrong),
    )
    # Geometry only certifies where a camera could see a face. A deployment
    # handoff also requires accepted live frames and the student's own stop.
    result.pop("ready_for_vla")
    return result


def metrics(rows):
    return {
        "cases": len(rows),
        "target_lifts": sum(r["target_lift"] for r in rows),
        "wrong_brick_lifts": sum(bool(r["wrong_grasp_slots"]) for r in rows),
        "six_faces_visible": sum(r["geometrically_visible_faces"] == 6 for r in rows),
        "two_supported_regrasps": sum(len(r["supported_regrasps"]) >= 2 for r in rows),
        "stable_final_hover": sum(r["stable_oriented_hover"] for r in rows),
        "physical_inspections": sum(r["physical_inspection"] for r in rows),
        "inspections_all_distractors_inside": sum(
            r["physical_inspection"] and not r["distractor_centers_outside_rim"] for r in rows
        ),
        "cleared_and_inspected": sum(r["physical_inspection"] and r["clearance_then_pick"] for r in rows),
        "initially_blocked": sum(bool(r["approach_blockers"]) for r in rows),
        "cleared_after_contact": sum(bool(r["measured_clearances"]) for r in rows),
        "cleared_then_lifted": sum(r["clearance_then_pick"] for r in rows),
        "bystander_outside_rim": sum(bool(r["distractor_centers_outside_rim"]) for r in rows),
    }


def _init(scene):
    global MODEL
    MODEL = mujoco.MjModel.from_xml_path(str(scene))


def _score(row):
    set_appearance(MODEL, row["colors"])
    return audit_row(MODEL, row)


def read_rows(path):
    with np.load(path, allow_pickle=False) as a:
        data = {
            k: a[k]
            for k in (
                "qpos",
                "qvel",
                "contacts",
                "all_contacts",
                "ctrl",
                "time_s",
                "colors",
                "layout_seed",
                "start_dz_m",
                "valid_state",
            )
            if k in a
        }
        command_key = next((key for key in ("applied_controls", "actuator_targets", "controls") if key in a), None)
        if "ctrl" not in data and command_key is not None:
            commands = a[command_key]
            first = a["initial_ctrl"][:, None] if "initial_ctrl" in a else data["qpos"][:, :1, :6]
            data["ctrl"] = np.concatenate((first, commands[:, :, -1]), axis=1)
    for i, valid in enumerate(data["valid_state"]):
        mask = valid.astype(bool)
        row = {k: data[k][i][mask] for k in ("qpos", "qvel", "contacts", "all_contacts", "ctrl") if k in data}
        times = data["time_s"]
        row["time_s"] = (times[i] if times.ndim == 2 else times)[mask]
        row.update({k: data[k][i] for k in ("colors", "layout_seed", "start_dz_m") if k in data})
        yield row


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    modes = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.scene,)) as pool:
        for path in args.rollouts:
            rows = list(pool.map(_score, read_rows(path)))
            by_color = {
                k: metrics([r for r in rows if r["target_slot_color"] == k])
                for k in sorted({r["target_slot_color"] for r in rows})
            }
            by_height = {}
            for name, low, high in [("low", -np.inf, -4.0), ("middle", -4.0, 4.0), ("high", 4.0, np.inf)]:
                subset = [r for r in rows if r["start_dz_mm"] is not None and low <= r["start_dz_mm"] < high]
                if subset:
                    by_height[name] = metrics(subset)
            modes[path.stem] = {
                "summary": metrics(rows),
                "by_target_color": by_color,
                "by_start_height": by_height,
                "trials": rows,
            }
            print(path.stem, metrics(rows), flush=True)
    (args.output / "plate_audit.json").write_text(json.dumps(modes, indent=2, allow_nan=False) + "\n")
    with track(
        args.output, args.name, {"rollouts": [p.name for p in args.rollouts]}, stage="audit", mode=args.wandb
    ) as log:
        log.log(
            {f"{k}/{metric}": value for k, report in modes.items() for metric, value in report["summary"].items()},
            step=0,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wandb", choices=("auto", "online", "offline", "disabled"), default="auto")
    parser.add_argument("--name", default="phase-free six-brick audit")
    run(parser.parse_args())
