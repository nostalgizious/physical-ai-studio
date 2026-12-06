# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Audit contacts, target-only rewards and tracking cutoffs in six-brick plate rollouts.

The optional Warp probe re-executes the motor commands through each documented shove.
Policy audits use the reference frame and physical target pose recorded for each decision.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.tasks.duplo_grasp.plate_object_reward import score_plate_object_transition
from mjlab.tasks.dex_tracking.tolerances import TrackingTolerances
from plate_audit import MeasuredContacts
from plate_contact_limits import (
    BYSTANDER_SUPPORT_LIMIT_M,
    JAW_BRICK_LIMIT_M,
    WORLD_LIMIT_M,
    bank_contact_limits,
    contact_pair_groups,
)
from plate_scene import BODY_NAMES, PLATE_CENTER, PLATE_RADIUS
from plate_wandb import track


ROOT = Path("artifacts/duplo_inspection/plate")
OUT = ROOT / "contact-audit" / "report.json"


def score(observed: np.ndarray, reference: np.ndarray) -> dict[str, np.ndarray]:
    """Score consecutive target poses sampled at the 80 ms PPO decision boundaries."""
    observed_pose = torch.as_tensor(observed)
    reference_pose = torch.as_tensor(reference)
    result = score_plate_object_transition(
        observed_pose[:-1, :3],
        observed_pose[:-1, 3:],
        observed_pose[1:, :3],
        observed_pose[1:, 3:],
        reference_pose[:-1, :3],
        reference_pose[:-1, 3:],
        reference_pose[1:, :3],
        reference_pose[1:, 3:],
        dt=0.08,
    )
    return {k: v.numpy() for k, v in result.items()}


def first_true(a: np.ndarray) -> int | None:
    indices = np.flatnonzero(a)
    return int(indices[0]) if len(indices) else None


def training_contact_report(path: Path) -> dict:
    """Count actual PPO cutoffs conditional on jaw contact across every logged transition."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    total = touched = cutoffs = cutoffs_touching = 0
    for row in rows:
        steps = row["allocation/delivered_transitions"]
        total += steps
        touched += round(steps * row["contact/bystander_jaw_step_fraction"])
        cutoffs_touching += round(steps * row["contact/bystander_jaw_and_target_cutoff_step_fraction"])
        cutoffs += int(row["sampling/failures_at_ends"])
    report = {
        "first_update": rows[0]["iteration"],
        "last_update": rows[-1]["iteration"],
        "transitions": total,
        "with_bystander_jaw_contact": touched,
        "target_cutoffs": cutoffs,
        "cutoffs_with_contact": cutoffs_touching,
        "cutoffs_without_contact": cutoffs - cutoffs_touching,
        "percent_cutoff_given_contact": 100 * cutoffs_touching / touched if touched else None,
        "percent_cutoff_given_no_contact": 100 * (cutoffs - cutoffs_touching) / (total - touched)
        if total > touched
        else None,
    }
    (path.parent / "training_contact_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def bank_contact_report(checkpoint: Path) -> dict:
    """Reconstruct loaded contacts in the compact, confirmed state bank saved by PPO."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    survival = saved["survival"]
    if survival.get("encoding") != "occupied-slots-v1":
        raise ValueError("This audit reads compact occupied-slot plate checkpoints")
    model = mujoco.MjModel.from_xml_path(str(ROOT / "scene.xml"))
    data, monitor = mujoco.MjData(model), MeasuredContacts(model)
    target = model.body(BODY_NAMES[0]).id
    mass, inertia = model.body_mass[target], model.body_inertia[target].copy()
    states = arms = jaws = populated_clips = touching_clips = 0
    for clip in survival["clips"].values():
        bank = clip["bank"]
        count = len(bank["qpos"])
        populated_clips += count > 0
        clip_arm = 0
        for q, v, ctrl, scale in zip(
            bank["qpos"],
            bank["qvel"],
            bank["last_target"],
            bank["mass"],
            strict=True,
        ):
            data.qpos[:], data.qvel[:], data.ctrl[:] = q.numpy(), v.numpy(), ctrl.numpy()
            model.body_mass[target], model.body_inertia[target] = mass * float(scale), inertia * float(scale)
            mujoco.mj_forward(model, data)
            loaded, arm = monitor.read(model, data)
            clip_arm += bool(arm[1:].any())
            jaws += bool(loaded[1:, :2].any())
        states += count
        arms += clip_arm
        touching_clips += clip_arm > 0
    report = {
        "update": saved["iteration"],
        "occupied_states": states,
        "clips_with_states": populated_clips,
        "states_with_arm_bystander_load": arms,
        "states_with_jaw_bystander_load": jaws,
        "clips_with_arm_bystander_load": touching_clips,
        "solver": "MuJoCo forward of saved six-body bank states",
    }
    path = checkpoint.parent / f"bank_contacts_{saved['iteration']:06d}.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def policy_contact_report(rollouts: Path, references: Path) -> dict:
    """Measure bystander contact on actual policy decisions up to the first target cutoff."""
    with np.load(references, allow_pickle=False) as source:
        ids = {int(key): index for index, key in enumerate(source["clip_ids"])}
        refs = source["qpos"]
    with np.load(rollouts, allow_pickle=False) as archive:
        clip, case, q, frame, valid, time, contacts = (
            archive[key]
            for key in ("clip_ids", "case_ids", "qpos", "reference_frame", "valid_state", "time_s", "all_contacts")
        )
        recorded = "object_reward_step" in archive
        if recorded:
            rewards = archive["object_reward_step"]
            failures = archive["object_tracking_cutoff"]
    audit = json.loads((rollouts.parent / "plate_audit.json").read_text())[rollouts.stem]["trials"]
    shoves, touch_rewards = [], []
    cutoffs = touching_at_cutoff = touching_before_cutoff = 0
    max_error = 0.0
    for i, row in enumerate(audit):
        n = int(valid[i].sum())
        ref = refs[ids[int(clip[i])], frame[i, :n], 6:13]
        result = score(q[i, :n, 6:13], ref)
        reward, failure = result["reward_step"], result["object_failure"]
        if recorded:
            max_error = max(max_error, float(np.abs(rewards[i, : n - 1] - reward).max()))
            if not np.array_equal(failures[i, : n - 1], failure):
                raise ValueError(f"Stored simulator cutoff differs in case {case[i]}")
            reward, failure = rewards[i, : n - 1], failures[i, : n - 1]
        touch = contacts[i, 1:n, 1:, :2].any(axis=(1, 2))
        cutoff = first_true(failure)
        if cutoff is not None:
            cutoffs += 1
            touching_at_cutoff += bool(touch[cutoff])
        touching_before_cutoff += bool(touch[:cutoff].any())
        touch_rewards.extend(reward[:cutoff][touch[:cutoff]].tolist())
        # Match the measured timestamp to the first decision ending at that observation.
        for shove in row["measured_clearances"]:
            k = int(np.argmin(np.abs(time[i, 1:n] - shove["time_s"])))
            shoves.append(
                dict(
                    case=int(case[i]),
                    clip=int(clip[i]),
                    time_s=round(float(time[i, k + 1]), 2),
                    clearance_gain_mm=shove["gain_mm"],
                    decision_reward=float(reward[k]),
                    before_first_target_cutoff=cutoff is None or k < cutoff,
                    later_lift=row["clearance_then_pick"],
                    inspection=row["physical_inspection"],
                )
            )
    report = dict(
        cases=len(case),
        touch_sample_interval_s=0.08,
        decisions_with_touch_before_cutoff=len(touch_rewards),
        positive_touch_rewards_before_cutoff=sum(x > 0 for x in touch_rewards),
        cases_with_touch_before_cutoff=touching_before_cutoff,
        cases_with_cutoff=cutoffs,
        first_cutoffs_with_jaw_bystander_touch=touching_at_cutoff,
        minimum_touch_reward_before_cutoff=min(touch_rewards, default=None),
        mean_touch_reward_before_cutoff=float(np.mean(touch_rewards)) if touch_rewards else None,
        reward_source="simulator" if recorded else "recomputed from synchronized poses",
        max_abs_reward_vs_recomputed=max_error if recorded else None,
        clearances=shoves,
    )
    (rollouts.parent / f"{rollouts.stem}_contact_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def contact_window(model, traj, row: int, end_s: float) -> dict:
    """Forward recorded MJWarp states; contact exists only at sampled states."""
    data, monitor = mujoco.MjData(model), MeasuredContacts(model)
    n = min(int(end_s / 0.02) + 2, int(traj["lengths"][row]))
    arm = np.zeros((n, 6), bool)
    jaw = np.zeros((n, 6, 3), bool)
    penetration = np.zeros(n)
    within_limits = np.ones(n, bool)
    limits = bank_contact_limits(model)
    for j in range(n):
        data.qpos[:] = traj["qpos"][row, j]
        data.qvel[:] = traj["qvel"][row, j]
        data.ctrl[:] = traj["ctrl"][row, j]
        mujoco.mj_forward(model, data)
        jaw[j], arm[j] = monitor.read(model, data)
        if data.ncon:
            penetration[j] = max(0.0, -float(np.min(data.contact.dist)))
            a, b = data.contact.geom.T
            within_limits[j] = np.all(-data.contact.dist <= limits[a, b])
    return {"arm": arm, "jaw": jaw, "penetration": penetration, "within_limits": within_limits}


def calibrate(model, source):
    """Measure contact overlap in the certified training demonstrations at policy decisions."""
    state = mujoco.MjData(model)
    jaw, support = contact_pair_groups(model)
    inspected = []
    with np.load(source, allow_pickle=False) as bank:
        q, v, u, u0 = [bank[k] for k in ("qpos", "qvel", "controls", "initial_ctrl")]
        train = np.flatnonzero(bank["split"] == "train")
        lengths = bank["lengths"]
        for i in train:
            for k in range(0, int(lengths[i]), 4):
                state.qpos[:], state.qvel[:], state.ctrl[:] = q[i, k], v[i, k], u[i, k - 1, -1] if k else u0[i]
                mujoco.mj_forward(model, state)
                a, b = state.contact.geom.T
                pads, bases = jaw[a, b], support[a, b]
                depths = -state.contact.dist
                inspected.append([depths[mask].max(initial=0) for mask in (pads, bases, ~(pads | bases))])
    depths = np.asarray(inspected)
    limits = [JAW_BRICK_LIMIT_M, BYSTANDER_SUPPORT_LIMIT_M, WORLD_LIMIT_M]
    result = dict(
        reference_split="train",
        clips=len(train),
        decision_boundaries=len(depths),
        p95_on_contact_mm={
            name: 1000 * float(np.quantile(column[column > 0], 0.95))
            for name, column in zip(("jaw_brick", "bystander_support", "other"), depths.T, strict=True)
        },
        limits_mm=(1000 * np.asarray(limits)).tolist(),
        old_uniform_limit_eligible_percent=100 * float((depths.max(1) <= WORLD_LIMIT_M).mean()),
        calibrated_overlap_eligible_percent=100 * float(np.all(depths <= limits, axis=1).mean()),
    )
    (OUT.parent / "bank_contact_calibration.json").write_text(json.dumps(result, indent=2) + "\n")


@torch.inference_mode()
def probe_warp(rows, source, saved_positions):
    """Repeat the initial motor sequence in the training engine and inspect actual solver distances."""
    from mjlab.tasks.duplo_grasp.plate_physics import PlatePhysics

    with np.load(source, allow_pickle=False) as bank:
        q, v, u, program = [
            torch.tensor(bank[key], dtype=torch.float32, device="cuda")
            for key in ("initial_qpos", "initial_qvel", "initial_ctrl", "controls")
        ]
    probes = [
        (round(shove["decision_end_s"] / 0.02), idx) for idx, row in enumerate(rows) for shove in row.get("shoves", [])
    ]
    if not probes:
        return
    sim = PlatePhysics(ROOT / "scene.xml", len(rows), "cuda:0")
    sim.reset(torch.arange(len(rows), device="cuda"), q, v, torch.ones(len(rows), device="cuda"), initial_ctrl=u)
    model = sim.sim.mj_model
    pads, bases = contact_pair_groups(model)
    thresholds = bank_contact_limits(model)
    result = []
    for frame in range(1 + max(k for k, _ in probes)):
        if frame:
            for tick in range(4):
                sim.step(program[:, frame - 1, tick])
        sim.forward()
        for k, i in probes:
            if frame != k:
                continue
            n = int(sim.sim.data.nacon._tensor[0])
            c = sim.sim.data.contact
            world = c.worldid._tensor[:n] == i
            a, b = c.geom._tensor[:n][world].cpu().numpy().T
            depths = -c.dist._tensor[:n][world].cpu().numpy()
            pad, base = pads[a, b], bases[a, b]
            target_delta = float(np.linalg.norm(sim.qpos[i, 6:9].cpu().numpy() - saved_positions[i, frame, 6:9]))
            result.append(
                dict(
                    clip=rows[i]["clip_id"],
                    time_s=round(k * 0.02, 2),
                    max_mm={
                        name: float(1000 * depths[mask].max(initial=0))
                        for name, mask in (("jaw_brick", pad), ("bystander_support", base), ("other", ~(pad | base)))
                    },
                    target_position_replay_delta_m=target_delta,
                    old_overlap_gate=bool(np.all(depths <= WORLD_LIMIT_M)),
                    calibrated_overlap_gate=bool(np.all(depths <= thresholds[a, b])),
                )
            )
    (OUT.parent / "mjlab_shove_admission.json").write_text(json.dumps(result, indent=2) + "\n")


def main(*, verify_warp: bool = False, wandb_mode: str = "disabled") -> None:
    with np.load(ROOT / "clutter-references/native_full.npz", allow_pickle=False) as archive:
        native = {key: archive[key] for key in ("clip_ids", "lengths", "qpos")}
    with np.load(ROOT / "clutter-reference-mjlab-replay/mjlab_trajectories.npz", allow_pickle=False) as archive:
        replay = {
            key: archive[key] for key in ("clip_ids", "lengths", "qpos", "qvel", "ctrl", "all_contacts", "layout_seed")
        }
    audit = json.loads((ROOT / "clutter-reference-mjlab-replay" / "plate_audit.json").read_text())
    manifest = json.loads((ROOT / "clutter-references" / "manifest.json").read_text())
    assert np.array_equal(native["clip_ids"], replay["clip_ids"])
    assert np.all(native["lengths"] == replay["lengths"])
    tol = TrackingTolerances()
    rows = []
    all_touch_before, any_touch_before, positive_touch_before = 0, 0, 0
    reward_identity_max = 0.0
    cutoff_with_jaw_touch = 0
    first_failures, any_failures = [], 0
    for i in range(len(native["clip_ids"])):
        length = int(native["lengths"][i])
        # The high-rate reference replay records four 20-ms samples per policy decision.
        ref = native["qpos"][i, :length:4, 6:13].astype(np.float64)
        observed = replay["qpos"][i, :length:4, 6:13].astype(np.float64)
        metrics = score(observed, ref)
        native_metrics = score(ref, ref)
        reward_identity_max = max(
            reward_identity_max,
            float(
                np.max(
                    np.abs(
                        metrics["reward_step"]
                        - sum(
                            metrics[name + "_step"]
                            for name in ("object_pose", "object_orientation_penalty", "object_motion_progress")
                        )
                    )
                )
            ),
        )
        failure = metrics["object_failure"]
        cutoff = first_true(failure)
        if cutoff is not None:
            first_failures.append((cutoff + 1) * 0.08)
            any_failures += 1
        # Count a decision if either jaw touches any bystander at a 20-ms
        # state during that action. Recorded all_contacts identifies jaws only.
        contact20 = replay["all_contacts"][i, :length, 1:, :2].any(axis=(1, 2))
        decisions = len(failure)
        touch = np.array([contact20[4 * k + 1 : 4 * k + 5].any() for k in range(decisions)])
        if cutoff is not None:
            cutoff_with_jaw_touch += bool(touch[cutoff])
        prior = touch[:cutoff] if cutoff is not None else touch
        all_touch_before += int(prior.sum())
        any_touch_before += bool(prior.any())
        positive_touch_before += int(np.count_nonzero(prior & (metrics["reward_step"][: len(prior)] > 0)))
        pos = metrics["object_position_error_m"]
        ang = metrics["object_orientation_error_rad"]
        outside = (
            np.linalg.norm(replay["qpos"][i, :length, 13:].reshape(-1, 5, 7)[:, :, :2] - PLATE_CENTER, axis=-1)
            > PLATE_RADIUS
        )
        trial = audit["mjlab_trajectories"]["trials"][i]
        row = {
            "clip_id": int(native["clip_ids"][i]),
            "layout_seed": int(replay["layout_seed"][i]),
            "decisions": decisions,
            "first_training_cutoff_s": None if cutoff is None else round((cutoff + 1) * 0.08, 3),
            "jaw_bystander_touch_decisions_before_cutoff": int(prior.sum()),
            "positive_reward_jaw_touch_decisions_before_cutoff": int(
                np.count_nonzero(prior & (metrics["reward_step"][: len(prior)] > 0))
            ),
            "jaw_bystander_touch_decisions_full": int(touch.sum()),
            "first_jaw_touch_s": None if first_true(touch) is None else round((first_true(touch) + 1) * 0.08, 3),
            "max_position_error_m": round(float(pos.max()), 6),
            "max_angle_error_rad": round(float(ang.max()), 6),
            "bystander_center_outside_rim": bool(outside.any()),
            "measured_clearances": trial["measured_clearances"],
            "target_lift": trial["target_lift"],
            "wrong_grasp_slots": trial["wrong_grasp_slots"],
        }
        if trial["measured_clearances"]:
            row["shoves"] = []
            for shove in trial["measured_clearances"]:
                t = float(shove["time_s"])
                k = min(int(np.ceil(t / 0.08)) - 1, decisions - 1)
                row["shoves"].append({
                    **shove,
                    "decision_end_s": round((k + 1) * 0.08, 3),
                    "reward_step": round(float(metrics["reward_step"][k]), 6),
                    "native_reward_step": round(float(native_metrics["reward_step"][k]), 6),
                    "reward_terms_step": {
                        name: round(float(metrics[name + "_step"][k]), 6)
                        for name in ("object_pose", "object_orientation_penalty", "object_motion_progress")
                    },
                    "position_error_m": round(float(pos[k]), 6),
                    "angle_error_rad": round(float(ang[k]), 6),
                    "object_failure_this_decision": bool(failure[k]),
                    "training_cutoff_at_or_before_shove": cutoff is not None and cutoff <= k,
                })
        rows.append(row)
    model = mujoco.MjModel.from_xml_path(str(ROOT / "scene.xml"))
    for i, row in enumerate(rows):
        if "shoves" not in row:
            continue
        window = contact_window(model, replay, i, max(s["time_s"] for s in row["shoves"]) + 0.08)
        for shove in row["shoves"]:
            slot = int(shove["slot"])
            j = int(round(shove["time_s"] / 0.02))
            indices = np.flatnonzero(window["arm"][: j + 1, slot])
            shove["arm_contact_recorded_state_before_clearance"] = bool(len(indices))
            shove["first_arm_contact_s"] = None if not len(indices) else round(float(indices[0] * 0.02), 3)
            shove["jaw_contact_recorded_state_before_clearance"] = bool(window["jaw"][: j + 1, slot, :2].any())
            endpoint = int(round(shove["decision_end_s"] / 0.02))
            q = replay["qpos"][i, endpoint]
            bystander_pose = q[13:].reshape(5, 7)
            wrong_airborne_pinch = bool(
                np.any(
                    window["jaw"][endpoint, 1:, :2].all(axis=-1)
                    & ~window["jaw"][endpoint, 1:, 2]
                    & (bystander_pose[:, 2] > 0.055)
                )
            )
            max_radius = float(np.linalg.norm(bystander_pose[:, :2] - PLATE_CENTER, axis=-1).max())
            penetration = float(window["penetration"][endpoint])
            shove["native_reconstructed_endpoint_max_penetration_m"] = round(penetration, 6)
            shove["endpoint_wrong_airborne_pinch"] = wrong_airborne_pinch
            shove["endpoint_max_bystander_center_radius_m"] = round(max_radius, 6)
            other_checks = bool(
                shove["position_error_m"] <= tol.object_position_m
                and shove["angle_error_rad"] <= tol.object_rotation_rad
                and max_radius <= PLATE_RADIUS
                and not wrong_airborne_pinch
            )
            shove["before_calibration_bank_eligible"] = other_checks and penetration <= WORLD_LIMIT_M
            shove["endpoint_physical_bank_eligible"] = other_checks and bool(window["within_limits"][endpoint])
    report = {
        "sources": {
            "native": "clutter-references/native_full.npz",
            "replay": "clutter-reference-mjlab-replay/mjlab_trajectories.npz",
            "audit": "clutter-reference-mjlab-replay/plate_audit.json",
            "native_exact_replay_max_error": manifest["native_exact_replay_max_error"],
        },
        "method": "Control-only MJWarp states compared at each 80-ms endpoint with corresponding measured native six-body target transition; recorded 20-ms jaw contacts; MuJoCo forward of MJWarp recorded states for shove arm contacts.",
        "cutoffs": {
            "position_m": tol.object_position_cutoff_m,
            "angle_rad": tol.object_rotation_cutoff_rad,
            "bank_jaw_brick_overlap_m": JAW_BRICK_LIMIT_M,
            "bank_bystander_support_overlap_m": BYSTANDER_SUPPORT_LIMIT_M,
            "bank_other_overlap_m": WORLD_LIMIT_M,
        },
        "summary": {
            "clips": len(rows),
            "clips_with_first_training_cutoff": any_failures,
            "first_training_cutoffs_with_jaw_bystander_touch_same_decision": cutoff_with_jaw_touch,
            "clips_with_jaw_bystander_touch_before_cutoff": any_touch_before,
            "jaw_bystander_touch_decisions_before_cutoff": all_touch_before,
            "positive_reward_jaw_touch_decisions_before_cutoff": positive_touch_before,
            "reward_step_minus_sum_terms_max_abs": reward_identity_max,
            "first_training_cutoff_s_median": None
            if not first_failures
            else round(float(np.median(first_failures)), 3),
            "measured_clearance_then_lift_clips": sum(
                bool(r["measured_clearances"]) and r["target_lift"] for r in rows
            ),
        },
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    source = ROOT / "clutter-references/native_full.npz"
    calibrate(model, source)
    if verify_warp:
        probe_warp(rows, source, replay["qpos"])
    examples = [
        dict(
            clip=row["clip_id"],
            clearance_mm=shove["gain_mm"],
            shove_s=shove["time_s"],
            reward=shove["reward_step"],
            physical_bank_eligible=shove["endpoint_physical_bank_eligible"],
            first_target_cutoff_s=row["first_training_cutoff_s"],
            target_lift=row["target_lift"],
        )
        for row in rows
        for shove in row.get("shoves", [])
    ]
    with track(
        OUT.parent, "bystander-contact-and-shove-audit", report["cutoffs"], stage="contact_audit", mode=wandb_mode
    ) as log:
        media = {}
        if examples:
            csv_path = OUT.parent / "measured_shoves.csv"
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(examples[0]))
                writer.writeheader()
                writer.writerows(examples)
            media["contacts/measured_shoves_csv"] = csv_path
        calibration = json.loads((OUT.parent / "bank_contact_calibration.json").read_text())
        log.log(
            {
                **report["summary"],
                "eligible_for_overlap_gate_before_percent": calibration["old_uniform_limit_eligible_percent"],
                "eligible_for_overlap_gate_after_percent": calibration["calibrated_overlap_eligible_percent"],
            },
            step=0,
            media=media,
        )
    print(json.dumps(report["summary"], indent=2))
    for row in rows:
        if "shoves" in row:
            print(
                json.dumps(
                    {k: row[k] for k in ("clip_id", "first_training_cutoff_s", "shoves", "target_lift")}, indent=2
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-warp", action="store_true")
    parser.add_argument("--wandb", choices=("disabled", "online", "offline"), default="disabled")
    parser.add_argument(
        "--policy-rollouts", nargs="+", type=Path, help="Recorded teacher trials with a neighboring plate_audit.json"
    )
    parser.add_argument("--references", type=Path, default=ROOT / "clutter-references/augmented.npz")
    parser.add_argument("--bank-checkpoint", type=Path, help="Count confirmed physical states that touch bystanders")
    parser.add_argument("--training-log", type=Path, help="Count contact and cutoff events from a PPO training JSONL")
    args = parser.parse_args()
    if args.training_log:
        print(training_contact_report(args.training_log))
    elif args.bank_checkpoint:
        print(bank_contact_report(args.bank_checkpoint))
    elif args.policy_rollouts:
        for path in args.policy_rollouts:
            result = policy_contact_report(path, args.references)
            print(path, {key: value for key, value in result.items() if key != "clearances"})
    else:
        main(verify_warp=args.verify_warp, wandb_mode=args.wandb)
