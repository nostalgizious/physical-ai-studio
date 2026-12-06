# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Generate measured bad-start grasp attempts and externally requested retries.

The scene has one free brick and position-controlled robot joints. Only the
initial free-joint pose changes. Settling, misses, recovery, retries, and any
later inspection motions use the scene's ordinary contact physics. Every failed
attempt is retained; a side orientation is never itself a failure label.
"""

# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, too-many-locals]
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from grasp_retry import GraspRetryProtocol
from multiview_data import ContactGroups, certify
from regrasp_planner import MultiViewTrial
from scipy.spatial.transform import Rotation

STARTS = {
    "upright": (0.0, 0.0, 0.0),
    "studs_down": (np.pi, 0.0, 0.0),
    "side_pos_x": (0.0, np.pi / 2, 0.0),
    "side_neg_x": (0.0, -np.pi / 2, 0.0),
    "side_pos_y": (-np.pi / 2, 0.0, 0.0),
    "side_neg_y": (np.pi / 2, 0.0, 0.0),
}


def support_orientation(quat: np.ndarray) -> dict[str, Any]:
    """Classify the measured local face supporting the brick on the table.

    Returns:
        The measured support label and each local axis's world-up alignment.
    """
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=float))
    local_up = matrix.reshape(3, 3)[2]
    index = int(np.argmax(np.abs(local_up)))
    direction = float(local_up[index])
    label = (
        ("upright" if direction > 0 else "studs_down")
        if index == 2
        else (f"side_{'neg' if direction > 0 else 'pos'}_{'xy'[index]}")
    )
    return {"label": label, "local_axes_dot_world_up": local_up.tolist(), "support_axis_alignment": abs(direction)}


def initialize_start(model: mujoco.MjModel, name: str, xy: np.ndarray, yaw: float) -> None:
    """Set one initial free pose before constructing or stepping a trial."""
    rotation = Rotation.from_euler("z", yaw) * Rotation.from_euler("xyz", STARTS[name])
    quat = rotation.as_quat()[[3, 0, 1, 2]]
    height = 0.0096 if name == "upright" else 0.014 if name == "studs_down" else 0.0159
    model.qpos0[6:9] = [*xy, height + 0.0005]
    model.qpos0[9:13] = quat


class SidePickTrial(MultiViewTrial):
    """Contact-driven challenge trial with a callable, observation-based retry.

    ``attempt_grasp`` never retries itself. A caller explicitly invokes
    ``reset_for_retry`` and then ``attempt_grasp`` to execute another attempt.
    Assign ``protocol`` to a GraspRetryProtocol to feed it each measured frame.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        """Initialize recording and contact groups before any physics step."""
        super().__init__(model)
        colliding = (model.geom_contype | model.geom_conaffinity) != 0
        self.brick_geoms = set(np.flatnonzero((model.geom_bodyid == self.brick_bid) & colliding))
        self.protocol: Any = None
        self.attempts: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.initial_support: dict[str, Any] | None = None

    def _contact(self, sample: mujoco.MjData) -> dict[str, Any]:
        counts = np.zeros(3, dtype=int)
        forces = np.zeros(3)
        wrench = np.zeros(6)
        table = self.model.geom("table").id
        for i in range(sample.ncon):
            a, b = int(sample.contact[i].geom1), int(sample.contact[i].geom2)
            if a not in self.brick_geoms and b not in self.brick_geoms:
                continue
            other = b if a in self.brick_geoms else a
            group = 0 if other in self.fixed_geoms else 1 if other in self.moving_geoms else 2 if other == table else -1
            if group < 0 or sample.contact[i].dist > 0:
                continue
            mujoco.mj_contactForce(self.model, sample, i, wrench)
            force = max(0.0, float(wrench[0]))
            if force > 1e-5:
                counts[group] += 1
                forces[group] += force
        return {
            "fixed_jaw": int(counts[0]),
            "moving_jaw": int(counts[1]),
            "table": int(counts[2]),
            "fixed_jaw_normal_force_N": float(forces[0]),
            "moving_jaw_normal_force_N": float(forces[1]),
            "table_normal_force_N": float(forces[2]),
            "jaw_normal_force_N": float(forces[:2].sum()),
        }

    def record(self) -> None:
        """Record a measured state and feed the external protocol if attached."""
        super().record()
        if self.protocol is not None:
            self.protocol.observe(self.observation())

    def observation(self) -> dict[str, Any]:
        """Return measured pose and forceful contacts for an external decision.

        Returns:
            Time, pose, phase, each-jaw normal force, and support contacts.
        """
        frame = self.frames[-1] if self.frames else None
        contacts = frame["contacts"] if frame else self._contact(self.data)
        return {
            "time_s": float(self.data.time),
            "brick_pos_m": self.pose().tolist(),
            "brick_quat_wxyz": self.data.body(self.brick_bid).xquat.tolist(),
            "forceful_contacts": {key: bool(contacts[key]) for key in ("fixed_jaw", "moving_jaw", "table")},
            "jaw_normal_force_N": [contacts["fixed_jaw_normal_force_N"], contacts["moving_jaw_normal_force_N"]],
            "phase": self.phase,
        }

    def settle_start(self) -> dict[str, Any]:
        """Physically settle the incoming support orientation under gravity.

        Returns:
            The measured support orientation and settled position.
        """
        self.advance(self.command, 0.80, "initial_settle")
        self.initial_support = support_orientation(self.data.body(self.brick_bid).xquat)
        self.initial_support.update(
            time_s=float(self.data.time),
            brick_pos_m=self.pose().tolist(),
            table_supported=bool(self.frames[-1]["contacts"]["table"]),
        )
        return self.initial_support

    def attempt_grasp(
        self,
        offset_xy_m: np.ndarray | None = None,
        *,
        adaptive_width: bool = True,
        nominal_height: bool = False,
        pinch: float | None = None,
    ) -> dict[str, Any]:
        """Execute one commanded attempt and label its actual bilateral lift.

        Args:
            offset_xy_m: Commanded approach error relative to fresh observed XY.
            adaptive_width: Fit closing width to the observed box projection.
            nominal_height: Use upright center height as a deliberately stale pose.
            pinch: Optional explicit gripper closure target in radians.

        Returns:
            Commanded target, observations, and sustained measured success label.
        """
        index = len(self.attempts)
        start = self.observation()
        if self.protocol is not None:
            self.protocol.start_attempt(start)
        center = self.pose().copy()
        center[:2] += np.zeros(2) if offset_xy_m is None else offset_xy_m
        center[2] = 0.0116 if nominal_height else center[2] + 0.0015
        matrix = self.data.body(self.brick_bid).xmat.reshape(3, 3)
        projected_width = float(2 * np.abs(matrix[1]) @ np.array([0.0159, 0.0159, 0.0096]))
        close = float(pinch if pinch is not None else (0.025 if adaptive_width and projected_width < 0.026 else 0.16))
        command = {
            "event": "grasp_command",
            "attempt_index": index,
            "time_s": float(self.data.time),
            "observed_pose_before_command": start,
            "target_midpoint_m": center.tolist(),
            "offset_xy_m": (np.zeros(2) if offset_xy_m is None else offset_xy_m).tolist(),
            "gripper_target_rad": close,
            "nominal_height": nominal_height,
        }
        self.events.append(command)
        begin = len(self.frames)
        above = self.ik(center + np.array([0.0, 0.0, 0.075]), close)
        above[-1] = self.opening
        self.advance(above, 0.90, f"attempt_{index}_approach")
        down = self.ik(center, close)
        down[-1] = self.opening
        command["approach_joints_rad"] = above.tolist()
        command["grasp_joints_rad"] = down.tolist()
        self.advance(down, 1.00, f"attempt_{index}_descend")
        command["measured_preclosure_gripper_quat_wxyz"] = self.data.body("gripper").xquat.tolist()
        command["measured_preclosure_midpoint_m"] = (
            (self.data.geom(self.fixed_id).xpos + self.data.geom(self.moving_id).xpos) * 0.5
        ).tolist()
        closed = down.copy()
        closed[-1] = close
        self.advance(closed, 0.70, f"attempt_{index}_pinch")
        self.advance(closed, 0.30, f"attempt_{index}_settle_grasp")
        lifted = self.ik(center + np.array([0.0, 0.0, 0.095]), close)
        self.advance(lifted, 1.20, f"lift_{index}")
        self.advance(lifted, 0.40, f"lift_check_{index}")
        finish = self.observation()
        tail = [f for f in self.frames[begin:] if f["time"] >= self.data.time - 0.300001]
        lifted_frames = [
            bool(
                f["brick_pos"][2] - start["brick_pos_m"][2] >= 0.045
                and f["brick_pos"][2] > 0.055
                and f["contacts"]["fixed_jaw"]
                and f["contacts"]["moving_jaw"]
                and not f["contacts"]["table"],
            )
            for f in tail
        ]
        success = bool(len(tail) >= 12 and all(lifted_frames))
        result = {
            "attempt_index": index,
            "start_time_s": start["time_s"],
            "end_time_s": finish["time_s"],
            "command": command,
            "observation": finish,
            "bilateral_lift_success": success,
            "lift_evidence_s": float(tail[-1]["time"] - tail[0]["time"]) if success else 0.0,
            "relative_lift_m": finish["brick_pos_m"][2] - start["brick_pos_m"][2],
            "measured_orientation_after": support_orientation(np.asarray(finish["brick_quat_wxyz"])),
        }
        if self.protocol is not None:
            result["protocol_status"] = self.protocol.finish_attempt(finish)
        self.attempts.append(result)
        self.events.append({"event": "grasp_observation", **result})
        return result

    def reset_for_retry(self) -> dict[str, Any]:
        """Open over a table-supported block, clear the jaws, and observe again.

        A held block is lowered until measured table support before opening.
        A missed block remains where contact physics placed it. This method
        assigns actuator targets only and never assigns the free-joint state.

        Returns:
            A fresh measured pose and contact observation after jaw clearance.
        """
        index = len(self.attempts) - 1
        before = self.observation()
        self.events.append({
            "event": "recovery_command",
            "time_s": before["time_s"],
            "attempt_index": index,
            "observation": before,
        })
        if not before["forceful_contacts"]["table"]:
            midpoint = (self.data.geom(self.fixed_id).xpos + self.data.geom(self.moving_id).xpos) / 2
            for step in range(12):
                target = midpoint.copy()
                target[2] -= (step + 1) * 0.008
                target[2] = max(0.012, target[2])
                lower = self.ik(target, float(self.command[-1]))
                self.advance(lower, 0.16, f"recovery_{index}_lower_to_support")
                if self.observation()["forceful_contacts"]["table"]:
                    break
        opened = self.command.copy()
        opened[-1] = self.opening
        self.advance(opened, 0.60, f"recovery_{index}_open")
        center = self.pose().copy()
        above = self.ik(center + np.array([0.0, 0.0, 0.09]), self.pinch)
        above[-1] = self.opening
        self.advance(above, 1.00, f"recovery_{index}_clear")
        self.advance(above, 0.50, f"recovery_{index}_observe_supported")
        observation = self.observation()
        self.events.append({
            "event": "recovery_observation",
            "time_s": observation["time_s"],
            "attempt_index": index,
            "observation": observation,
        })
        return observation

    def normalize_for_inspection(self) -> dict[str, Any]:
        """Turn the proven side-X grip onto the table before full inspection.

        The working incoming orientation is local +X down with yaw near pi.
        This supported turn is deliberately restricted to that demonstrated
        basin; all other support directions retain their challenge outcomes.

        Returns:
            The measured normalization result, including support before opening.
        """
        before = self.observation()
        self.events.append({
            "event": "normalization_command",
            "observation": before,
            "pitch_rad": 0.60,
            "roll_rad": -1.55,
        })
        turn = self.oriented_ik(np.array([0.235, 0.0, 0.12]), 0.60, -1.55)
        self.advance(turn, 1.80, "normalize_turn")
        self.advance(turn, 0.40, "normalize_hold")
        place = self.oriented_ik(np.array([0.225, 0.0, 0.016]), 0.60, -1.55)
        self.advance(place, 1.80, "normalize_place")
        self.advance(place, 0.40, "normalize_support")
        supported = self.observation()
        if not supported["forceful_contacts"]["table"]:
            result = {"success": False, "reason": "no_measured_table_support", "observation": supported}
            self.events.append({"event": "normalization_observation", **result})
            return result
        opened = place.copy()
        opened[-1] = 0.60
        self.advance(opened, 0.80, "normalize_open")
        self.advance(opened, 0.60, "normalize_release")
        clear = self.oriented_ik(np.array([0.23, 0.0, 0.09]), 0.60, -1.55)
        clear[-1] = 0.60
        self.advance(clear, 1.40, "normalize_clear")
        self.advance(clear, 0.40, "normalize_settle")
        observed = self.observation()
        orientation = support_orientation(np.asarray(observed["brick_quat_wxyz"]))
        result = {
            "success": bool(
                orientation["label"] == "upright"
                and orientation["support_axis_alignment"] > 0.99
                and observed["forceful_contacts"]["table"]
                and not any(observed["forceful_contacts"][key] for key in ("fixed_jaw", "moving_jaw")),
            ),
            "orientation": orientation,
            "supported_before_opening": supported,
            "observation": observed,
        }
        self.events.append({"event": "normalization_observation", **result})
        return result


def run_one(job: dict[str, Any]) -> dict[str, Any]:  # ruff: ignore[too-many-statements]
    """Execute and save one reproducible challenge episode, retaining failures.

    Returns:
        All measured attempt outcomes, protocol events, and replay audit.
    """
    model = mujoco.MjModel.from_xml_path(job["scene"])
    initialize_start(model, job["start"], np.asarray(job["xy"]), job["yaw"])
    trial = SidePickTrial(model)
    initial = trial.settle_start()
    protocol = GraspRetryProtocol(max_attempts=2, lift_hold_s=0.30)
    trial.protocol = protocol
    first = trial.attempt_grasp(
        np.asarray(job["offset"]),
        adaptive_width=job["first_adaptive"],
        nominal_height=job["nominal_height"],
    )
    if not first["bilateral_lift_success"] and job["retry"]:
        trial.reset_for_retry()
        command = {
            "event": "external_retry_command",
            "command": "retry_grasp",
            "request_id": f"{job['episode_id']}-retry-1",
            "time_s": float(trial.data.time),
            "source": "scripted_external_command",
            "attempt_index": 0,
            "attempt_id": trial.protocol.status()["attempt_id"],
        }
        trial.events.append(command)
        decision = trial.protocol.request_retry(command)
        trial.events.append({"event": "retry_gate_observation", "time_s": float(trial.data.time), **decision})
        if decision["accepted"]:
            trial.attempt_grasp(np.asarray(job["retry_offset"]), adaptive_width=True)
    # Planned normalization releases belong to the inspection plan, not to the
    # failed-grasp retry protocol. Preserve the finished attempt protocol intact.
    trial.protocol = None
    normalization = None
    planner_metrics = None
    quarter_turns: list[dict[str, Any]] = []
    attempted_retry_success = len(trial.attempts) > 1 and trial.attempts[-1]["bilateral_lift_success"]
    if job.get("long_inspection") and trial.attempts[-1]["bilateral_lift_success"]:
        normalization = trial.normalize_for_inspection()
        if normalization["success"]:
            if job.get("extra_physical_quarter_turns"):
                rotation = trial.data.body(trial.brick_bid).xmat.reshape(3, 3)
                yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
                count = round(yaw / (np.pi / 2)) % 4
                trial.events.append({
                    "event": "quarter_turns_command",
                    "observed_yaw_rad": yaw,
                    "quarter_turns": count,
                    "target_simulator_yaw_rad": 0.0,
                })
                for index in range(count):
                    grasp = trial.attempt_grasp()
                    if not grasp["bilateral_lift_success"]:
                        quarter_turns.append({"index": index, "success": False, "grasp": grasp})
                        break
                    trial.place_and_release()
                    observed = trial.observation()
                    orientation = support_orientation(np.asarray(observed["brick_quat_wxyz"]))
                    supported = bool(
                        orientation["label"] == "upright"
                        and observed["forceful_contacts"]["table"]
                        and not observed["forceful_contacts"]["fixed_jaw"]
                        and not observed["forceful_contacts"]["moving_jaw"],
                    )
                    quarter_turns.append({
                        "index": index,
                        "success": supported,
                        "grasp": grasp,
                        "orientation": orientation,
                        "observation": observed,
                    })
                    if not supported:
                        break
            if all(turn["success"] for turn in quarter_turns):
                planner_metrics = trial.run()
    arrays = extract_arrays(trial)
    output = Path(job["output"])
    np.savez_compressed(output / f"{job['episode_id']}.npz", **arrays)
    report = {key: job[key] for key in ("episode_id", "seed", "split", "start", "xy", "yaw")}
    replay = audit_controls(model, arrays)
    certificate = (
        certify(model, arrays["time_s"], arrays["qpos"], arrays["qvel"], arrays["phase"], arrays["contacts"], stride=4)
        if normalization and normalization["success"]
        else None
    )
    eligible = bool(certificate and certificate["ready_for_vla"] and replay["passed"])
    report.update(
        initial_support=initial,
        attempts=trial.attempts,
        events=trial.events,
        protocol_events=protocol.events,
        protocol_status=protocol.status(),
        controls_replay_audit=replay,
        duration_s=float(trial.data.time),
        any_lift_success=any(a["bilateral_lift_success"] for a in trial.attempts),
        retry_success=attempted_retry_success,
        retained_failure=any(not a["bilateral_lift_success"] for a in trial.attempts),
        normalization=normalization,
        full_planner_metrics=planner_metrics,
        physical_quarter_turns=quarter_turns,
        full_inspection_certificate=certificate,
        numeric_clip_id=job.get("numeric_clip_id"),
        full_inspection_eligible=eligible,
        camera_grading_eligible=eligible,
        physics_modification_after_initialization=False,
    )
    (output / f"{job['episode_id']}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def extract_arrays(trial: SidePickTrial) -> dict[str, np.ndarray]:
    """Store complete measured states, control substeps, contacts, and phases.

    Returns:
        Time-aligned arrays with four controls per measured transition.
    """
    frames = trial.frames
    contacts = np.array([[bool(f["contacts"][k]) for k in ("fixed_jaw", "moving_jaw", "table")] for f in frames])
    forces = np.array([
        [f["contacts"][k] for k in ("fixed_jaw_normal_force_N", "moving_jaw_normal_force_N", "table_normal_force_N")]
        for f in frames
    ])
    return {
        "time_s": np.array([0.0] + [f["time"] for f in frames]),
        "qpos": np.array([trial.initial_qpos] + [f["qpos"] for f in frames]),
        "qvel": np.array([trial.initial_qvel] + [f["qvel"] for f in frames]),
        "controls": np.asarray(trial.controls_rad, dtype="f8").reshape(-1, 4, trial.model.nu),
        "phase": np.array(["initial_state"] + [f["phase"] for f in frames]),
        "contacts": np.vstack([np.zeros((1, 3), dtype=bool), contacts]),
        "normal_force_N": np.vstack([np.zeros((1, 3)), forces]).astype("f4"),
        "tip_midpoint": np.array(
            [initial_midpoint(trial)] + [(np.asarray(f["fixed_tip_pos"]) + f["moving_tip_pos"]) / 2 for f in frames],
            dtype="f4",
        ),
        "physics_timestep_s": np.array(trial.model.opt.timestep),
        "substeps": np.array(4),
    }


def initial_midpoint(trial: SidePickTrial) -> np.ndarray:
    """Compute the midpoint in the stored initial state without touching the trial.

    Returns:
        The initial world-space fingertip midpoint in metres.
    """
    data = mujoco.MjData(trial.model)
    data.qpos[:] = trial.initial_qpos
    mujoco.mj_forward(trial.model, data)
    return (data.geom_xpos[trial.fixed_id] + data.geom_xpos[trial.moving_id]) * 0.5


def audit_controls(model: mujoco.MjModel, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Independently replay every actuator substep and verify the saved states.

    Returns:
        Maximum state error, contact disagreement count, and audit result.
    """
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = arrays["qpos"][0], arrays["qvel"][0]
    data.ctrl[:] = arrays["qpos"][0, :6]
    mujoco.mj_forward(model, data)
    max_error = 0.0
    for index, controls in enumerate(arrays["controls"]):
        for command in controls:
            data.ctrl[:] = command
            mujoco.mj_step(model, data)
        max_error = max(max_error, float(np.abs(data.qpos - arrays["qpos"][index + 1]).max()))
    groups = ContactGroups(model)
    contact_mismatches = 0
    unforced_table_touches = 0
    wrench = np.zeros(6)
    for i in range(len(arrays["qpos"])):
        data.qpos[:], data.qvel[:] = arrays["qpos"][i], arrays["qvel"][i]
        data.ctrl[:] = arrays["controls"][max(0, i - 1), -1]
        mujoco.mj_forward(model, data)
        measured = groups.read(model, data)
        # ContactGroups includes geometric table overlap with zero constraint
        # force. The challenge schema explicitly requires forceful support.
        table_forceful = False
        for j, (a, b) in enumerate(data.contact.geom):
            if data.contact.dist[j] <= 0 and (
                (a in groups.brick and b == groups.table) or (b in groups.brick and a == groups.table)
            ):
                mujoco.mj_contactForce(model, data, j, wrench)
                table_forceful |= bool(wrench[0] > 1e-5)
        unforced_table_touches += int(measured[2] and not table_forceful)
        measured[2] = table_forceful
        contact_mismatches += int(np.any(measured != arrays["contacts"][i]))
    return {
        "max_replayed_qpos_error": max_error,
        "forceful_contact_mismatch_samples": contact_mismatches,
        "unforced_table_overlap_samples": unforced_table_touches,
        "passed": max_error < 0.003 and contact_mismatches == 0,
        "complete_control_substeps": int(arrays["controls"].shape[0] * 4),
    }


def save_reference_bank(output: Path, reports: list[dict[str, Any]]) -> None:
    """Save independently certified long episodes in the ordinary bank schema."""
    eligible = [report for report in reports if report["full_inspection_eligible"]]
    if not eligible:
        return
    keys = ("qpos", "qvel", "phase", "contacts", "tip_midpoint", "controls")
    arrays: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    for report in eligible:
        with np.load(output / f"{report['episode_id']}.npz", allow_pickle=False) as clip:
            for key in keys:
                arrays[key].append(clip[key])
    lengths = np.array([len(clip) for clip in arrays["qpos"]])
    bank = {}
    for key, clips in arrays.items():
        maximum = max(len(clip) for clip in clips)
        bank[key] = np.stack([
            np.pad(clip, [(0, maximum - len(clip))] + [(0, 0)] * (clip.ndim - 1), mode="edge") for clip in clips
        ])
    np.savez_compressed(
        output / "references.npz",
        **bank,
        lengths=lengths,
        split=np.array([row["split"] for row in eligible]),
        clip_ids=np.array([row["numeric_clip_id"] for row in eligible]),
        certified=np.ones(len(eligible), dtype=bool),
        episode_ids=np.array([row["episode_id"] for row in eligible]),
        seeds=np.array([row["seed"] for row in eligible]),
        substeps=4,
        physics_timestep_s=0.005,
    )


def generate(args: argparse.Namespace) -> None:
    """Generate disjoint challenge episodes and summarize every attempted grasp."""
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(args.episodes):
        rng = np.random.default_rng(args.seed + 1009 * i)
        kind = i % 4
        offset = (
            [0.0, 0.0] if kind == 0 else [0.025, 0.0] if kind == 1 else [0.0, 0.024] if kind == 2 else [-0.022, -0.014]
        )
        jobs.append({
            "scene": str(args.scene.resolve()),
            "output": str(args.output.resolve()),
            "episode_id": f"challenge-{args.seed}-{i:04d}",
            "seed": args.seed + 1009 * i,
            "split": "eval" if i % 5 == 0 else "train",
            "start": list(STARTS)[i % len(STARTS)],
            "xy": [float(rng.uniform(0.224, 0.244)), float(rng.uniform(-0.010, 0.014))],
            "yaw": float(rng.uniform(-0.12, 0.12)),
            "offset": offset,
            "first_adaptive": kind == 0,
            "nominal_height": kind == 3,
            "retry": True,
            "retry_offset": [0.0, 0.0] if i % 9 else [0.028, 0.020],
        })
    for i in range(args.long_episodes):
        seed = args.seed + 700001 + 1009 * i
        rng = np.random.default_rng(seed)
        jobs.append({
            "scene": str(args.scene.resolve()),
            "output": str(args.output.resolve()),
            "episode_id": f"long-side-{seed}-{i:04d}",
            "seed": seed,
            "numeric_clip_id": 1000 + i,
            "split": "eval" if i % 5 == 0 else "train",
            "start": "side_pos_x",
            "xy": [float(rng.uniform(0.226, 0.243)), float(rng.uniform(-0.008, 0.010))],
            "yaw": float(np.pi + rng.uniform(-0.07, 0.07)),
            "offset": [0.045, 0.0] if i % 2 else [0.0, 0.0],
            "first_adaptive": True,
            "nominal_height": False,
            "retry": True,
            "retry_offset": [0.0, 0.0],
            "long_inspection": True,
        })
    if args.workers == 1:
        reports = [run_one(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            reports = list(pool.map(run_one, jobs))
    attempts = [attempt for report in reports for attempt in report["attempts"]]
    summary = {
        "seed": args.seed,
        "episodes": len(reports),
        "attempts": len(attempts),
        "initial_support_counts": dict(Counter(row["initial_support"]["label"] for row in reports)),
        "successful_attempts": sum(a["bilateral_lift_success"] for a in attempts),
        "failed_attempts": sum(not a["bilateral_lift_success"] for a in attempts),
        "retried_episodes": sum(len(r["attempts"]) > 1 for r in reports),
        "retry_successes": sum(r["retry_success"] for r in reports),
        "still_failed_after_retry": sum(len(r["attempts"]) > 1 and not r["retry_success"] for r in reports),
        "side_start_retry_successes": sum(r["retry_success"] and r["start"].startswith("side_") for r in reports),
        "full_inspection_eligible": sum(r["full_inspection_eligible"] for r in reports),
        "camera_grading_eligible": sum(r["camera_grading_eligible"] for r in reports),
        "full_inspection_positive_splits": dict(Counter(r["split"] for r in reports if r["full_inspection_eligible"])),
        "long_inspection_scope": (
            "Proven side_pos_x support with yaw near pi; other orientations are challenge attempts."
        ),
        "controls_replay_passes": sum(r["controls_replay_audit"]["passed"] for r in reports),
        "max_replayed_qpos_error": max(r["controls_replay_audit"]["max_replayed_qpos_error"] for r in reports),
        "protocol_outcome_agreement": sum(
            all(a["bilateral_lift_success"] == (a["protocol_status"]["state"] == "success") for a in r["attempts"])
            for r in reports
        ),
        "all_attempts_retained": True,
        "physics_modification_after_initialization": False,
        "contact_order": ["fixed_jaw", "moving_jaw", "table"],
        "controls": "Four 5 ms actuator commands per measured 20 ms transition.",
        "label_rule": (
            "All final 0.30 s samples have each-jaw positive normal force, no table contact, "
            "absolute Z > 0.055 m and >= 0.045 m lift from fresh attempt start."
        ),
        "retry_authority": (
            "A scripted external retry_grasp command follows a failed measured attempt "
            "and physically supported jaw-clear recovery."
        ),
    }
    (args.output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "episodes.json").write_text(json.dumps(reports, indent=2) + "\n")
    save_reference_bank(args.output, reports)
    print(json.dumps(summary, indent=2), flush=True)  # ruff: ignore[print]


def equivalent_search(args: argparse.Namespace) -> None:
    """Run twelve bounded physical normalization probes in a separate directory."""
    output = args.output / "equivalent_search"
    output.mkdir(parents=True, exist_ok=True)
    poses = [("side_pos_x", np.pi), ("side_neg_x", 0.0), ("side_pos_y", np.pi / 2), ("side_neg_y", -np.pi / 2)] * 2
    poses += [("studs_down", i * np.pi / 2) for i in range(4)]
    jobs = []
    for index, (name, yaw) in enumerate(poses):
        seed = args.seed + 900001 + index * 1009
        rng = np.random.default_rng(seed)
        jobs.append({
            "scene": str(args.scene.resolve()),
            "output": str(output.resolve()),
            "episode_id": f"equivalent-{seed}-{index:04d}",
            "seed": seed,
            "numeric_clip_id": 2000 + index,
            "split": "eval" if index % 4 == 0 else "train",
            "start": name,
            "xy": [float(rng.uniform(0.232, 0.238)), float(rng.uniform(-0.003, 0.003))],
            "yaw": float(yaw + rng.uniform(-0.025, 0.025)),
            "offset": [0.0, 0.0],
            "first_adaptive": True,
            "nominal_height": False,
            "retry": True,
            "retry_offset": [0.0, 0.0],
            "long_inspection": True,
            "extra_physical_quarter_turns": True,
        })
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(run_one, jobs))
    summary = {
        "bounded_episode_count": len(reports),
        "attempts": sum(len(row["attempts"]) for row in reports),
        "successes": sum(row["full_inspection_eligible"] for row in reports),
        "failures_retained": sum(not row["full_inspection_eligible"] for row in reports),
        "tested_orientations": dict(Counter(row["start"] for row in reports)),
        "successes_by_orientation": dict(Counter(row["start"] for row in reports if row["full_inspection_eligible"])),
        "forceful_controls_replay_passes": sum(row["controls_replay_audit"]["passed"] for row in reports),
        "all_failures_retained": True,
        "absolute_axis_labels": (
            "Simulator bookkeeping only; an unmarked symmetric real brick does not expose absolute yaw."
        ),
        "search_limit": "Eight lateral probes, four studs-down probes, at most three physical quarter turns per probe.",
        "frozen_original_bank": "../references.npz is untouched.",
    }
    (output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "episodes.json").write_text(json.dumps(reports, indent=2) + "\n")
    save_reference_bank(output, reports)
    print(json.dumps(summary, indent=2), flush=True)  # ruff: ignore[print]


def main() -> None:
    """Run CPU challenge generation from a fixed, unchanged scene."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("artifacts/duplo_inspection/multiview/scene.xml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/duplo_inspection/multiview/challenging_starts"))
    parser.add_argument("--episodes", type=int, default=36)
    parser.add_argument("--long-episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=81173)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--equivalent-search", action="store_true")
    args = parser.parse_args()
    if args.equivalent_search:
        equivalent_search(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
