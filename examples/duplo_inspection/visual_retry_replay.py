# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Exercise camera-authorized grasp retries in live CPU MuJoCo.

The first acquisition deliberately receives a stale pan alignment. The free
brick is assigned only at reset. Rendering and the separate offline scorer are
the only consumers of its pose and contacts. Recovery requires repeated depth
localization clear of the closed high jaws, then camera-confirmed support with
open stationary jaws, and a unique scripted external VLA command. A retry
selects a training motion using a fresh two-camera tabletop estimate.

Run with MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 and a CPU Python environment.
The default matrix includes positive retries, absent/stale/duplicate commands,
wrist glare, and permanent full-camera blackouts. Outcomes include real misses.
"""

# Standalone experiment constants and explicitly saved dictionaries mirror the
# companion replay CLIs; all simulation truth stays at the adapter boundary.
# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, any-type, undocumented-public-init, docstring-missing-returns, docstring-missing-exception, print, raise-vanilla-args, raw-string-in-exception]

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from depth_geometry import DepthGeometry, JawKinematics
from inspection_sensors import InspectionSensors, augment, quality
from inspection_session import CommandProgram, InspectionSession
from multiview_data import ContactGroups, contiguous
from student_distill import digest, load_actor
from vision_grasp import VisualLiftCheck, VisualRetryGate

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/duplo_inspection"
MATRIX = (
    "clean",
    "reflection",
    "clean",
    "reflection",
    "clean",
    "reflection",
    "absent",
    "stale",
    "duplicate",
    "glare",
    "blackout",
    "recovery_blackout",
)


def serial(value: Any) -> Any:
    """Convert measured NumPy values to finite JSON-compatible metadata."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class LiveRetry:
    """Keep camera/controller decisions separate from physics logging and scoring."""

    def __init__(self, args: argparse.Namespace, rig: InspectionSensors, case: int, scenario: str) -> None:
        self.args, self.rig, self.case, self.scenario = args, rig, case, scenario
        self.seed = args.seed + case
        self.actor, self.settings = load_actor(args.student, "cpu")
        if digest(args.references) != self.settings["bank_sha256"]:
            raise ValueError("Student and training motion bank identities differ")
        with np.load(args.references, allow_pickle=False) as bank:
            choices = np.flatnonzero(bank["split"] == "eval")
            i = int(choices[case % len(choices)])
            initial, velocity = bank["qpos"][i, 0].copy(), bank["qvel"][i, 0].copy()
            self.heldout_clip = int(bank["clip_ids"][i])
        # Reset is the sole write to the free-object generalized coordinates.
        self.model = mujoco.MjModel.from_xml_path(str(args.scene))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:], self.data.qvel[:] = initial, velocity
        self.data.ctrl[:] = initial[:6]
        mujoco.mj_forward(self.model, self.data)
        self.incoming = initial[:6].copy()
        self.contacts = ContactGroups(self.model)
        calibration = json.loads(args.calibration.read_text())
        self.geometry = DepthGeometry(calibration["camera_calibration"], calibration["tabletop_bias_xy_m"])
        self.jaws = JawKinematics(args.scene)
        self.verifier = VisualLiftCheck.load(args.verifier)
        self.gate = VisualRetryGate(max_attempts=2)
        self.events: list[dict] = []
        self.observations: list[dict] = []
        self.images: dict[str, list] = {"time_s": [], "depth": [], "wrist_rgb": []}
        self.truth: dict[str, list] = {
            name: [] for name in ("time_s", "qpos", "qvel", "contacts", "phase", "attempt_id", "target")
        }
        self.stage = "initial"
        self.capture_index = 0
        self.modes: Counter = Counter()
        self.max_hold_target_change = 0.0
        self.attempts: list[dict] = []
        self.recovery_started: float | None = None

    def event(self, kind: str, **values: Any) -> None:
        """Save external commands and controller actions at their actual timestamps."""
        self.events.append({"time_s": float(self.data.time), "attempt_id": self.gate.attempt, "event": kind, **values})

    def capture(self) -> dict[str, np.ndarray]:
        """Render through the sensor boundary and save the exact delivered pixels."""
        t = float(self.data.time)
        blackout = self.scenario == "blackout" or (
            self.scenario == "recovery_blackout" and self.recovery_started is not None
        )
        profile = "blackout" if blackout else ("clean" if self.scenario == "clean" else "reflection")
        packet = augment(self.rig.capture(self.data.qpos), profile, self.seed, self.capture_index)
        # Saturated wrist glare is imposed on the actual pixels; depth remains
        # usable, allowing the measured verifier response to determine progress.
        if self.scenario == "glare":
            packet["wrist_rgb"].fill(255)
        estimate = self.geometry.on_table(packet["depth"])
        midpoint = self.jaws.midpoint(self.data.qpos[:6])
        q = quality(packet)
        self.observations.append({
            "time_s": t,
            "attempt_id": self.gate.attempt,
            "stage": self.stage,
            "tabletop_estimate_xy_m": estimate,
            "measured_jaw_midpoint_m": midpoint,
            "joint_positions_rad": self.data.qpos[:6].copy(),
            "jaw_speed_rad_s": float(self.data.qvel[5]),
            "usable": bool(q["usable"]),
            "depth_valid_fraction": q["depth_valid_fraction"],
            "wrist_confidence": float(q["wrist_confidence"]),
            "profile": profile,
        })
        for name in ("depth", "wrist_rgb"):
            self.images[name].append(packet[name].copy())
        self.images["time_s"].append(t)
        self.capture_index += 1
        return packet

    def step(self, targets: np.ndarray, phase: str) -> None:
        """Apply joint motor targets only; retain truth solely for offline scoring."""
        for i, target in enumerate(targets):
            self.data.ctrl[:] = target
            mujoco.mj_step(self.model, self.data)
            if i % 4 == 3:
                mujoco.mj_forward(self.model, self.data)
                values = (
                    float(self.data.time),
                    self.data.qpos.copy(),
                    self.data.qvel.copy(),
                    self.contacts.read(self.model, self.data),
                    phase,
                    self.gate.attempt,
                    target.copy(),
                )
                for field, value in zip(self.truth, values, strict=True):
                    self.truth[field].append(value)

    def hold(self, duration: float, phase: str) -> None:
        """Hold the last six motor targets while continuing fresh camera delivery."""
        target = self.data.ctrl.copy()
        for _ in range(round(duration / 0.08)):
            self.capture()
            self.step(np.repeat(target[None], 16, axis=0), phase)
            self.max_hold_target_change = max(self.max_hold_target_change, float(np.abs(self.data.ctrl - target).max()))

    def interpolate(self, target: np.ndarray, duration: float, phase: str) -> None:
        """Move between measured robot joint targets without object-state access."""
        start = self.data.ctrl.copy()
        n = round(duration / 0.08)
        for i in range(n):
            self.capture()
            fraction = np.arange(i * 16 + 1, (i + 1) * 16 + 1) / (n * 16)
            fraction = 3 * fraction**2 - 2 * fraction**3
            self.step(start + fraction[:, None] * (target - start), phase)

    def attempt(self, measured_xy: np.ndarray | None, *, pan_error: float) -> str:
        """Run the learned sensor student to its first lift gate, then verify at rest."""
        self.stage = "acquisition"
        plan = CommandProgram.from_approach(self.args.references, self.data.qpos[:6], measured_xy_m=measured_xy)
        session = InspectionSession(
            self.actor,
            plan,
            self.settings["servo_config"],
            self.settings["sensor_every"],
            self.data.qpos[:6],
        )
        attempt = {
            "attempt_id": self.gate.attempt,
            "training_clip": plan.clip,
            "fresh_tabletop_estimate_xy_m": measured_xy,
            "pan_error_rad": pan_error,
            "started_at_s": float(self.data.time),
        }
        self.attempts.append(attempt)
        self.event("start_acquisition", **{k: v for k, v in attempt.items() if k != "attempt_id"})
        # The intentional stale alignment is fixed before motion. It is never
        # corrected with new external XY estimates during this first attempt.
        end_lift = int(np.flatnonzero(plan.phases == "lift_0")[-1])
        for _ in range(130):
            packet = self.capture()
            session.observe(packet, float(self.data.time))
            old = session.last_target.copy()
            phase = str(plan.phases[session.frame])
            targets, mode = session.tick(
                float(self.data.time),
                self.data.qpos[:6].copy(),
                self.data.qvel[:6].copy(),
                set(),
                "observe_again",
            )
            if mode == "inspection_active":
                targets[:, 0] += pan_error
                session.last_target = targets[-1].copy()
            else:
                self.max_hold_target_change = max(self.max_hold_target_change, float(np.abs(targets - old).max()))
            self.modes[mode] += 1
            self.step(targets, phase)
            if session.frame >= end_lift - session.frames_per_action:
                break
        if self.scenario == "blackout":
            attempt["visual_decision"] = "observe_again"
            return "observe_again"
        self.stage = "lift_check"
        self.verifier = VisualLiftCheck(self.verifier.model, threshold=self.verifier.threshold)
        decision = "observe_again"
        fixed = self.data.ctrl.copy()
        for _ in range(25):
            packet = self.capture()
            decision = self.verifier.update(
                packet,
                float(self.data.time),
                "lift_check",
                float(self.data.qpos[5]),
                float(self.data.qvel[5]),
            )
            self.observations[-1]["visual_decision"] = decision
            self.step(np.repeat(fixed[None], 16, axis=0), "lift_0")
            if decision != "observe_again":
                break
        attempt["first_visual_decision"] = decision
        if decision == "grasp_confirmed" and self.args.probe_confirmation:
            decision = self.probe_confirmation()
        self.gate.observe("lift_check", decision)
        attempt["visual_decision"] = decision
        attempt["finished_at_s"] = float(self.data.time)
        self.event("lift_decision", decision=decision, gate_state=self.gate.state)
        return decision

    def probe_confirmation(self) -> str:
        """Demand fresh vision consensus after two small closed-jaw hold motions.

        This measures visual robustness, not contact force. It cannot certify
        bilateral contact and its false confirmations remain in offline scores.
        """
        self.stage = "closed_jaw_confirmation_probe"
        original = self.data.ctrl.copy()
        decisions = []
        for sign in (1, -1):
            target = original.copy()
            target[1] -= 0.04
            target[4] += sign * 0.16
            self.event("closed_jaw_hold_probe", target_rad=target)
            self.interpolate(target, 0.48, "lift_confirmation_probe")
            monitor = VisualLiftCheck(self.verifier.model, threshold=self.verifier.threshold)
            decision = "observe_again"
            for _ in range(10):
                packet = self.capture()
                decision = monitor.update(
                    packet,
                    float(self.data.time),
                    "lift_check",
                    float(self.data.qpos[5]),
                    float(self.data.qvel[5]),
                )
                self.observations[-1]["probe_visual_decision"] = decision
                self.step(np.repeat(target[None], 16, axis=0), "lift_confirmation_probe")
                if decision != "observe_again":
                    break
            decisions.append(decision)
        self.interpolate(original, 0.48, "lift_confirmation_probe")
        result = (
            "grasp_confirmed"
            if all(d == "grasp_confirmed" for d in decisions)
            else ("failed_grasp" if "failed_grasp" in decisions else "observe_again")
        )
        self.event("closed_jaw_probe_consensus", decisions=decisions, result=result)
        return result

    def recover(self) -> bool:
        """Open only after repeated depth proves the brick below the closed high jaws."""
        self.stage = "closed_jaw_support_localization"
        self.recovery_started = float(self.data.time)
        self.event("recovery_requested_keep_jaw_closed")
        stable: list[np.ndarray] = []
        fixed = self.data.ctrl.copy()
        for _ in range(32):
            self.capture()
            obs = self.observations[-1]
            xy, tip = obs["tabletop_estimate_xy_m"], obs["measured_jaw_midpoint_m"]
            clear = xy is not None and tip[2] > 0.075 and np.linalg.norm(np.r_[tip[:2] - xy, tip[2] - 0.045]) > 0.04
            stationary = clear and (not stable or np.linalg.norm(xy - stable[-1]) <= 0.006)
            stable = [*stable, xy] if stationary else []
            obs["closed_jaw_table_clear"] = bool(clear)
            obs["stable_localization_frames"] = len(stable)
            self.step(np.repeat(fixed[None], 16, axis=0), "recover_closed_hold")
            if len(stable) >= 4 and float(self.data.qpos[5]) < 0.35:
                self.event(
                    "camera_proved_table_clear",
                    estimate_xy_m=xy,
                    stable_frames=len(stable),
                    jaw_rad=float(self.data.qpos[5]),
                )
                break
        else:
            self.event("recovery_withheld_no_camera_support")
            return False
        self.stage = "open_and_retract"
        opened = self.data.ctrl.copy()
        opened[5] = 0.56
        self.event("open_high_jaws")
        self.interpolate(opened, 0.48, "recover_open_high")
        self.event("retract_to_measured_pregrasp")
        self.interpolate(self.incoming, 1.20, "recover_retract")
        self.stage = "recovery_check"
        monitor = VisualLiftCheck(self.verifier.model, threshold=self.verifier.threshold)
        fixed, stable = self.data.ctrl.copy(), []
        for _ in range(32):
            packet = self.capture()
            xy = self.observations[-1]["tabletop_estimate_xy_m"]
            stationary = xy is not None and (not stable or np.linalg.norm(xy - stable[-1]) <= 0.006)
            stable = [*stable, xy] if stationary else []
            decision = monitor.update(
                packet,
                float(self.data.time),
                "recovery_check",
                float(self.data.qpos[5]),
                float(self.data.qvel[5]),
            )
            self.observations[-1]["visual_decision"] = decision
            if len(stable) < 4:
                decision = "observe_again"
            state = self.gate.observe("recovery_check", decision)
            self.step(np.repeat(fixed[None], 16, axis=0), "recover_supported_open")
            if state == "retry_available":
                self.event("retry_available_supported_open", stable_frames=len(stable), estimate_xy_m=xy)
                return True
        self.event("recovery_withheld_no_supported_open_confirmation")
        return False

    def command(self, command: dict) -> bool:
        """Deliver and record an explicit external VLA command through the retry gate."""
        result = self.gate.request_retry(command)
        self.event("external_vla_command", command=command, result=result)
        return bool(result["accepted"])

    def run(self) -> dict:
        """Run one real control case and score recorded physics after all decisions."""
        if self.scenario == "duplicate":
            self.command({"command": "retry_grasp", "request_id": f"case-{self.case}-duplicate", "attempt_id": 1})
        packet = self.capture()
        xy = self.geometry.on_table(packet["depth"])
        decision = self.attempt(xy, pan_error=self.args.pan_error)
        if decision == "failed_grasp" and self.recover():
            self.stage = "await_explicit_vla_command"
            self.hold(0.48, "await_vla_retry_grasp")
            request = {
                "command": "retry_grasp",
                "request_id": f"case-{self.case}-retry-1",
                "attempt_id": self.gate.attempt,
            }
            if self.scenario == "absent":
                accepted = False
                self.event("no_external_vla_command")
            else:
                if self.scenario == "stale":
                    request["attempt_id"] = 0
                elif self.scenario == "duplicate":
                    request["request_id"] = f"case-{self.case}-duplicate"
                accepted = self.command(request)
            if accepted:
                self.stage = "fresh_retry_localization"
                packet = self.capture()
                xy = self.geometry.on_table(packet["depth"])
                self.event("fresh_retry_image", estimate_xy_m=xy, capture_index=self.capture_index - 1)
                if xy is not None:
                    self.attempt(xy, pan_error=0.0)
                else:
                    self.event("retry_motion_withheld_no_fresh_xy")
            else:
                self.hold(0.80, "rejected_command_hold")
        self.stage = "terminal_hold"
        self.hold(0.48, "terminal_hold")
        return self.score_and_save()

    def score_and_save(self) -> dict:
        """Evaluate recorded truth after control has finished and save all frames."""
        arrays = {k: np.asarray(v) for k, v in self.truth.items()}
        scores = []
        for attempt in self.attempts:
            mask = arrays["attempt_id"] == attempt["attempt_id"]
            start_z = arrays["qpos"][mask, 8][0]
            airborne = mask & np.char.startswith(arrays["phase"], "lift")
            airborne &= arrays["contacts"][:, 0] & arrays["contacts"][:, 1] & ~arrays["contacts"][:, 2]
            airborne &= (arrays["qpos"][:, 8] > 0.055) & (arrays["qpos"][:, 8] - start_z >= 0.045)
            holds = [float(arrays["time_s"][g[-1]] - arrays["time_s"][g[0]]) for g in contiguous(airborne)]
            scores.append({
                **attempt,
                "physical_bilateral_lift": bool(holds and max(holds) >= 0.24 - 1e-6),
                "longest_bilateral_lift_s": max(holds, default=0.0),
                "peak_brick_height_m": float(arrays["qpos"][mask, 8].max()),
            })
        accepted = [e for e in self.events if e["event"] == "external_vla_command" and e["result"]["accepted"]]
        false_lifts = sum(
            s["visual_decision"] == "grasp_confirmed" and not s["physical_bilateral_lift"] for s in scores
        )
        recovery_audit = []
        for event in self.events:
            if event["event"] not in {"open_high_jaws", "external_vla_command"}:
                continue
            if event["event"] == "external_vla_command" and not event["result"]["accepted"]:
                continue
            i = int(np.argmin(np.abs(arrays["time_s"] - event["time_s"])))
            supported_free = bool(arrays["contacts"][i, 2] and not arrays["contacts"][i, :2].any())
            recovery_audit.append({
                "time_s": event["time_s"],
                "event": event["event"],
                "physical_supported_free": supported_free,
                "measured_open_jaw": bool(arrays["qpos"][i, 5] >= 0.45),
            })
        row = {
            "case": self.case,
            "scenario": self.scenario,
            "heldout_clip": self.heldout_clip,
            "duration_s": float(self.data.time),
            "attempts": scores,
            "gate_state": self.gate.state,
            "accepted_retries": len(accepted),
            "false_visual_lift_actions": false_lifts,
            "false_initial_visual_lift_calls": sum(
                s.get("first_visual_decision") == "grasp_confirmed" and not s["physical_bilateral_lift"] for s in scores
            ),
            "offline_recovery_audit": recovery_audit,
            "false_recovery_actions": sum(not a["physical_supported_free"] for a in recovery_audit),
            "max_target_change_during_hold_rad": self.max_hold_target_change,
            "blackout_max_target_delta_rad": float(np.abs(arrays["target"] - self.incoming).max())
            if self.scenario == "blackout"
            else None,
            "mode_counts": dict(self.modes),
            "events": self.events,
            "observations": self.observations,
            "scope": "grasp_lift_only_no_inspection_or_handoff_claim",
        }
        folder = self.args.output / f"case_{self.case:02d}_{self.scenario}"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "offline_physics.npz", **arrays)
        np.savez_compressed(folder / "camera_packets.npz", **{k: np.asarray(v) for k, v in self.images.items()})
        (folder / "result.json").write_text(json.dumps(row, default=serial, indent=2, allow_nan=False) + "\n")
        return row


def main() -> None:
    """Run a targeted real-physics control matrix and save reproducible artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=BASE / "multiview/scene.xml")
    parser.add_argument("--sensor-scene", type=Path, default=BASE / "sensors/scene_sensors.xml")
    parser.add_argument("--calibration", type=Path, default=BASE / "sensors/tabletop_calibration.json")
    parser.add_argument("--references", type=Path, default=BASE / "multiview/references.npz")
    parser.add_argument("--student", type=Path, default=BASE / "multiview/student/models/student_reflection.pt")
    parser.add_argument("--verifier", type=Path, default=BASE / "multiview/vision_retry/grasp_verifier.pt")
    parser.add_argument("--output", type=Path, default=BASE / "multiview/student/visual_retries")
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument(
        "--scenario",
        choices=sorted(set(MATRIX)),
        help="Run one scenario instead of the control matrix",
    )
    parser.add_argument("--pan-error", type=float, default=0.35)
    parser.add_argument(
        "--probe-confirmation",
        action="store_true",
        help="Require vision consensus after two closed-jaw hold perturbations",
    )
    parser.add_argument("--seed", type=int, default=41723)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with InspectionSensors(args.sensor_scene) as rig:
        for i in range(args.cases):
            scenario = args.scenario or MATRIX[i % len(MATRIX)]
            row = LiveRetry(args, rig, i, scenario).run()
            results.append(row)
            outcomes = [(a["visual_decision"], a["physical_bilateral_lift"]) for a in row["attempts"]]
            print(
                f"Case {i} {scenario}: {outcomes}; retries={row['accepted_retries']}",
                flush=True,
            )
    summary = {
        "cases": len(results),
        "seed": args.seed,
        "physics_backend": "CPU MuJoCo",
        "student_device": "cpu",
        "inputs": {
            name: {"path": str(getattr(args, name)), "sha256": digest(getattr(args, name))}
            for name in ("scene", "sensor_scene", "calibration", "references", "student", "verifier")
        },
        "attempts": sum(len(r["attempts"]) for r in results),
        "physical_lift_failures": sum(not a["physical_bilateral_lift"] for r in results for a in r["attempts"]),
        "accepted_retries": sum(r["accepted_retries"] for r in results),
        "successful_physical_retries": sum(
            a["attempt_id"] == 2 and a["physical_bilateral_lift"] for r in results for a in r["attempts"]
        ),
        "false_visual_lift_actions": sum(r["false_visual_lift_actions"] for r in results),
        "false_initial_visual_lift_calls": sum(r["false_initial_visual_lift_calls"] for r in results),
        "false_recovery_actions": sum(r["false_recovery_actions"] for r in results),
        "unauthorized_retry_actions": sum(len(r["attempts"]) > 1 and not r["accepted_retries"] for r in results),
        "rows": [{k: v for k, v in r.items() if k not in {"observations", "events"}} for r in results],
        "scope": "Small targeted live-physics lift-only controls; no six-view inspection or handoff claim.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, default=serial, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"inputs", "rows"}}, indent=2))


if __name__ == "__main__":
    main()
