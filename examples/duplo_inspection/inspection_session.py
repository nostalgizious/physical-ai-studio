# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Drive an inspection student with timestamped camera packets and robot encoders."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from inspection_images import PHASE_FACES
from inspection_sensors import encode, quality
from student_distill import build_robot_observation, infer_action, load_actor


@dataclass(frozen=True)
class CommandProgram:
    """A nominal joint program and phases. All poses are actuator commands in radians."""

    clip: str
    controls: np.ndarray
    phases: np.ndarray

    @classmethod
    def from_approach(
        cls, bank: Path, joints: np.ndarray, family: str = "upright", measured_xy_m: np.ndarray | None = None
    ) -> CommandProgram:
        """Match a training program to the two-view table estimate or measured arm approach."""
        with np.load(bank, allow_pickle=False) as data:
            identifiers = data["clip_ids"]
            families = data["start_family"] if "start_family" in data else np.full(len(identifiers), "upright")
            choices = np.flatnonzero((data["split"] == "train") & (families == family))
            if not len(choices):
                raise ValueError(f"No training program for requested start family {family!r}")
            incoming = np.asarray(joints, dtype=float)
            if incoming.shape != (6,) or not np.isfinite(incoming).all():
                raise ValueError("Expected six finite measured joint positions in radians")
            # Wrist and jaw depend on the VLA's incoming grip. The first four
            # joints locate the arm's approach within the calibrated tabletop window.
            calibration = data["qpos"][choices, 0]
            if measured_xy_m is None:
                dist = np.linalg.norm((calibration[:, :4] - incoming[:4]) * [3.0, 1.0, 1.0, 0.5], axis=1)
            else:
                measured_xy_m = np.asarray(measured_xy_m)
                if measured_xy_m.shape != (2,) or not np.isfinite(measured_xy_m).all():
                    raise ValueError("Expected a finite tabletop estimate in the base XY frame")
                dist = np.linalg.norm(calibration[:, 6:8] - measured_xy_m, axis=1)
            i = choices[np.argmin(dist)]
            length = int(data["lengths"][i])
            phase = data["phase"]
            return cls(
                str(identifiers[i]),
                data["controls"][i, : length - 1].copy(),
                (phase[i, :length] if phase.ndim == 2 else phase[:length]).copy(),
            )


class InspectionSession:
    """Produce six-joint actuator targets at 200 Hz from camera and robot measurements.

    One tick returns all servo targets for a 12.5 Hz policy decision. A live
    adapter applies them at the recorded 5 ms cadence. The final tick keeps
    sending the last target until the VLA takes ownership. Its gripper stays held.
    """

    def __init__(self, actor, program: CommandProgram, config: dict, cadence: int, incoming_joints: np.ndarray) -> None:
        self.actor, self.program = actor, program
        self.frames_per_action = int(config["frames_per_action"])
        self.period = self.frames_per_action * 0.02
        self.camera_period = cadence * self.period
        self.slew = float(config["residual_slew"])
        self.limits = np.asarray(config["residual_limits_rad"], dtype=np.float32)
        self.frame = 0
        self.residual = np.zeros(6, dtype=np.float32)
        self.last_target = np.asarray(incoming_joints, dtype=np.float32).copy()
        self.latest_capture: float | None = None
        self.last_usable: float | None = None
        self.last_tick: float | None = None
        self.feature = None
        self.paused = True
        self.needs_recovery = False
        self.good_frames = 0

    @classmethod
    def load(
        cls,
        student: Path,
        bank: Path,
        joints: np.ndarray,
        family: str = "upright",
        measured_xy_m: np.ndarray | None = None,
    ) -> InspectionSession:
        """Load a self-contained sensor student and select a train-bank reference from the measured approach."""
        actor, saved = load_actor(student, "cpu")
        if hashlib.sha256(bank.read_bytes()).hexdigest() != saved["bank_sha256"]:
            raise ValueError("Student and command bank identities differ")
        return cls(
            actor,
            CommandProgram.from_approach(bank, joints, family, measured_xy_m),
            saved["servo_config"],
            saved["sensor_every"],
            joints,
        )

    def observe(self, packet: dict[str, np.ndarray], captured_at: float) -> bool:
        """Store a fresh usable sensor packet and keep its capture timestamp for dropout detection."""
        if not np.isfinite(captured_at) or (self.latest_capture is not None and captured_at <= self.latest_capture):
            raise ValueError("Camera timestamps must be finite and increasing")
        if self.latest_capture is not None and captured_at - self.latest_capture > self.camera_period * 1.6:
            self.good_frames = 0
        self.latest_capture = captured_at
        usable = bool(quality(packet)["usable"])
        if usable:
            self.feature = encode(packet)
            self.last_usable = captured_at
        self.good_frames = self.good_frames + 1 if usable else 0
        return usable

    def tick(
        self,
        now: float,
        joints: np.ndarray,
        velocities: np.ndarray,
        captured_faces: set[str],
        lift_evidence: str,
        *,
        hover_confirmed: bool = False,
    ) -> tuple[np.ndarray, str]:
        """Advance one decision when images are fresh, or physically hold the last joint targets."""
        if not np.isfinite(now) or (self.last_tick is not None and now <= self.last_tick):
            raise ValueError("Controller timestamps must be finite and increasing")
        if self.latest_capture is not None and now + 1e-6 < self.latest_capture:
            raise ValueError("Camera packet was captured after the controller timestamp")
        self.last_tick = now

        def hold() -> np.ndarray:
            return np.repeat(self.last_target[None], 4 * self.frames_per_action, axis=0)

        if self.needs_recovery:
            return hold(), "request_grasp_recovery"
        if self.last_usable is None or now - self.last_usable > 2 * self.camera_period + 1e-6:
            self.paused = True
        if self.paused:
            if self.good_frames < 2 or self.last_usable is None or now - self.last_usable > self.camera_period:
                return hold(), "hold_for_cameras"
            self.paused = False
        if self.frame >= len(self.program.controls):
            ready = hover_confirmed and set(PHASE_FACES.values()).issubset(captured_faces)
            return hold(), "holding_for_vla" if ready else "await_hover_confirmation"
        phase = self.program.phases[self.frame]
        end = min(self.frame + self.frames_per_action, len(self.program.controls))
        if (
            phase.startswith("lift_")
            and not self.program.phases[end].startswith("lift_")
            and lift_evidence != "grasp_confirmed"
        ):
            self.needs_recovery = lift_evidence == "failed_grasp"
            return hold(), "request_grasp_recovery" if self.needs_recovery else "await_lift_confirmation"
        if phase in PHASE_FACES and self.program.phases[end] != phase and PHASE_FACES[phase] not in captured_faces:
            return hold(), "retake_inspection_view"
        flags = np.array([phase.startswith(k) for k in ("view_", "release_", "handoff")], dtype=np.float32)
        state = build_robot_observation(
            joints,
            velocities,
            self.residual,
            self.program.controls[self.frame, 0],
            flags,
            np.array([self.frame / len(self.program.controls)]),
            np.array([self.frame * 0.02]),
            np.array([now - self.last_usable]),
        )
        target = np.clip(infer_action(self.actor, self.feature, state), -1, 1)
        self.residual += np.clip(target - self.residual, -self.slew, self.slew)
        targets = self.program.controls[self.frame : end].reshape(-1, 6) + self.residual * self.limits
        self.frame = end
        self.last_target = targets[-1].copy()
        return targets, "inspection_active"
