# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Contact-executed, fixed-camera SO-101 inspection and table regrasp plans."""

# ruff: file-ignore[implicit-namespace-package]
from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import least_squares
from trajectory import BRICK_HALF, STATION, Trial

_MIN_LIFT_HEIGHT = 0.055
_MIN_GRASPS = 3
_MIN_RELEASES = 2
_MIN_SUPPORTED_RELEASE = 0.24
_MAX_STATION_ERROR = 0.03
_MAX_HANDOFF_ORIENTATION = 20.0
_MAX_HANDOFF_DRIFT = 0.004


class MultiViewTrial(Trial):
    """A measured 200 Hz control rollout with 50 Hz observations.

    The only initialization change is the robot's open pregrasp joint pose. The
    free brick is never assigned a state after construction. All later movement,
    table placements, releases and acquired grasps result from actuator targets.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        """Initialize the robot directly above the scene's unmodified brick."""
        super().__init__(model)
        self.opening = 0.56
        self.pinch = 0.16
        center = self.pose().copy()
        center[2] = BRICK_HALF[2] + 0.002
        pregrasp = self.hover_ik(center, self.opening)
        pregrasp[-1] = self.opening
        self.command = pregrasp.copy()
        self.data.qpos[self.qadr] = pregrasp
        self.data.qvel[:] = 0
        self.data.ctrl[self.aids] = pregrasp
        mujoco.mj_forward(self.model, self.data)
        self.initial_qpos = self.data.qpos.tolist()
        self.initial_qvel = self.data.qvel.tolist()
        self.grasp_events: list[dict] = []

    def hover_ik(self, center: np.ndarray, opening: float) -> np.ndarray:
        """Open pregrasp pose 7.5 cm above the grasp ``center`` (subclasses may lower it)."""
        return self.ik(center + np.array([0, 0, 0.075]), opening)

    def oriented_ik(
        self,
        center: np.ndarray,
        pitch: float,
        roll: float,
        opening: float | None = None,
        seed: np.ndarray | None = None,
        position_tolerance: float = 0.005,
    ) -> np.ndarray:
        """Fit a jaw midpoint and radial finger pitch with prescribed wrist roll.

        Returns:
            Six actuator positions in radians, including the gripper opening.

        Raises:
            ValueError: The midpoint position exceeds the requested tolerance.
        """
        opening = self.pinch if opening is None else opening
        lo = self.model.jnt_range[self.jids[:4], 0] + 0.025
        hi = self.model.jnt_range[self.jids[:4], 1] - 0.025
        # Maintain the above-table elbow branch through all interpolated moves.
        lo[2] = max(lo[2], 0.20)
        hi[1] = min(hi[1], -0.025)
        start = np.clip(self.command[:4] if seed is None else seed[:4], lo, hi)
        center = np.asarray(center)

        def residual(q: np.ndarray) -> np.ndarray:
            fixed, moving = self._tip_geometry(np.r_[q, roll], opening)
            matrix = self.kin_data.body("gripper").xmat.reshape(3, 3)
            radial = np.array([np.cos(q[0]), -np.sin(q[0]), 0.0])
            actual_pitch = np.arctan2(-np.dot(matrix[:, 2], radial), matrix[2, 2])
            return np.r_[60 * ((fixed + moving) / 2 - center), 1.5 * (actual_pitch - pitch)]

        result = least_squares(residual, start, bounds=(lo, hi), max_nfev=120, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        fixed, moving = self._tip_geometry(np.r_[result.x, roll], opening)
        error = np.linalg.norm((fixed + moving) / 2 - center)
        if error > position_tolerance:
            message = f"Oriented IK position error {error:.4f} m for {center}, pitch={pitch}, roll={roll}"
            raise ValueError(message)
        return np.r_[result.x, roll, opening]

    def acquire(self, index: int, clearance: float = 0.095) -> bool:
        """Approach a settled, table-supported brick and acquire a side pinch.

        Returns:
            Whether the measured brick clears the table by the lift threshold.
        """
        center = self.pose().copy()
        center[2] += 0.002
        above = self.ik(center + np.array([0, 0, 0.075]), self.pinch)
        above[-1] = self.opening
        self.advance(above, 1.20, f"approach_{index}")
        down = self.ik(center, self.pinch)
        down[-1] = self.opening
        self.advance(down, 1.20, f"descend_{index}")
        closed = down.copy()
        closed[-1] = self.pinch
        self.advance(closed, 0.80, f"pinch_{index}")
        self.advance(closed, 0.40, f"settle_grasp_{index}")
        lifted = self.ik(center + np.array([0, 0, clearance]), self.pinch)
        self.advance(lifted, 1.40, f"lift_{index}")
        contacts = self.frames[-1]["contacts"]
        success = bool(
            self.pose()[2] > _MIN_LIFT_HEIGHT
            and contacts["fixed_jaw"] > 0
            and contacts["moving_jaw"] > 0
            and contacts["table"] == 0,
        )
        span = self.data.geom(self.moving_id).xpos - self.data.geom(self.fixed_id).xpos
        axis = self.data.body(self.brick_bid).xmat.reshape(3, 3).T @ (span / np.linalg.norm(span))
        self.grasp_events.append({
            "index": index,
            "lifted": success,
            "time": float(self.data.time),
            "brick_local_jaw_axis": axis.tolist(),
        })
        return success

    def view(self, name: str, pitch: float, roll: float, center: np.ndarray = STATION) -> None:
        """Move the held brick to a view and hold for 0.60 seconds."""
        target = self.oriented_ik(np.asarray(center), pitch, roll)
        self.advance(target, 1.20, f"orient_{name}")
        self.advance(target, 0.60, f"view_{name}")

    def place_and_release(self) -> None:
        """Quarter-turn the held brick, place an edge, and let it settle freely.

        The supported tilt settles upright with its original X axis along -Y.
        The next side pinch therefore acquires the other pair of brick faces.
        """
        self.view("place_alignment", 0.6, 0.0)
        place = self.oriented_ik(np.array([0.225, 0.0, 0.016]), 0.6, 0.0)
        self.advance(place, 1.80, "place_0")
        self.advance(place, 0.40, "support_0")
        opened = place.copy()
        opened[-1] = 0.60
        self.advance(opened, 0.80, "open_release_0")
        self.advance(opened, 0.60, "release_0")
        withdraw = self.oriented_ik(np.array([0.23, 0.0, 0.09]), 0.6, 0.0)
        withdraw[-1] = 0.60
        self.advance(withdraw, 1.40, "withdraw_0")
        self.advance(withdraw, 0.40, "table_settle_0")

    def reseat_for_handoff(self) -> None:
        """Reseat the brick upright before the final measured acquisition.

        This second supported release preserves the yaw established by the
        first reorientation. Lifting the opened fingers clears the fixed tip
        before the zero-contact release plateau begins.
        """
        alignment = self.oriented_ik(np.array([0.235, 0.0, 0.09]), 0.45, 1.58)
        self.advance(alignment, 1.20, "align_reseat_1")
        place = self.oriented_ik(np.array([0.235, 0.0, 0.012]), 0.45, 1.58)
        self.advance(place, 1.60, "place_1")
        self.advance(place, 0.40, "support_1")
        opened = place.copy()
        opened[-1] = 0.60
        self.advance(opened, 0.80, "open_release_1")
        clear = self.oriented_ik(np.array([0.235, 0.0, 0.04]), 0.45, 1.58)
        clear[-1] = 0.60
        self.advance(clear, 0.60, "clear_release_1")
        self.advance(clear, 0.60, "release_1")
        alignment[-1] = 0.60
        self.advance(alignment, 1.30, "withdraw_1")
        self.advance(alignment, 0.40, "table_settle_1")

    def run(self) -> dict:
        """Execute the fixed inspection, supported regrasp, and final hover.

        Returns:
            Measured physical execution metrics; camera coverage is evaluated
            separately by ``face_visibility.FaceVisibility``.
        """
        self.advance(self.command, 0.40, "pregrasp")
        self.acquire(0)
        # Every view uses the same fixed inspection camera. Different midpoint
        # locations allow the five-axis arm to expose both vertical normals.
        self.view("top", 0.3, 0.4, np.array([0.25, 0.03, 0.10]))
        self.view("underside", 1.5, -2.6, np.array([0.20, -0.03, 0.15]))
        self.view("positive_x", 1.5, 0.7, np.array([0.22, -0.03, 0.125]))
        self.view("negative_x", 0.3, -2.6, np.array([0.235, 0.0, 0.10]))
        self.place_and_release()
        self.acquire(1)
        self.view("positive_y_regrasp", 1.5, 0.7, np.array([0.22, -0.03, 0.125]))
        self.view("negative_y_regrasp", 0.3, -2.6, np.array([0.235, 0.0, 0.10]))
        self.reseat_for_handoff()
        self.acquire(2)
        handoff = self.oriented_ik(STATION, 0.45, 1.58)
        self.advance(handoff, 1.40, "move_to_handoff")
        self.advance(handoff, 1.00, "handoff")
        return self.metrics()

    def metrics(self) -> dict:
        """Summarize actual contact, release, lift, and final pose measurements.

        Returns:
            Physical success metrics and the declared handoff orientation.
        """
        hold = [frame for frame in self.frames if frame["phase"] == "handoff"]
        final = self.frames[-1]
        held = [frame["contacts"]["fixed_jaw"] > 0 and frame["contacts"]["moving_jaw"] > 0 for frame in hold]
        drift = float(np.linalg.norm(np.asarray(hold[-1]["brick_pos"]) - hold[0]["brick_pos"])) if hold else None
        # Declared target: studs up; brick +X toward robot right (world -Y).
        desired = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(final["brick_quat"]))
        relative = desired.T @ rotation.reshape(3, 3)
        orientation_error = float(np.rad2deg(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
        release_phases = sorted({frame["phase"] for frame in self.frames if frame["phase"].startswith("release_")})
        release_durations = {}
        for phase in release_phases:
            supported_frames = sum(
                frame["contacts"]["table"] > 0
                and frame["contacts"]["fixed_jaw"] == 0
                and frame["contacts"]["moving_jaw"] == 0
                for frame in self.frames
                if frame["phase"] == phase
            )
            release_durations[phase] = float(supported_frames * 4 * self.model.opt.timestep)
        supported_releases = sum(duration >= _MIN_SUPPORTED_RELEASE for duration in release_durations.values())
        station_error = float(np.linalg.norm(np.asarray(final["brick_pos"]) - STATION))
        acquired = sum(event["lifted"] for event in self.grasp_events)
        physical_success = bool(
            acquired >= _MIN_GRASPS
            and supported_releases >= _MIN_RELEASES
            and station_error <= _MAX_STATION_ERROR
            and orientation_error <= _MAX_HANDOFF_ORIENTATION
            and held
            and all(held)
            and drift is not None
            and drift <= _MAX_HANDOFF_DRIFT,
        )
        return {
            "success": physical_success,
            "acquired_grasps": acquired,
            "grasp_events": self.grasp_events,
            "supported_release_s": sum(release_durations.values()),
            "supported_release_durations_s": release_durations,
            "supported_release_count": supported_releases,
            "final_station_error_m": station_error,
            "handoff_two_jaw_fraction": sum(held) / len(held) if held else 0.0,
            "handoff_drift_m": drift,
            "handoff_target_quat_wxyz": [2**-0.5, 0.0, 0.0, -(2**-0.5)],
            "handoff_orientation_error_deg": orientation_error,
            "duration_s": float(self.data.time),
        }
