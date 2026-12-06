# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Camera-guided first-grasp comparison for the reference-free inspection student."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import least_squares


class CameraAcquisition:
    """Align, close and verify a lift using observed target position and arm encoders."""

    def __init__(self, model):
        self.model = model
        self.fk = mujoco.MjData(model)
        self.tips = [model.geom(name).id for name in ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")]
        self.state = "acquire"
        self.goal = None
        self.last = None
        self.stationary = 0
        self.unverified = 0
        self.verified = 0

    def solve(self, center, close, seed):
        # Match the midpoint at the predicted *closed* aperture. The moving
        # jaw sweeps laterally when closing, so the open midpoint is biased.
        low, high = self.model.jnt_range[:5].T.copy()
        low[2], high[1] = max(low[2], 0.25), min(high[1], -0.05)
        preferred = np.array([0, -0.5, 0.95, 0.8, 1.55])

        def residual(joints):
            self.fk.qpos[:5], self.fk.qpos[5] = joints, close
            mujoco.mj_kinematics(self.model, self.fk)
            tips = self.fk.geom_xpos[self.tips]
            axis = tips[1] - tips[0]
            axis /= max(np.linalg.norm(axis), 1e-8)
            return np.r_[30 * (tips.mean(0) - center), 2 * axis[2], 0.65 * axis[0], 0.09 * (joints - preferred)]

        fit = least_squares(residual, np.clip(seed, low, high), bounds=(low, high), max_nfev=60)
        if np.linalg.norm(residual(fit.x)[:3]) / 30 > 0.004:
            raise ValueError("Visually selected pickup lies outside the calibrated approach workspace")
        return np.r_[fit.x, close]

    def start(self, target, hover, joints):
        center = target.xyz.copy()
        center[:2] = 0.90 * center[:2] + 0.10 * hover[:2]
        top = target.xyz[2] + target.extent[2] / 2
        center[2] = np.clip((top - 0.002) / 2, 0.0096, 0.016) + 0.0015
        close = 0.025 if target.extent[1] < 0.025 else 0.15
        above = self.solve(np.r_[center[:2], hover[2]], close, joints[:5])
        down = self.solve(center, close, above[:5])
        lifted = self.solve(center + [0, 0, 0.095], close, down[:5])
        self.goals = {"align": above.copy(), "descend": down.copy(), "pinch": down, "lift": lifted}
        self.goals["align"][-1] = self.goals["descend"][-1] = max(0.56, joints[-1])
        self.state, self.last = "align", joints.copy()

    def command(self, joints, velocity, extractor, original_hover, learned, *, fresh):
        """Return an absolute chunk; the actor takes over once the target is visibly airborne."""
        target = extractor.target
        if self.state == "inspect":
            return learned
        if self.state == "acquire":
            if target is None:
                return np.broadcast_to(joints, learned.shape).copy()
            try:
                self.start(target, original_hover, joints)
            except ValueError:
                self.state, self.last = "reacquire_hover", joints.copy()
        if self.state in {"retry_grasp", "reacquire_hover"}:
            return np.broadcast_to(self.last, learned.shape).copy()
        goal = self.goals[self.state]
        arm_ready = np.max(np.abs(goal[:5] - joints[:5])) < 0.030
        if self.state == "align" and arm_ready:
            self.state = "descend"
        elif self.state == "descend" and arm_ready:
            self.state = "pinch"
        elif self.state == "pinch":
            closed = joints[5] < 0.39 and np.max(np.abs(velocity)) < 0.26
            self.stationary = self.stationary + 1 if closed else 0
            if self.stationary >= 4:
                self.state = "lift"
        elif self.state == "lift" and arm_ready:
            mid = extractor.jaw_midpoint(joints)
            matched = (
                target is not None
                and extractor.lost == 0
                and target.xyz[2] > 0.055
                and np.linalg.norm(target.xyz - mid) < 0.042
            )
            if fresh:
                self.verified = self.verified + 1 if matched else 0
                self.unverified = 0 if matched else self.unverified + 1
            if self.verified >= 3:
                self.state = "inspect"
                self.last = goal.copy()
                return np.broadcast_to(self.last, learned.shape).copy()
            if self.unverified >= 4:
                self.state = "retry_grasp"
                return np.broadcast_to(self.last, learned.shape).copy()
        goal = self.goals[self.state]
        limits = np.array([0.060, 0.050, 0.050, 0.055, 0.090, 0.075])
        delta = goal - self.last
        end = self.last + delta / max(1, np.max(np.abs(delta) / limits))
        blend = np.linspace(1 / len(learned), 1, len(learned))[:, None]
        chunk = self.last + blend * (end - self.last)
        self.last = end
        return chunk
