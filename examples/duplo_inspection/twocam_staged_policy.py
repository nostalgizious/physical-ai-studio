# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Sensor-only staged SO-101 controller. Targets are six absolute joint angles in radians.

Start a command stream with the public observations at handoff. Each call to
send supplies the next synchronized encoder and RGB observations after an 80 ms
decision. The supplied MuJoCo model provides static arm kinematics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import mujoco
import torch

from trajectory import Trial
from twocam_planner import GRASP_DEPTH, TwoCamTrial
from twocam_scene import YELLOW_CENTER
from twocam_support_gate import support_features

LATER_PHASES = ("view_place_alignment", "support_0", "release_0", "table_settle_0", "approach_1", "descend_1",
                "settle_grasp_1", "lift_1", "view_g1_+", "view_g1_-", "handoff")


class PickupKinematics(TwoCamTrial):
    """Static calibrated arm kinematics. The only configuration input is six encoders."""

    def __init__(self, model):
        Trial.__init__(self, model)
        self.opening, self.pinch = 0.56, 0.16
        self.jaw_target, self.jaw_signed = np.array([0.0, 1.0, 0.0]), False

    def _tip_geometry(self, q, opening):
        self.kin_data.qpos[self.qadr[:5]] = q
        self.kin_data.qpos[self.qadr[5]] = opening
        mujoco.mj_kinematics(self.model, self.kin_data)
        return self.kin_data.geom_xpos[self.fixed_id].copy(), self.kin_data.geom_xpos[self.moving_id].copy()

    def midpoint(self, measured_q):
        fixed, moving = self._tip_geometry(measured_q[:5], measured_q[5])
        return (fixed + moving) * 0.5

    def lowered_placement(self, goal, depth_mm):
        if depth_mm == 0:
            return goal
        center = self.midpoint(goal) - np.array([0.0, 0.0, depth_mm * .001])
        return self.oriented_ik(center, self.gripper_pitch(goal), float(goal[4]), opening=float(goal[5]),
                                seed=goal, position_tolerance=.002)

    def centered_opening(self, closed, opening):
        """Move both fingertip pads away from the brick as the single moving jaw opens."""
        return self.oriented_ik(self.midpoint(closed), self.gripper_pitch(closed), float(closed[4]),
                                opening=float(opening), seed=closed, position_tolerance=.002)

    def pickup(self, measured_q, xy, yaw, extra_depth=0.):
        depth = GRASP_DEPTH + extra_depth
        center = np.r_[xy, 0.0096 + 0.002 - depth]
        self._ik_cache = measured_q[:5].copy()
        self.jaw_target = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        try:
            above, _ = self.highest_ik(center, 0.075 + depth, self.pinch)
            down = self.ik(center, self.pinch)
            closed = down.copy()
            lift, _ = self.highest_ik(center, 0.095 + depth, self.pinch)
        except ValueError:
            return [measured_q.copy() for _ in range(4)], False
        above[-1] = down[-1] = self.opening
        return [above, down, closed, lift], True


class StagedInspection:
    def __init__(self, model, localizer, view_goals, yaw_model=None, grasp_residual=None):
        self.kinematics = PickupKinematics(model)
        self.localizer = localizer.eval()
        self.yaw_model = yaw_model
        self.grasp_residual = grasp_residual
        goals = np.load(view_goals, allow_pickle=False)
        if goals.shape != (2, 2, 6) or not np.isfinite(goals).all():
            raise ValueError("Expected two finite six-joint view targets per wrist branch")
        self.goals = goals

    @torch.no_grad()
    def grasp_estimate(self, encoders, heightmap):
        q = encoders.detach().cpu().numpy()
        xy = encoders.new_tensor(np.stack([self.kinematics.midpoint(row)[:2] for row in q]))
        offset = self.localizer(heightmap, xy - encoders.new_tensor(YELLOW_CENTER))
        target = xy + offset
        axes = xy.new_zeros(len(xy), 2)
        axes[:, 0] = 1
        if self.yaw_model is not None:
            axes = self.yaw_model(heightmap, target - encoders.new_tensor(YELLOW_CENTER))
        return xy, target, axes

    @staticmethod
    def residual_features(encoders, heightmap, estimate):
        # Sensor-derived lateral correction, handoff location, jaw orientation, and coarse camera evidence.
        tip, target, axes = estimate
        image = torch.nn.functional.avg_pool2d(heightmap.float() / 255., 16).flatten(1)
        return torch.cat((encoders, (target - tip) * 100, (target - encoders.new_tensor(YELLOW_CENTER)) * 20,
                          axes, image), dim=-1)

    @torch.no_grad()
    def acquisition_goals(self, encoders, heightmap, *, estimate=None, residual=None):
        if estimate is None:
            estimate = self.grasp_estimate(encoders, heightmap)
        _, target, axes = estimate
        yaw = torch.atan2(axes[:, 1], axes[:, 0]) * .25
        if residual is None and self.grasp_residual is not None:
            residual = self.grasp_residual(self.residual_features(encoders, heightmap, estimate))
        adjust = encoders.new_zeros(len(encoders), 4) if residual is None else residual.clamp(-1, 1)
        target = target + adjust[:, :2] * .008
        yaw = yaw + adjust[:, 2] * .30
        depth = adjust[:, 3] * .003
        results = [self.kinematics.pickup(row, point, angle, extra) for row, point, angle, extra in
                   zip(encoders.cpu().numpy(), target.cpu().numpy(), yaw.cpu().numpy(), depth.cpu().numpy(), strict=True)]
        return encoders.new_tensor(np.stack([points for points, _ in results])), [ok for _, ok in results]

    def presentation_goals(self, encoders):
        targets = encoders.new_tensor(self.goals)[(encoders[:, 4] >= 0).long()]
        return targets

    def commands(self, sensors, *, through="full", placement_goals=None, support_gate=None, depths_mm=(0., 3., 6.),
                 centered_release=True):
        """Yield servo endpoints, accepting fresh public observations via generator.send()."""
        if through not in ("hold", "views", "support", "full"):
            raise ValueError("Unknown inspection stopping point")
        if through == "full" and support_gate is None:
            raise ValueError("A calibrated support detector is required for release")
        if not depths_mm or depths_mm[0] != 0 or list(depths_mm) != sorted(set(depths_mm)):
            raise ValueError("Supply increasing placement depths starting at zero")
        if not np.isfinite(depths_mm).all() or max(depths_mm) > 10:
            raise ValueError("Placement depths exceed the fitted workspace")
        later = None
        if through in ("support", "full"):
            later = np.load(placement_goals, allow_pickle=False)
            if later.shape != (2, len(LATER_PHASES), 6) or not np.isfinite(later).all():
                raise ValueError("Invalid fitted placement goals")
        encoders = sensors["proprio"][:, :6]
        points, self.reachable = self.acquisition_goals(encoders, sensors["heightmap"])
        can_move = torch.as_tensor(self.reachable, device=encoders.device)
        self.release_requested = torch.zeros_like(can_move)
        previous = encoders.clone()

        def drive(name, goal, move, dwell, placement=None, check_support=False):
            nonlocal sensors, previous
            segment = Segment(name, goal, move, dwell)
            evidence = torch.ones_like(can_move)
            for i, target in enumerate(segment_commands(previous, segment), start=1):
                sensors = yield ServoDecision(name, target, i == move + dwell, placement)
                if check_support and support_gate is not None and i > move + dwell - 3:
                    evidence &= support_gate(support_features(sensors)) & near_placement(sensors, placement)
            previous = goal
            return evidence & can_move if check_support and support_gate is not None else torch.zeros_like(can_move)

        for name, idx, move, dwell in (("approach", 0, 15, 0), ("descend", 1, 15, 0),
                                      ("pinch", 2, 10, 5), ("lift", 3, 18, 5)):
            yield from drive(name, points[:, idx], move, dwell)
        encoders = sensors["proprio"][:, :6]
        branch = (encoders[:, 4] >= 0).long()
        view = self.presentation_goals(encoders)
        for i in range(2):
            goal = view[:, i] if through != "hold" else points[:, 3]
            yield from drive(f"side_{i+1}", torch.where(can_move[:, None], goal, points[:, 3]), 23, 10)
        yield from drive("hold", previous, 0, 38)
        if later is None:
            return
        goals = encoders.new_tensor(later)[branch]
        parked = torch.where(can_move[:, None], goals[:, 1], points[:, 3])
        yield from drive("alignment", torch.where(can_move[:, None], goals[:, 0], points[:, 3]), 27, 8, parked)
        latched = torch.zeros_like(can_move)
        for depth in depths_mm:
            poses = [self.kinematics.lowered_placement(row[1], depth) for row in later]
            next_goal = encoders.new_tensor(np.stack(poses))[branch]
            parked = torch.where((can_move & ~latched)[:, None], next_goal, parked)
            ready = yield from drive(f"support_{depth:g}mm", parked, 24 if depth == 0 else 8, 12, parked, True)
            latched |= ready
        if through == "support":
            return
        # Recheck current evidence before opening, including worlds latched at a shallower depth.
        open_jaws = parked.clone()
        open_jaws[:, 5] = torch.where(ready, goals[:, 2, 5], parked[:, 5])
        if centered_release:
            # One jaw is attached to the forearm. Moving the arm while opening can
            # give both pads clearance without dragging the supported brick.
            for i in torch.where(ready)[0].tolist():
                closed = parked[i].detach().cpu().numpy()
                try:
                    opened = self.kinematics.centered_opening(closed, open_jaws[i, 5])
                except ValueError:
                    ready[i] = False
                    open_jaws[i] = parked[i]
                else:
                    open_jaws[i] = encoders.new_tensor(opened)
        self.release_requested = ready
        yield from drive("release", open_jaws, 6 if centered_release else 10, 12 if centered_release else 8)
        for name, idx, move, dwell in (("withdraw", 3, 18, 5), ("approach_second", 4, 15, 0),
                                      ("descend_second", 5, 15, 0), ("close_second", 6, 10, 5),
                                      ("lift_second", 7, 18, 6), ("third_side", 8, 23, 10),
                                      ("fourth_side", 9, 23, 10), ("handoff", 10, 21, 15)):
            yield from drive(name, torch.where(ready[:, None], goals[:, idx], parked), move, dwell)


@dataclass
class Segment:
    name: str
    goal: torch.Tensor
    move: int
    dwell: int


@dataclass
class ServoDecision:
    stage: str
    target: torch.Tensor
    last_in_stage: bool
    placement_goal: torch.Tensor | None


def near_placement(sensors, goal):
    encoders = sensors["proprio"]
    near = (encoders[:, :5] - goal[:, :5]).abs().amax(-1) < .05
    return near & (encoders[:, 6:11].abs().amax(-1) < .075)


def segment_commands(start, segment):
    for step in range(1, segment.move + 1):
        t = step / segment.move
        blend = t**3 * (10 + t * (-15 + 6 * t))
        yield torch.lerp(start, segment.goal, blend)
    for _ in range(segment.dwell):
        yield segment.goal
