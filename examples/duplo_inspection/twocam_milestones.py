# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Measured-state inspection milestones for the sensor-only PPO student.

Call ``step`` after physics and visibility, before an environment can autoreset.
Nothing in this objective follows a reference, phase, elapsed time or clip end.
All positive rewards are finite episode events, except two bounded, telescoping
approach potentials. In particular, staying still earns exactly zero reward.

The five certified faces are +z,+x,-x,+y,-y. The planner has six scheduled holds;
those holds are neither six independent faces nor inputs to this objective.
"""

from __future__ import annotations

import math

import torch

FACE_NAMES = ("+z", "+x", "-x", "+y", "-y")
DWELL = 3  # three consecutive measured 80 ms decisions
PINCH_DWELL = 2
LIFT_CLEARANCE_M = 0.010
COMMAND_CHANGE_COST = 0.002
WRONG_GRIP_COST = 0.05
WRONG_LIFT_COST = 1.0
DROP_COST = 2.0
# All 240 bank clips lower their actual geometric bottom within 1.97 mm
# of the floor before opening. Admit that small placement clearance while
# still requiring observed table contact and a settled open dwell afterwards.
PLACEMENT_CLEARANCE_M = 0.003
PLACEMENT_LATERAL_M = 0.012
PLACEMENT_SETTLING_MARGIN_M = 0.001
PLACEMENT_DECISIONS = 8


def _rotation(quaternion: torch.Tensor) -> torch.Tensor:
    """wxyz rotation; normalization keeps diagnostics finite for invalid states."""
    q = torch.nan_to_num(quaternion)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def _tensor(value):
    return getattr(value, "_tensor", value)


LEGACY_OBJECTIVE_VERSION = 1
ACQUISITION_OBJECTIVE_VERSION = 2
CURRENT_OBJECTIVE_VERSION = 3
POTENTIAL_TERMS = ("lateral", "depth", "closure", "lift")


class _MilestoneRewardV1:
    """Batched physical evidence, owned by a ``RigPlateEnv`` integration hook.

    Starts must be frame zero. A midclip state cannot truthfully reconstruct
    past camera coverage, a controlled release, or a prior independent grasp.
    ``reset`` explicitly rejects such starts instead of manufacturing evidence.
    Only reset reads ``start_frame``; scoring never reads a reference or clock.
    """

    def __init__(self, inner):
        self.num_envs = inner.num_envs
        self.device = inner.physics.qpos.device
        self.dtype = inner.physics.qpos.dtype
        model = inner.physics.sim.mj_model
        self._fixed_id = inner.physics.fixed_tip_geom_id
        self._moving_id = inner.physics.moving_tip_geom_id
        body_id = inner.physics.brick_body_id
        box_id = model.geom("brick_collision").id
        self.half = torch.as_tensor(model.geom_size[box_id].copy(), device=self.device, dtype=self.dtype)
        self.tip_radii = self.half.new_tensor([model.geom_size[self._fixed_id, 0], model.geom_size[self._moving_id, 0]])
        # Read the collision model, including protruding studs. A rotated box's
        # centre height alone cannot prove that its geometric bottom is airborne.
        geoms = [
            i
            for i in range(model.ngeom)
            if model.geom_bodyid[i] == body_id and (model.geom_contype[i] or model.geom_conaffinity[i])
        ]
        self._shape_pos = torch.as_tensor(model.geom_pos[geoms].copy(), device=self.device, dtype=self.dtype)
        self._shape_rot = _rotation(
            torch.as_tensor(model.geom_quat[geoms].copy(), device=self.device, dtype=self.dtype)
        )
        self._shape_size = torch.as_tensor(model.geom_size[geoms].copy(), device=self.device, dtype=self.dtype)
        self._shape_type = torch.as_tensor(model.geom_type[geoms].copy(), device=self.device)
        # MuJoCo primitive enums: sphere=2, capsule=3, cylinder=5, box=6.
        if not bool(torch.isin(self._shape_type, self._shape_type.new_tensor([2, 3, 5, 6])).all()):
            raise ValueError("Milestone collision bounds require primitive DUPLO collision geoms")
        table = model.geom("table").id
        self.support_z = float(model.geom_pos[table, 2])
        # The generic source XML's inspection_station marker is stale for this
        # rig. The calibrated TwoCamTrial task uses the yellow plate's centre.
        from twocam_scene import INSPECT_POINT, LAYOUT, PAN_AXIS, YELLOW_CENTER

        self.station = self.half.new_tensor(INSPECT_POINT)
        self.pan_xy = self.half.new_tensor(PAN_AXIS)
        self.plate_xy = self.half.new_tensor(YELLOW_CENTER)
        self.plate_radius = float(LAYOUT["plate_floor_radius"])
        ranges = torch.as_tensor(model.actuator_ctrlrange.copy(), device=self.device, dtype=self.dtype)
        self.command_scale = (ranges[:, 1] - ranges[:, 0]).clamp_min(0.1)
        n = self.num_envs
        boolean = lambda *shape: torch.zeros(n, *shape, device=self.device, dtype=torch.bool)
        number = lambda *shape: torch.zeros(n, *shape, device=self.device, dtype=self.dtype)
        integer = lambda *shape: torch.zeros(n, *shape, device=self.device, dtype=torch.long)
        self.top_seen, self.first_pinch, self.lifted = boolean(), boolean(), boolean()
        self.setdown, self.reacquired, self.handoff = boolean(), boolean(), boolean()
        self.failed, self.face_mask = boolean(), boolean(5)
        self.top_dwell, self.pinch_dwell, self.lift_dwell = integer(), integer(), integer()
        self.release_dwell, self.reacquire_dwell, self.handoff_dwell = integer(), integer(), integer()
        self.face_dwell = integer(5)
        self._face_anchor_pos, self._face_anchor_quat = number(5, 3), number(5, 4)
        self._handoff_anchor = number(3)
        self.first_axis = number(3)
        self._support_dwell = integer()
        self._support_armed, self._carry_proven, self._drop_active = boolean(), boolean(), boolean()
        self._release_pending, self._release_age = boolean(), integer()
        self._support_anchor = number(3)
        self._was_loaded, self._second_pinch = boolean(), boolean()
        self._phi, self._approach_total = number(), number(2)
        self._last_command = number(6)
        self._relative = number(3)
        self._clearance = number()
        self._table_clearance, self._last_gap = number(), number()
        self._on_plate = boolean()
        self._axis = number(3)
        self._stage = integer()
        self.reset(inner, torch.arange(n, device=self.device))

    def _bounds(self, poses):
        """Exact world AABBs for the union of primitive collision shapes."""
        rotation = _rotation(poses[..., 3:])
        axes = rotation[..., None, :, :] @ self._shape_rot
        size = self._shape_size
        box = (axes.abs() * size[..., None, :]).sum(-1)
        cylinder = size[:, 0, None] * axes[..., :2].square().sum(-1).sqrt()
        cylinder = cylinder + size[:, 1, None] * axes[..., 2].abs()
        capsule = size[:, 0, None] + size[:, 1, None] * axes[..., 2].abs()
        extent = torch.where((self._shape_type == 6)[..., None], box, cylinder)
        extent = torch.where((self._shape_type == 3)[..., None], capsule, extent)
        extent = torch.where((self._shape_type == 2)[..., None], size[:, 0, None], extent)
        center = poses[..., None, :3] + (rotation[..., None, :, :] @ self._shape_pos[..., None]).squeeze(-1)
        return (center - extent).amin(-2), (center + extent).amax(-2)

    def _geometry(self, inner):
        physics = inner.physics
        poses = torch.nan_to_num(physics.object_poses)
        target = poses[:, 0]
        rotation = _rotation(target[:, 3:])
        jaws = torch.nan_to_num(physics.jaw_xyz)
        span = jaws[:, 1] - jaws[:, 0]
        gap = span.norm(dim=-1)
        axis = span / gap[:, None].clamp_min(1e-8)
        local_axis = (rotation.transpose(-1, -2) @ axis[..., None]).squeeze(-1)
        relative = (rotation.transpose(-1, -2) @ (jaws.mean(1) - target[:, :3])[..., None]).squeeze(-1)
        matrices = torch.nan_to_num(_tensor(physics.sim.data.geom_xmat))
        jaw_rotation = matrices[:, [self._fixed_id, self._moving_id]].reshape(self.num_envs, 2, 3, 3)
        # The inward pad normals are the local X axes of the actual jaw bodies.
        # Either sign/branch of a square grasp is equally valid.
        pad_cos = (jaw_rotation[..., 0] * axis[:, None]).sum(-1).abs().amin(-1)
        side_cos, clamped_axis = local_axis[:, :2].abs().max(-1)
        width = 2 * (local_axis.abs() * self.half).sum(-1) + self.tip_radii.sum()
        lo, hi = self._bounds(poses)
        overlap = ((lo[:, 1:, :2] <= hi[:, :1, :2]) & (hi[:, 1:, :2] >= lo[:, :1, :2])).all(-1)
        below = torch.where(overlap, hi[:, 1:, 2], self.support_z).amax(-1)
        support = torch.maximum(below, below.new_full(below.shape, self.support_z))
        clearance = lo[:, 0, 2] - support
        corners_xy = torch.maximum((lo[:, 0, :2] - self.plate_xy).abs(), (hi[:, 0, :2] - self.plate_xy).abs())
        self._on_plate.copy_(corners_xy.norm(dim=-1) <= self.plate_radius)
        self._table_clearance.copy_(lo[:, 0, 2] - self.support_z)
        # Large centring margins admit the actual deeper 6 mm planner pinch and
        # natural millimetre slip without accepting a brick merely near a wrist.
        centered = (relative[:, :2].norm(dim=-1) < 0.020) & (relative[:, 2].abs() < 0.024)
        pinch_geometry = centered & (side_cos >= 0.85) & (pad_cos >= 0.60) & (gap > 0.020) & (gap < 0.060)
        self._relative.copy_(relative)
        self._clearance.copy_(clearance)
        self._axis.copy_(local_axis)
        return (
            target,
            rotation,
            relative,
            local_axis,
            gap,
            width,
            side_cos,
            pad_cos,
            clamped_axis,
            clearance,
            pinch_geometry,
        )

    def _potential(self, geometry):
        _, _, relative, _, gap, width, side_cos, pad_cos, _, _, _ = geometry
        horizontal = relative[:, :2].norm(dim=-1)
        alignment = torch.exp(-0.5 * ((1 - side_cos) / 0.18).square()) * pad_cos.clamp(0, 1)
        # Being closed beside/above a brick is not a useful descent pose.
        opening = torch.exp(-0.5 * ((width - gap).clamp_min(0) / 0.007).square())
        lateral = torch.exp(-0.5 * (horizontal / 0.035).square()) * alignment * opening
        descent_gate = (horizontal <= 0.012) & (side_cos >= 0.90) & (pad_cos >= 0.70) & (gap >= width - 0.006)
        hover_error = relative[:, 2] - 0.035
        hover_error = torch.where(descent_gate, hover_error.clamp_min(0), hover_error)
        hover = torch.exp(-0.5 * (hover_error / 0.055).square())
        descent = torch.exp(-0.5 * (horizontal / 0.010).square())
        descent *= torch.exp(-0.5 * ((relative[:, 2] + 0.004) / 0.022).square())
        # Below the target cannot win by passing through it or the table.
        above_bottom = relative[:, 2] >= -self.half[2] - 0.002
        return ((0.45 * lateral * hover + 0.55 * descent * alignment * descent_gate) * above_bottom).clamp(0, 1)

    def reset(self, inner, ids):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).reshape(-1)
        if not ids.numel():
            return
        start = getattr(inner, "start_frame", None)
        if start is not None and bool((start[ids] != 0).any()):
            raise ValueError("Physical milestone reward requires frame-0 starts; midclip histories are unknown")
        for name in (
            "top_seen",
            "first_pinch",
            "lifted",
            "setdown",
            "reacquired",
            "handoff",
            "failed",
            "face_mask",
            "top_dwell",
            "pinch_dwell",
            "lift_dwell",
            "release_dwell",
            "reacquire_dwell",
            "handoff_dwell",
            "face_dwell",
            "_face_anchor_pos",
            "_face_anchor_quat",
            "_handoff_anchor",
            "first_axis",
            "_support_dwell",
            "_support_armed",
            "_carry_proven",
            "_drop_active",
            "_was_loaded",
            "_second_pinch",
            "_approach_total",
            "_stage",
            "_release_pending",
            "_release_age",
            "_support_anchor",
        ):
            getattr(self, name)[ids] = 0
        self._last_command[ids] = inner.physics.qpos[ids, :6]
        geometry = self._geometry(inner)
        self._phi[ids] = self._potential(geometry)[ids]
        self._last_gap[ids] = geometry[4][ids]

    def _dwell(self, value, good, live):
        value.copy_(torch.where(live, torch.where(good, value + 1, 0), value).clamp_max(DWELL))

    def _approach_shaping(
        self, geometry, *, live, safe, harmful, event_pinch, event_lift, event_setdown, event_reacquire
    ):
        # Keep the original objective and critic feature layout for old checkpoints.
        phi = self._potential(geometry)
        first_approach = ~self.first_pinch | event_pinch
        second_approach = self.setdown & (~self.reacquired | event_reacquire) & ~event_setdown
        phi = torch.where(event_pinch | event_reacquire, torch.ones_like(phi), phi)
        approach_active = (first_approach | second_approach) & safe
        shaping = torch.where(approach_active, phi - self._phi, 0)
        shaping = torch.where(harmful, shaping.clamp_max(0), shaping)
        self._approach_total[:, 0] += shaping * first_approach
        self._approach_total[:, 1] += shaping * second_approach
        self._phi.copy_(torch.where(live, phi, self._phi))
        return phi, shaping

    def _harm_costs(self, wrong_grip, wrong_lift, drop, safe):
        return (WRONG_GRIP_COST * wrong_grip + WRONG_LIFT_COST * wrong_lift) * safe, DROP_COST * drop

    def _placement_shaping_anchor(self, geometry, begin_release, drop):
        pass

    @torch.no_grad()
    def step(self, inner, *, visible_faces, live, wrong_grip, wrong_lift, command):
        n = self.num_envs
        if visible_faces.shape != (n, 5) or command.shape != (n, 6):
            raise ValueError("Milestones require visible_faces [N,5] and actual final joint command [N,6]")
        live = live.bool() & ~self.handoff & ~self.failed
        visible_faces = visible_faces.bool()
        geometry = self._geometry(inner)
        target, rotation, _, axis, gap, width, _, _, clamp_axis, clearance, pinch_geometry = geometry
        finite = torch.isfinite(inner.physics.qpos).all(-1) & torch.isfinite(inner.physics.qvel).all(-1)
        finite &= torch.isfinite(command).all(-1)
        norm = inner.physics.object_poses[:, 0, 3:].norm(dim=-1)
        fatal = (
            ~finite
            | ((norm - 1).abs() > 0.05)
            | (target[:, 2] < self.support_z - 0.04)
            | (target[:, 2] > self.support_z + 0.65)
            | ((target[:, :2] - self.pan_xy).norm(dim=-1) > 0.65)
        ) & live
        self.failed |= fatal
        safe = live & ~fatal
        harmful = wrong_grip.bool() | wrong_lift.bool()
        eligible = safe & ~harmful
        contacts = inner.contacts.bool()
        supported = contacts[:, 2]
        loaded = contacts[:, :2].all(-1) & pinch_geometry
        released = ~contacts[:, :2].any(-1)
        velocity = torch.nan_to_num(inner.physics.qvel)
        stable = (velocity[:, 6:9].norm(dim=-1) <= 0.04) & (velocity[:, 9:12].norm(dim=-1) <= 0.5)
        stable &= velocity[:, :5].abs().amax(-1) <= 0.25
        airborne = loaded & ~supported & (clearance >= LIFT_CLEARANCE_M)

        top_good = visible_faces[:, 0] & supported & released & stable & (gap >= width + 0.004)
        top_good &= (~self.first_pinch | getattr(self, "_allow_late_top", False)) & eligible
        self._dwell(self.top_dwell, top_good, live)
        event_top = (self.top_dwell >= DWELL) & ~self.top_seen & eligible
        self.top_seen |= event_top
        self.face_mask[:, 0] |= event_top

        top_ready = self.top_seen | (not getattr(self, "_require_top", True))
        self._dwell(self.pinch_dwell, loaded & top_ready & eligible, live)
        event_pinch = (self.pinch_dwell >= PINCH_DWELL) & ~self.first_pinch & eligible
        self.first_pinch |= event_pinch
        self.first_axis.copy_(torch.where(event_pinch[:, None], axis, self.first_axis))
        self._dwell(self.lift_dwell, airborne & self.first_pinch & eligible, live)
        event_lift = (self.lift_dwell >= DWELL) & ~self.lifted & eligible
        self.lifted |= event_lift
        self._carry_proven |= airborne & self.first_pinch & eligible

        # First lower a stable, loaded brick onto, or within 3 mm of, the actual
        # yellow floor. Then observe an opening, prompt support and settled open
        # dwell. Tiny placement clearance is common in the measured bank; a
        # high release followed by the same final resting image earns nothing.
        # Floor contact is measured directly. A neighbouring upright brick can
        # overlap the rotated target's bounding box laterally without supporting
        # it. Use the conservative bystander bound only for a floating release.
        touching_floor = supported & (self._table_clearance >= -0.006)
        clear_above_floor = (self._table_clearance >= -0.003) & (clearance >= -0.003)
        near_floor = self._on_plate & (self._table_clearance <= PLACEMENT_CLEARANCE_M)
        near_floor &= touching_floor | clear_above_floor
        support_good = near_floor & loaded & stable & self._carry_proven & eligible
        self._dwell(self._support_dwell, support_good, live)
        newly_armed = (self._support_dwell >= 2) & ~self._support_armed & eligible
        self._support_anchor.copy_(torch.where(newly_armed[:, None], target[:, :3], self._support_anchor))
        self._support_armed |= newly_armed
        lateral_error = (target[:, :2] - self._support_anchor[:, :2]).norm(dim=-1)
        lateral_ok = lateral_error <= PLACEMENT_LATERAL_M
        gap_change = gap - self._last_gap
        opening = (gap_change >= 0.0001) & (gap_change <= 0.020)
        if getattr(self, "objective_version", LEGACY_OBJECTIVE_VERSION) == 3:
            settled_lateral_ok = lateral_ok
            # A brick tipping on the plate can briefly project wider than
            # the separated jaws while they are still opening. Final dwell
            # requires the full jaw clearance and original placement radius.
            settling = self._release_pending & touching_floor & near_floor & released
            settling &= (opening | (gap >= width + 0.004)) & (lateral_error <= PLACEMENT_LATERAL_M + PLACEMENT_SETTLING_MARGIN_M)
            lateral_ok = lateral_ok | settling
        self._support_armed &= ~(live & (~near_floor | ~lateral_ok | harmful))
        lost_grip = self._was_loaded & ~contacts[:, :2].all(-1) & self._carry_proven
        # A jaw can unload one decision after opening has disturbed a stable
        # brick. The armed pose remains valid while it stays over its support.
        begin_release = lost_grip & self._support_armed & opening & eligible
        self._release_pending |= begin_release
        self._release_age.copy_(torch.where(begin_release, 0, self._release_age))
        self._release_age.copy_(torch.where(live & self._release_pending, self._release_age + 1, self._release_age))
        controlled = self._release_pending & self._support_armed & (self._release_age <= PLACEMENT_DECISIONS)
        expired = self._release_pending & ~controlled
        drop = ((lost_grip & ~controlled) | expired) & ~self._drop_active & self._carry_proven & safe
        self._drop_active.copy_(torch.where(live & loaded, False, self._drop_active | drop))
        self._carry_proven &= ~drop
        self._support_armed &= ~drop
        self._release_pending &= ~drop
        self._placement_shaping_anchor(geometry, begin_release, drop)

        side_count = self.face_mask[:, 1:].sum(-1)
        release_good = supported & released & stable & (gap >= width + 0.004) & controlled & eligible
        if getattr(self, "objective_version", LEGACY_OBJECTIVE_VERSION) == 3:
            release_good &= settled_lateral_ok
        self._dwell(self.release_dwell, release_good, live)
        physical_placement = (self.release_dwell >= DWELL) & controlled & eligible
        event_setdown = physical_placement & self.lifted & (side_count >= 2) & ~self.setdown
        self.setdown |= event_setdown
        # A careful but premature placement is not an uncontrolled drop. It
        # earns no task event, and the policy can inspect and place again.
        self._carry_proven &= ~physical_placement
        self._release_pending &= ~physical_placement

        different_grip = (axis * self.first_axis).sum(-1).abs() <= math.cos(math.radians(45))
        self._second_pinch |= self.setdown & loaded & different_grip & eligible
        reacquire_good = airborne & self._second_pinch & different_grip & self.setdown & eligible
        self._dwell(self.reacquire_dwell, reacquire_good, live)
        event_reacquire = (self.reacquire_dwell >= DWELL) & ~self.reacquired & eligible
        self.reacquired |= event_reacquire

        # Credit one newly observed side per physical dwell. The first grasp
        # exposes the two sides orthogonal to its clamped local axis; a distinct
        # supported release/regrasp is necessary for the remaining pair.
        face_axis = torch.tensor([2, 0, 0, 1, 1], device=self.device)
        exposed = face_axis[None] != clamp_axis[:, None]
        view_allowed = self.lifted & ((~self.setdown & (side_count < 2)) | self.reacquired)
        face_good = visible_faces & exposed & ~self.face_mask
        face_good &= (airborne & stable & view_allowed & eligible)[:, None]
        face_good[:, 0] = False
        starting = (self.face_dwell == 0) & face_good
        self._face_anchor_pos.copy_(torch.where(starting[..., None], target[:, None, :3], self._face_anchor_pos))
        self._face_anchor_quat.copy_(torch.where(starting[..., None], target[:, None, 3:], self._face_anchor_quat))
        movement = (self._face_anchor_pos - target[:, None, :3]).norm(dim=-1)
        cosine = (self._face_anchor_quat * target[:, None, 3:]).sum(-1).abs()
        continuous = (movement <= 0.004) & (cosine >= math.cos(math.radians(10) / 2))
        self.face_dwell.copy_(
            torch.where(
                live[:, None], torch.where(face_good & continuous, self.face_dwell + 1, 0), self.face_dwell
            ).clamp_max(DWELL)
        )
        candidates = (self.face_dwell >= DWELL) & face_good
        chosen = candidates.long().argmax(-1)
        event_faces = torch.nn.functional.one_hot(chosen, 5).bool() & candidates.any(-1)[:, None]
        self.face_mask |= event_faces
        self.face_dwell[event_faces.any(-1)] = 0

        covered = self.face_mask.all(-1)
        station_error = (target[:, :3] - self.station).norm(dim=-1)
        handoff_good = (
            self.reacquired
            & self.setdown
            & covered
            & airborne
            & stable
            & (station_error <= 0.030)
            & (rotation[:, 2, 2] >= math.cos(math.radians(20)))
        ) & eligible
        new_handoff_window = handoff_good & (self.handoff_dwell == 0)
        self._handoff_anchor.copy_(torch.where(new_handoff_window[:, None], target[:, :3], self._handoff_anchor))
        handoff_good &= (target[:, :3] - self._handoff_anchor).norm(dim=-1) <= 0.004
        self._dwell(self.handoff_dwell, handoff_good, live)
        event_handoff = (self.handoff_dwell >= DWELL) & ~self.handoff & eligible
        self.handoff |= event_handoff

        # Gamma is deliberately absent: stationary holding and arbitrary idle
        # insertion cannot mint return. Each approach sums to <= 1 from reset
        # to its first confirmed pinch/reacquisition, including all corrections.
        phi, shaping = self._approach_shaping(
            geometry, live=live, safe=safe, harmful=harmful, event_pinch=event_pinch,
            event_lift=event_lift, event_setdown=event_setdown, event_reacquire=event_reacquire,
        )
        change = (torch.nan_to_num(command) - self._last_command) / self.command_scale
        action_cost = COMMAND_CHANGE_COST * change.square().sum(-1).clamp_max(1) * safe
        self._last_command.copy_(torch.where(live[:, None], torch.nan_to_num(command), self._last_command))
        harm_cost, drop_cost = self._harm_costs(wrong_grip, wrong_lift, drop, safe)
        events = (
            getattr(self, "_top_reward", 0.1) * event_top
            + 0.5 * event_pinch
            + 4 * event_lift
            + event_faces.sum(-1)
            + 2 * event_setdown
            + 4 * event_reacquire
            + 10 * event_handoff
        )
        reward = events + shaping - action_cost - harm_cost - drop_cost - 3 * fatal
        self._was_loaded.copy_(torch.where(live, contacts[:, :2].all(-1), self._was_loaded))
        self._last_gap.copy_(torch.where(live, gap, self._last_gap))
        count = self.face_mask[:, 1:].sum(-1)
        self._stage.copy_(
            torch.where(
                self.handoff,
                8,
                torch.where(
                    self.reacquired,
                    torch.where(covered, 7, 6),
                    torch.where(
                        self.setdown,
                        5,
                        torch.where(
                            self.lifted,
                            torch.where(count >= 2, 4, 3),
                            torch.where(self.first_pinch, 2, self.top_seen.long()),
                        ),
                    ),
                ),
            )
        )
        metrics = {
            "milestone_stage": self._stage.clone(),
            "milestone_top_seen": self.top_seen.clone(),
            "milestone_first_pinch": self.first_pinch.clone(),
            "milestone_lifted": self.lifted.clone(),
            "milestone_face_mask": self.face_mask.clone(),
            "milestone_coverage_count": self.face_mask.sum(-1),
            "milestone_setdown": self.setdown.clone(),
            "milestone_reacquired": self.reacquired.clone(),
            "milestone_handoff": self.handoff.clone(),
            "milestone_complete": self.handoff.clone(),
            "milestone_failure": self.failed.clone(),
            "milestone_event_top": event_top,
            "milestone_event_pinch": event_pinch,
            "milestone_event_lift": event_lift,
            "milestone_event_face": event_faces,
            "milestone_event_setdown": event_setdown,
            "milestone_event_reacquire": event_reacquire,
            "milestone_event_handoff": event_handoff,
            "milestone_event_drop": drop,
            "milestone_event_reward": events,
            "milestone_shaping": shaping,
            "milestone_action_cost": action_cost,
            "milestone_harm_cost": harm_cost,
            "milestone_drop_cost": drop_cost,
            "milestone_bottom_clearance_m": clearance.clone(),
            "milestone_approach_potential": phi,
            "milestone_table_clearance_m": self._table_clearance.clone(),
            "milestone_approach_total": self._approach_total.clone(),
            "milestone_station_error_m": station_error,
            "milestone_reward": reward,
        }
        return reward, event_handoff, fatal, metrics

    def critic_features(self):
        """Private Markov evidence for the value function, never actor sensors."""
        flags = torch.stack(
            (
                self.top_seen,
                self.first_pinch,
                self.lifted,
                self.setdown,
                self.reacquired,
                self.handoff,
                self.failed,
                self._support_armed,
                self._carry_proven,
                self._drop_active,
                self._was_loaded,
                self._second_pinch,
                self._release_pending,
            ),
            -1,
        )
        dwell = torch.stack(
            (
                self.top_dwell,
                self.pinch_dwell,
                self.lift_dwell,
                self.release_dwell,
                self.reacquire_dwell,
                self.handoff_dwell,
                self._support_dwell,
            ),
            -1,
        )
        return torch.cat(
            (
                flags.float(),
                self.face_mask.float(),
                dwell / DWELL,
                self.face_dwell / DWELL,
                self.first_axis,
                self._axis,
                self._relative * 25,
                self._clearance[:, None] * 10,
                self._phi[:, None],
                self._last_command / self.command_scale,
                self._stage[:, None] / 8,
                self._face_anchor_pos.flatten(1) * 10,
                self._face_anchor_quat.flatten(1),
                self._handoff_anchor * 10,
                self._support_anchor * 10,
                self._release_age[:, None] / PLACEMENT_DECISIONS,
                self._last_gap[:, None] * 10,
            ),
            -1,
        )


class MilestoneReward(_MilestoneRewardV1):
    """Versioned physical objective; old checkpoints default to their exact v1.

    Version 2 removes passive top-view pay, keeps top evidence mandatory for
    completion, and scores continuous acquisition through the confirmed lift.
    Its four potential terms telescope, so correcting an error or inserting a
    delay cannot mint reward. An optional ``terminal`` mask cancels transient
    acquisition credit at a time cap; confirmed milestones remain earned.
    Version 3 additionally permits a 1 mm lateral settling excursion during an
    already pending, floor-supported open release. Its final dwell still uses
    the original 12 mm radius and the same physical support and height checks.
    """

    def __init__(self, inner, *, objective_version=LEGACY_OBJECTIVE_VERSION):
        if objective_version not in (LEGACY_OBJECTIVE_VERSION, ACQUISITION_OBJECTIVE_VERSION, CURRENT_OBJECTIVE_VERSION):
            raise ValueError(f"Unknown milestone objective version: {objective_version}")
        self.objective_version = int(objective_version)
        self._require_top = self.objective_version == LEGACY_OBJECTIVE_VERSION
        self._allow_late_top = self.objective_version >= ACQUISITION_OBJECTIVE_VERSION
        self._top_reward = 0.1 if self._require_top else 0.0
        super().__init__(inner)

    def _geometry(self, inner):
        self._current_contacts = inner.contacts.bool()
        return super()._geometry(inner)

    def _potential_terms(self, geometry):
        _, _, relative, _, gap, width, side_cos, pad_cos, _, clearance, pinch_geometry = geometry
        horizontal = relative[:, :2].norm(dim=-1)
        # Rational distance scores retain a gradient outside the narrow final
        # grasp region. There is no hover optimum or binary descent permission.
        xy = 1 / (1 + (horizontal / 0.035).square())
        depth_error = relative[:, 2] + 0.004
        broad_height = 1 / (1 + (depth_error / 0.100).square())
        depth = 1 / (1 + (depth_error / 0.035).square())
        alignment = side_cos.clamp(0, 1).square() * pad_cos.clamp(0, 1).square()
        opening = torch.exp(-0.5 * ((width - gap).clamp_min(0) / 0.007).square())
        closing = (1 - (gap - width).clamp_min(0) / 0.035).clamp(0, 1)
        # Overclosing above/next to a brick never substitutes for reaching it;
        # below-bottom motion loses all terms continuously over a few mm.
        above_bottom = torch.exp(-0.5 * ((-self.half[2] - 0.002 - relative[:, 2]).clamp_min(0) / 0.004).square())
        ready = alignment * opening * above_bottom
        loaded = self._current_contacts[:, :2].all(-1) & pinch_geometry
        lift = (clearance / LIFT_CLEARANCE_M).clamp(0, 1) * loaded * ~self._current_contacts[:, 2]
        return torch.stack(
            (
                0.25 * ready * xy * broad_height,
                0.30 * ready * xy.square() * depth,
                0.25 * ready * xy.square() * depth.square() * closing,
                0.20 * lift,
            ),
            -1,
        )

    def _potential(self, geometry):
        if self.objective_version == LEGACY_OBJECTIVE_VERSION:
            return super()._potential(geometry)
        return self._potential_terms(geometry).sum(-1)

    def reset(self, inner, ids):
        super().reset(inner, ids)
        if self.objective_version == LEGACY_OBJECTIVE_VERSION:
            return
        if not hasattr(self, "_phi_terms"):
            self._phi_terms = self._phi.new_zeros(self.num_envs, 4)
            self._pending_terms = self._phi.new_zeros(self.num_envs, 2, 4)
            self._harm_seen = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.bool)
            self._harm_total = self._phi.new_zeros(self.num_envs)
            self._drop_total_cost = self._phi.new_zeros(self.num_envs)
            self._finalized = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            self._release_terms = self._phi.new_zeros(self.num_envs, 4)
            self._release_terms_valid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).reshape(-1)
        self._phi_terms[ids] = self._potential_terms(self._geometry(inner))[ids]
        self._pending_terms[ids] = 0
        self._harm_seen[ids] = False
        self._harm_total[ids] = 0
        self._drop_total_cost[ids] = 0
        self._finalized[ids] = False
        self._release_terms[ids] = 0
        self._release_terms_valid[ids] = False

    def _placement_shaping_anchor(self, geometry, begin_release, drop):
        if self.objective_version == LEGACY_OBJECTIVE_VERSION:
            return
        starting = begin_release & ~self.setdown
        self._release_terms.copy_(torch.where(starting[:, None], self._potential_terms(geometry), self._release_terms))
        self._release_terms_valid |= starting
        self._release_terms_valid &= ~drop

    def _approach_shaping(self, geometry, **state):
        if self.objective_version == LEGACY_OBJECTIVE_VERSION:
            return super()._approach_shaping(geometry, **state)
        live, safe, harmful = (state[key] for key in ("live", "safe", "harmful"))
        event_lift, event_reacquire = (state[key] for key in ("event_lift", "event_reacquire"))
        terms = self._potential_terms(geometry)
        # Harm removes the credited state rather than clipping only positive
        # changes. Enter/exit chatter therefore telescopes too; it cannot create
        # unlimited shaping losses or bank progress while holding a bystander.
        terms = torch.where(harmful[:, None], 0, terms)
        complete = event_lift | event_reacquire
        terms = torch.where(complete[:, None], terms.new_tensor([0.25, 0.30, 0.25, 0.20]), terms)
        first = ~self.lifted | event_lift
        second = self.setdown & (~self.reacquired | event_reacquire)
        active = torch.stack((first, second), -1) & safe[:, None]
        # The release starts at a measured physical transition, independently
        # of when its supported dwell certifies setdown. Anchoring there avoids
        # changing the second approach's budget by merely waiting while opening.
        previous = torch.where(state["event_setdown"][:, None], self._release_terms, self._phi_terms)
        changes = torch.where(active.any(-1)[:, None], terms - previous, 0)
        self._last_shaping_terms = changes
        stage_changes = changes[:, None] * active[..., None]
        self._pending_terms += stage_changes
        self._approach_total += stage_changes.sum(-1)
        self._pending_terms[:, 0] *= ~event_lift[:, None]
        self._pending_terms[:, 1] *= ~event_reacquire[:, None]
        self._phi_terms.copy_(torch.where(live[:, None], terms, self._phi_terms))
        phi = terms.sum(-1)
        self._phi.copy_(torch.where(live, phi, self._phi))
        return phi, changes.sum(-1)

    def _harm_costs(self, wrong_grip, wrong_lift, drop, safe):
        if self.objective_version == LEGACY_OBJECTIVE_VERSION:
            return super()._harm_costs(wrong_grip, wrong_lift, drop, safe)
        pressure = torch.stack((wrong_grip.bool(), wrong_lift.bool()), -1) & safe[:, None]
        self._last_harm_events = pressure & ~self._harm_seen
        self._harm_seen |= pressure
        cost = (self._last_harm_events * pressure.new_tensor([WRONG_GRIP_COST, WRONG_LIFT_COST], dtype=self.dtype)).sum(-1)
        self._harm_total += cost
        # Repeated physical losses stay visible as events and prevent completion,
        # but cannot bury recoverable task return beneath a per-tick penalty.
        drop_cost = torch.minimum(DROP_COST * drop, (DROP_COST - self._drop_total_cost).clamp_min(0))
        self._drop_total_cost += drop_cost
        return cost, drop_cost

    @torch.no_grad()
    def step(self, inner, *, visible_faces, live, wrong_grip, wrong_lift, command, terminal=None):
        if self.objective_version == LEGACY_OBJECTIVE_VERSION:
            return super().step(
                inner, visible_faces=visible_faces, live=live, wrong_grip=wrong_grip,
                wrong_lift=wrong_lift, command=command,
            )
        live = live.bool() & ~self._finalized
        reward, complete, failure, metrics = super().step(
            inner, visible_faces=visible_faces, live=live, wrong_grip=wrong_grip,
            wrong_lift=wrong_lift, command=command,
        )
        terminal = torch.zeros_like(live) if terminal is None else torch.as_tensor(terminal, device=self.device).bool()
        if terminal.shape != live.shape:
            raise ValueError("terminal must have shape [N]")
        ending = (terminal | failure | complete) & live
        rollback_terms = self._pending_terms * ending[:, None, None]
        rollback = rollback_terms.sum(dim=(-2, -1))
        self._pending_terms -= rollback_terms
        self._approach_total -= rollback_terms.sum(-1)
        reward -= rollback
        metrics["milestone_shaping"] -= rollback
        self._last_shaping_terms -= rollback_terms.sum(-2)
        self._finalized |= ending
        metrics.update(
            milestone_objective_version=torch.full_like(self._stage, self.objective_version),
            milestone_wrong_grip_pressure=wrong_grip.bool() & live,
            milestone_wrong_lift_pressure=wrong_lift.bool() & live,
            milestone_event_wrong_grip=self._last_harm_events[:, 0].clone(),
            milestone_event_wrong_lift=self._last_harm_events[:, 1].clone(),
            milestone_harm_total=self._harm_total.clone(),
            milestone_drop_total_cost=self._drop_total_cost.clone(),
            milestone_terminal_rollback_cost=rollback,
            milestone_unconfirmed_progress=self._pending_terms.sum(dim=(-2, -1)),
            milestone_second_approach_start_potential=self._release_terms.sum(-1),
            milestone_approach_total=self._approach_total.clone(),
            milestone_reward=reward,
        )
        for i, name in enumerate(POTENTIAL_TERMS):
            metrics[f"milestone_potential_{name}"] = self._phi_terms[:, i].clone()
            metrics[f"milestone_shaping_{name}"] = self._last_shaping_terms[:, i].clone()
        return reward, complete, failure, metrics

    def critic_features(self):
        legacy = super().critic_features()
        if self.objective_version == LEGACY_OBJECTIVE_VERSION:
            return legacy
        return torch.cat(
            (
                legacy,
                self._phi_terms,
                self._pending_terms.flatten(1),
                self._harm_seen.float(),
                self._harm_total[:, None],
                self._drop_total_cost[:, None],
                self._approach_total,
                self._finalized[:, None].float(),
                self._release_terms,
                self._release_terms_valid[:, None].float(),
            ),
            -1,
        )
