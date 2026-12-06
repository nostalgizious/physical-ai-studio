# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Teacher-private, measured-state progress. There is deliberately no clock cost.

The local search never moves backwards and never crosses a contact/hold milestone
on elapsed time alone. Flat reference sections require a reached, physically still
robot; inspection/release phases require consecutive real stable samples as well.
"""
from __future__ import annotations

import torch


class StateTeacherProgress:
    def __init__(self, env, *, lookahead: int = 12, dwell_decisions: int = 3):
        self.lookahead = lookahead
        self.required_dwell = dwell_decisions
        self.dwell = torch.zeros_like(env.frame)
        self.phase = env.refs.phase[env.clip, env.frame].clone()
        self.advance = torch.zeros_like(env.frame)
        self.arm_scale = env.physics.qpos.new_tensor((0.12, 0.12, 0.12, 0.15, 0.18, 0.10))
        refs = env.refs
        self.hold_phase = torch.tensor(
            [n.startswith(("view_", "release_", "handoff")) for n in refs.phase_names],
            device=env.device, dtype=torch.bool)
        self.place_phase = torch.tensor(
            [n.startswith(("place_", "support_")) for n in refs.phase_names],
            device=env.device, dtype=torch.bool)
        self.open_phase = torch.tensor(
            [n.startswith("open_release_") for n in refs.phase_names],
            device=env.device, dtype=torch.bool)
        self.lift_phase = torch.tensor([n.startswith("lift_") for n in refs.phase_names],
                                       device=env.device, dtype=torch.bool)
        # End of each contiguous phase, used only to keep commands within an
        # unfulfilled physical dwell; this is not a time/progress prior.
        end = torch.arange(refs.state_count, device=env.device).expand(refs.clip_count, -1).clone()
        for k in range(refs.state_count - 2, -1, -1):
            end[:, k] = torch.where(refs.phase[:, k] == refs.phase[:, k + 1], end[:, k + 1], end[:, k])
        self.phase_end = torch.minimum(end, refs.terminal[:, None])

    def reset(self, env, ids):
        self.dwell[ids] = 0
        self.advance[ids] = 0
        self.phase[ids] = env.refs.phase[env.clip[ids], env.frame[ids]]

    @staticmethod
    def _rotation_error(actual, reference):
        dot = (actual * reference).sum(-1).abs()
        norm = actual.norm(dim=-1) * reference.norm(dim=-1)
        return 2 * torch.acos((dot / norm.clamp_min(1e-12)).clamp(0, 1))

    def control_limit(self, env):
        """Do not command departure before the measured dwell has happened."""
        phase = env.refs.phase[env.clip, env.frame]
        waiting = self.hold_phase[phase] & (self.dwell < self.required_dwell)
        if getattr(env, "reference_control_start", None) is not None:
            waiting |= self.lift_phase[phase] & env.contacts.all(-1)
        return torch.where(waiting, self.phase_end[env.clip, env.frame], env.refs.terminal[env.clip] - 1)

    def pickup_control_start(self, env):
        """Command a small upward waypoint once the grounded target is pinched.

        The measured progress index still requires loss of floor contact before
        crediting an airborne frame. Its last grounded endpoint can produce
        virtually zero servo error under the deployable linear interpolation.
        """
        refs, clip, frame = env.refs, env.clip, env.frame
        phase = refs.phase[clip, frame]
        grounded_pinch = env.contacts.all(-1) & self.lift_phase[phase] & ~env.finished
        candidate = frame[:, None] + torch.arange(self.lookahead + 1, device=frame.device)
        end = torch.minimum(self.phase_end[clip, frame], refs.terminal[clip] - 1)
        candidate = torch.minimum(candidate, end[:, None])
        heights = refs.qpos[clip[:, None], candidate, 8]
        rise = heights >= env.physics.brick_xyz[:, 2:3] + 0.008
        first = torch.where(rise, candidate, candidate[:, -1:]).amin(dim=1)
        return torch.where(grounded_pinch, first, frame)

    def __call__(self, env, live):
        refs, physics, frame, clip = env.refs, env.physics, env.frame, env.clip
        candidates = torch.minimum(frame[:, None] + torch.arange(self.lookahead + 1, device=env.device),
                                   refs.terminal[clip, None])
        reference = refs.qpos[clip[:, None], candidates]
        actual = physics.qpos[:, None, :13]
        joints = ((actual[..., :6] - reference[..., :6]) / self.arm_scale).square().mean(-1)
        tip = (physics.tip_midpoint[:, None] - refs.tip_midpoint[clip[:, None], candidates]).norm(dim=-1)
        position = (actual[..., 6:9] - reference[..., 6:9]).norm(dim=-1)
        rotation = self._rotation_error(actual[..., 9:13], reference[..., 9:13])
        candidate_phase = refs.phase[clip[:, None], candidates]
        expected = refs.contacts[clip[:, None], candidates]
        pinched = env.contacts[:, :2].all(-1)
        supported = env.contacts[:, 2]
        held = pinched & ~supported
        released = supported & ~env.contacts[:, :2].any(-1)
        need_held = expected[..., :2].all(-1) & ~expected[..., 2]
        need_released = expected[..., 2] & ~expected[..., :2].any(-1)
        # A brick can land or a finger can let go earlier than in the example.
        # At set-down keep the pinch until support, then let the jaws open on
        # the supported object. Lift and inspection still require airborne grip.
        landed = self.place_phase[candidate_phase] & (pinched & supported)[:, None]
        opening_on_surface = self.open_phase[candidate_phase] & supported[:, None]
        contact_ok = (~need_held | held[:, None] | landed | opening_on_surface)
        contact_ok &= ~need_released | released[:, None]
        reached = ((physics.qpos[:, None, :6] - reference[..., :6]).abs().amax(-1) < 0.18)
        reached &= (tip < 0.025) & (position < 0.025) & (rotation < 0.40) & contact_ok
        still = ((physics.qvel[:, :5].abs().amax(-1) < 0.5)
                 & (physics.qvel[:, 6:9].norm(dim=-1) < 0.04)
                 & (physics.qvel[:, 9:12].norm(dim=-1) < 0.5))
        phase = refs.phase[clip, frame]
        same = phase == self.phase
        stable = reached[:, 0] & still & live
        self.dwell = torch.where(stable, torch.where(same, self.dwell + 1, torch.ones_like(self.dwell)), 0)
        self.phase.copy_(phase)
        waiting = self.hold_phase[phase] & (self.dwell < self.required_dwell)
        allowed = reached & (~waiting[:, None] | (candidate_phase == phase[:, None]))
        # A terminal sample is a real achieved stable endpoint, never a deadline.
        terminal = candidates == refs.terminal[clip, None]
        allowed &= ~terminal | (reached & still[:, None] & (self.dwell >= self.required_dwell)[:, None])
        cost = joints + (tip / 0.015).square() + (position / 0.020).square() + (rotation / 0.30).square()
        # Never jump across an unmet contact milestone to a later state that
        # happens to have a similar pose or grip. The current sample is always
        # a possible recovery target even when it is temporarily off contact.
        # Only contact milestones must be met along the intervening path. A
        # pose between measurements can already be behind the physical arm.
        allowed[:, 1:] &= contact_ok[:, 1:].long().cumprod(-1).bool()
        cost = cost.masked_fill(~allowed, float("inf"))
        # Keeping the current state is always admissible, including missed contact.
        cost[:, 0] = joints[:, 0] + (tip[:, 0] / 0.015).square() + (position[:, 0] / 0.020).square() + (rotation[:, 0] / 0.30).square()
        chosen = candidates.gather(1, cost.argmin(-1, keepdim=True)).squeeze(1)
        # Flat states cannot be distinguished by nearest-neighbour matching. Earn
        # their progress through actual stable physical samples, bounded to 80 ms.
        flat = ((reference[..., :6] - reference[:, :1, :6]).abs().amax(-1) < 0.002)
        flat &= (refs.tip_midpoint[clip[:, None], candidates] - refs.tip_midpoint[clip[:, None], frame[:, None]]).norm(dim=-1) < 0.0005
        flat &= (reference[..., 6:9] - reference[:, :1, 6:9]).norm(dim=-1) < 0.0005
        flat &= self._rotation_error(reference[..., 9:13], reference[:, :1, 9:13]) < 0.005
        flat = flat.long().cumprod(-1).bool()
        # If the closest sample is on this flat run, only earned stable progress
        # may move it. Off-path/unstable hardware must not run the phase ahead.
        chosen_flat = flat.gather(1, (chosen - frame).clamp_max(self.lookahead)[:, None]).squeeze(1)
        flat_allowed = flat & allowed & reached & still[:, None]
        flat_allowed &= candidates <= frame[:, None] + 4
        flat_choice = torch.where(flat_allowed, candidates, frame[:, None]).amax(-1)
        chosen = torch.where(chosen_flat, flat_choice, chosen)
        # A position servo can come to rest just short of its command. A pure
        # nearest-frame rule then repeats that same command indefinitely. Advance
        # one servo chunk through moving waypoints already inside the physical
        # tracking tolerance. Outside it the reference waits without a lag cost.
        # The frozen residual policy displaces the free jaws around clutter,
        # including on withdrawal. Keep the tighter window for carrying or
        # inspection. Each accepted waypoint must still pass all contact gates.
        moving_on_surface = supported & ~self.hold_phase[phase]
        tip_tolerance = torch.where(moving_on_surface, 0.018, 0.010)
        near = (tip < tip_tolerance[:, None]) & (position < 0.016) & (rotation < 0.30)
        near &= (actual[..., :6] - reference[..., :6]).abs().amax(-1) < 0.12
        near &= allowed & ~flat & (candidates <= frame[:, None] + 4)
        reached_motion = torch.where(near, candidates, frame[:, None]).amax(-1)
        chosen = torch.maximum(chosen, reached_motion)
        chosen = torch.where(live, chosen, frame)
        self.advance.copy_(chosen - frame)
        frame.copy_(chosen)
