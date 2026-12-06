# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run the team's six-brick plate teacher (``duplo_plate_v1``) on the two-camera rig.

The teacher takes its plate geometry from ``plate_scene`` module constants (the
150 mm plate at (0.235, 0)). This launcher points them at the rig's yellow plate
(``twocam_scene.LAYOUT``) before ``plate_env`` binds them; the team's files are
not modified. Everything after that is ``mjlab.tasks.duplo_grasp.plate_run``.

Clutter lives only in the teacher: at every reset ``plate_scene.sample_layout``
packs five more bricks around the reference target (0-5 of them within 8 mm of its
footprint, some on their side or upside down). The references stay clutter-free
(``twocam_data.py``), so PPO has to discover the clearing push itself.

    cd physical-ai-studio
    PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl \\
      /home/ferdinand/Coding/MjlabWM/.venv/bin/python examples/duplo_inspection/twocam_rig_plate.py \\
      train --scene artifacts/duplo_inspection/twocam/plate_scene.xml \\
      --references artifacts/duplo_inspection/twocam/ppo_smoke/references.npz \\
      --output artifacts/duplo_inspection/twocam/ppo_smoke/teacher

``--rig-v2`` swaps in ``RigPlateEnv`` (see ``make_rig_env``): bystander closest-point
observations, potential-based clearing, harm penalty, residual anchoring. Its
checkpoints have a wider observation and only load with the same flag.

``--friction-scale LO HI`` swaps in ``RigPhysics`` (see ``make_rig_physics``): at
every reset each of the six free bricks gets its own sliding/torsional/rolling
friction, the scene value times U(LO, HI), per world. MuJoCo combines a contact's
friction as the max of its two geoms, and the bricks (1.8) out-rub the jaws (1.0),
plate floor (1.2) and rim (1.0), so this sets every brick-jaw, brick-plate and
brick-brick contact. The values are logged to ``OUTPUT/rig_extras.json``.

``--parent-references`` works with twocam banks too: ``twocam_data.py --parent``
packs a new bank after an old one, and the team's prefix check is swapped for
``verify_bank_extension`` below (twocam banks carry no ``start_family``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from twocam_scene import LAYOUT, YELLOW_CENTER

# --rig-v2 teacher (RigPlateEnv). Module constants, not PlateCfg fields: the team's
# checkpoint loader compares PlateCfg, so new knobs must stay out of it.
BYSTANDER_LO = (-0.0159, -0.0159, -0.0096)  # brick box incl. studs, local frame
BYSTANDER_HI = (0.0159, 0.0159, 0.0140)
CLEAR_GAIN = 2.5  # potential-based clearing of the next on-plate target spot
CLEAR_SIGMA_M = 0.03
LOW_Z_M = 0.045  # bystanders above this are not "on the plate"
HARM_PENALTY = 0.04  # per decision with a wrong grip or an airborne bystander pinch
ACTION_COST = 0.003  # residual magnitude and slew costs (x4 once the target was gripped)
SLEW_COST = 0.005
HELD_COST_SCALE = 4.0


def patched_plate_scene():
    """The team's ``plate_scene`` module with the rig's yellow plate geometry."""
    import plate_scene as team

    team.PLATE_CENTER = np.array(YELLOW_CENTER, dtype=float)
    team.PLATE_RADIUS = LAYOUT["plate_radius"]
    team.FLAT_RADIUS = LAYOUT["plate_floor_radius"]
    # 24 rim segments (the team's plate has 16).
    team.SAFE_RADIUS = team.FLAT_RADIUS * np.cos(np.pi / 24) - team.FOOTPRINT_MARGIN
    return team


def _quat_matrix(quat):
    """wxyz quaternions [..., 4] to rotation matrices [..., 3, 3] (torch)."""
    import torch

    w, x, y, z = quat.unbind(-1)
    rows = (
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    )
    return torch.stack(rows, -1).reshape(*quat.shape[:-1], 3, 3)


def make_rig_env():
    """``PlateEnv`` with bystander-aware observations and a clearing objective.

    * observation: per bystander, the vector from the jaw midpoint to the closest
      point of its box (studs included), world frame, x25 like the other positions
    * reward (added to the object-tracking reward): potential-based clearing,
      ``CLEAR_GAIN * (gamma * phi' - phi)`` with ``phi = -max_b exp(-d_b^2 / 2 s^2)``
      over low bystanders, ``d_b`` = distance to the reference target's next
      on-plate spot (pickup, then the set-down/regrasp spot), only while the jaws
      hold nothing; a penalty for wrong grips and airborne bystander pinches; a
      residual magnitude and slew cost (stronger once the target was gripped)
    * action anchor: while the reference holds the brick the gripper residual may
      not open past the reference opening
    """
    import torch
    from mjlab.tasks.duplo_grasp.plate_env import PlateEnv
    from tensordict import TensorDict

    class RigPlateEnv(PlateEnv):
        def __init__(self, physics, refs, seed, **kwargs):
            device = physics.device
            self._box_lo = torch.tensor(BYSTANDER_LO, device=device)
            self._box_hi = torch.tensor(BYSTANDER_HI, device=device)
            qpos = refs.qpos.cpu().numpy()
            on_plate = qpos[..., 8] < 0.03
            zone = np.zeros(qpos.shape[:2] + (2,), dtype=np.float32)
            valid = np.zeros(qpos.shape[:2], dtype=bool)
            for clip in range(qpos.shape[0]):
                upcoming = None
                for frame in range(qpos.shape[1] - 1, -1, -1):
                    if on_plate[clip, frame]:
                        upcoming = qpos[clip, frame, 6:8]
                    if upcoming is not None:
                        zone[clip, frame], valid[clip, frame] = upcoming, True
            self._zone = torch.as_tensor(zone, device=device)
            self._zone_valid = torch.as_tensor(valid, device=device)
            super().__init__(physics, refs, seed, **kwargs)

        def bystander_vectors(self):
            poses = self.physics.object_poses[:, 1:]
            rotation = _quat_matrix(poses[..., 3:])
            tip = self.physics.tip_midpoint[:, None]
            local = ((tip - poses[..., :3])[..., None, :] @ rotation).squeeze(-2)
            closest = torch.maximum(torch.minimum(local, self._box_hi), self._box_lo)
            return poses[..., :3] + (rotation @ closest[..., None]).squeeze(-1) - tip

        def get_observations(self):
            base = super().get_observations()
            extra = (self.bystander_vectors().reshape(self.num_envs, -1) * 25).clamp(-10, 10)
            return TensorDict(
                {"actor": torch.cat((base["actor"], extra), -1), "critic": torch.cat((base["critic"], extra), -1)},
                batch_size=[self.num_envs],
            )

        def _anchor(self, actions):
            expected = self.refs.contacts[self.clip, self.frame]
            want_held = expected[:, :2].all(-1) & ~expected[:, 2]
            actions = actions.clone()
            actions[:, 5] = torch.where(want_held, actions[:, 5].clamp(max=0.0), actions[:, 5])
            return actions

        def controls_for_actions(self, actions):
            return super().controls_for_actions(self._anchor(actions))

        def _potential(self, zone, valid):
            poses = self.physics.object_poses[:, 1:]
            distance = (poses[..., :2] - zone[:, None]).norm(dim=-1)
            occupancy = torch.exp(-0.5 * (distance / CLEAR_SIGMA_M).square()) * (poses[..., 2] < LOW_Z_M)
            return -occupancy.amax(-1) * valid

        def step(self, actions):
            return super().step(self._anchor(actions))

        def _execute(self, controls, previous, *, direct=False):
            if getattr(self, "physical_objective", None) is not None:
                return super()._execute(controls, previous, direct=direct)
            # Score the same physical transition for residual and direct servo inputs.
            zone = self._zone[self.clip, self.frame]
            valid = self._zone_valid[self.clip, self.frame].float()
            empty = ~(self.contacts[:, :2].any(-1))
            gate = valid.bool() & empty & ~self.finished
            phi_before = self._potential(zone, valid)
            gripped, applied = self.target_grasp_seen.clone(), self.applied.clone()
            obs, reward, done, extras = super()._execute(controls, previous, direct=direct)
            metrics = extras["task_metrics"]
            # Ended worlds were already reset inside step: no post-state for them.
            phi_after = self._potential(zone, valid)
            clearing = CLEAR_GAIN * (self.settings.gamma * phi_after - phi_before) * (gate & ~done)
            harm = (metrics["wrong_grip"] | metrics["bystander_airborne_pinch"]).float()
            cost = ACTION_COST * applied.square().sum(-1) + SLEW_COST * (applied - previous).square().sum(-1)
            cost *= torch.where(gripped, HELD_COST_SCALE, 1.0)
            reward = reward + clearing - HARM_PENALTY * harm - cost
            metrics["clearing_reward"] = clearing
            metrics["rig_action_cost"] = cost
            return obs, reward, done, extras

    return RigPlateEnv


def make_rig_physics(lo: float, hi: float, seed: int):
    """``PlatePhysics`` with per-world, per-brick friction resampled at every reset."""
    import torch
    from mjlab.tasks.duplo_grasp.plate_physics import PlatePhysics

    if not 0 < lo <= hi:
        raise ValueError("--friction-scale needs 0 < LO <= HI")

    class RigPhysics(PlatePhysics):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sim.expand_model_fields(("geom_friction",))
            model = self.sim.mj_model
            geoms, owner = [], []
            for brick in range(6):
                body = model.body("duplo_brick" if brick == 0 else f"duplo_brick_{brick}").id
                ids = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]
                geoms += ids
                owner += [brick] * len(ids)
            self._friction_geoms = torch.tensor(geoms, device=self.device)
            self._friction_owner = torch.tensor(owner, device=self.device)
            self._friction_nominal = torch.as_tensor(
                model.geom_friction[geoms], device=self.device, dtype=torch.float32
            )
            self._friction_rng = torch.Generator(device=self.device).manual_seed(seed)
            self.brick_friction_scale = torch.ones(self.num_envs, 6, device=self.device)

        def reset(self, ids, qpos, qvel, mass_scale, *, initial_ctrl=None):
            ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).reshape(-1)
            if ids.numel():
                scale = lo + (hi - lo) * torch.rand(
                    ids.numel(), 6, device=self.device, generator=self._friction_rng
                )
                self.brick_friction_scale[ids] = scale
                values = self._friction_nominal[None] * scale[:, self._friction_owner, None]
                self.sim.model.geom_friction[ids[:, None], self._friction_geoms[None]] = values
            super().reset(ids, qpos, qvel, mass_scale, initial_ctrl=initial_ctrl)

    return RigPhysics


def _pop_flag(name: str, nargs: int) -> list[str] | None:
    if name not in sys.argv:
        return None
    i = sys.argv.index(name)
    values = sys.argv[i + 1 : i + 1 + nargs]
    del sys.argv[i : i + 1 + nargs]
    return values


def verify_bank_extension(original, augmented) -> str:
    """``plate_run.verify_bank_extension`` for banks without ``start_family``.

    Same rule: the old bank must be an unchanged prefix of the new one (clips,
    metadata, samples up to the old horizon); returns the old bank's digest.
    """
    import hashlib

    with np.load(original, allow_pickle=False) as old, np.load(augmented, allow_pickle=False) as new:
        count = len(old["clip_ids"])
        if len(new["clip_ids"]) <= count:
            raise ValueError("Expected an additive reference bank")
        for key in ("physics_timestep_s", "substeps"):
            if not np.array_equal(old[key], new[key]):
                raise ValueError(f"Reference cadence differs at {key}")
        for key in ("clip_ids", "split", "lengths", "certified", "start_family"):
            if key not in old.files and key not in new.files:
                continue
            if key not in old.files or not np.array_equal(old[key], new[key][:count]):
                raise ValueError(f"Original reference metadata changed at {key}")
        for key in ("qpos", "qvel", "phase", "contacts", "tip_midpoint", "controls"):
            before, after = old[key], new[key]
            if not np.array_equal(before, after[:count, : before.shape[1]]):
                raise ValueError(f"Original reference samples changed at {key}")
    return hashlib.sha256(Path(original).read_bytes()).hexdigest()


def main() -> None:
    import json

    team = patched_plate_scene()
    from mjlab.tasks.duplo_grasp import plate_env, plate_run

    plate_env.PLATE_CENTER = team.PLATE_CENTER
    plate_env.PLATE_RADIUS = team.PLATE_RADIUS
    plate_run.verify_bank_extension = verify_bank_extension
    extras: dict = {"rig_v2": "--rig-v2" in sys.argv, "brick_friction_scale": None}
    if "--rig-v2" in sys.argv:
        sys.argv.remove("--rig-v2")
        plate_run.PlateEnv = make_rig_env()
    friction = _pop_flag("--friction-scale", 2)
    if friction is not None:
        lo, hi = map(float, friction)
        seed = int(_pop_flag("--seed", 1)[0]) if "--seed" in sys.argv else 731
        sys.argv += ["--seed", str(seed)]  # plate_run still gets the same seed
        plate_run.PlatePhysics = make_rig_physics(lo, hi, seed + 17)
        extras["brick_friction_scale"] = [lo, hi]
    output = _pop_flag("--output", 1)
    if output is not None:
        sys.argv += ["--output", output[0]]
        Path(output[0]).mkdir(parents=True, exist_ok=True)
        (Path(output[0]) / "rig_extras.json").write_text(json.dumps(extras, indent=1) + "\n")
    plate_run.main()


if __name__ == "__main__":
    main()
