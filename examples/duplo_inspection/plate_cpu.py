# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Native six-body MuJoCo backend for camera rollouts alongside GPU PPO training."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from plate_audit import MeasuredContacts


class PlateCpuPhysics:
    """Independent per-world models allow the target mass and inertia to vary by rollout."""

    def __init__(self, scene: Path, num_envs: int):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        if (self.model.nq, self.model.nv, self.model.nu) != (48, 42, 6):
            raise ValueError("Expected six free bricks and six arm actuators")
        self.sim = SimpleNamespace(mj_model=self.model)
        self.device, self.num_envs = "cpu", num_envs
        self.fixed_tip_geom_id = self.model.geom("fixed_jaw_sph_tip1").id
        self.moving_tip_geom_id = self.model.geom("moving_jaw_sph_tip1").id
        self.body_ids = torch.tensor([
            self.model.body("duplo_brick" if slot == 0 else f"duplo_brick_{slot}").id for slot in range(6)
        ])
        self.brick_body_id = int(self.body_ids[0])
        self.models = [copy.copy(self.model) for _ in range(num_envs)]
        self.data = [mujoco.MjData(m) for m in self.models]
        self.monitor = MeasuredContacts(self.model)
        self.rims = np.array(
            [
                i
                for i in range(self.model.ngeom)
                if (self.model.geom(i).name or "").startswith(("plate_lip_", "plate_rim_"))
            ],
            dtype=int,
        )
        self.qpos = torch.zeros(num_envs, 48)
        self.qvel = torch.zeros(num_envs, 42)
        self.jaw_xyz = torch.zeros(num_envs, 2, 3)
        self._contacts = torch.zeros(num_envs, 6, 3, dtype=torch.bool)
        self._rim = torch.zeros(num_envs, dtype=torch.bool)
        ranges = torch.from_numpy(self.model.actuator_ctrlrange.copy()).float()
        self.ctrl_low, self.ctrl_high = ranges.T
        self.forward()

    @property
    def object_poses(self):
        return self.qpos[:, 6:].reshape(self.num_envs, 6, 7)

    @property
    def brick_xyz(self):
        return self.qpos[:, 6:9]

    @property
    def tip_midpoint(self):
        return self.jaw_xyz.mean(1)

    def bound_controls(self, controls):
        return torch.clamp(controls, self.ctrl_low, self.ctrl_high)

    def reset(self, ids, qpos, qvel, mass_scale, *, initial_ctrl=None):
        for j, i in enumerate(ids.tolist()):
            model, state = self.models[i], self.data[i]
            model.body_mass[self.brick_body_id] = self.model.body_mass[self.brick_body_id] * float(mass_scale[j])
            model.body_inertia[self.brick_body_id] = self.model.body_inertia[self.brick_body_id] * float(mass_scale[j])
            mujoco.mj_resetData(model, state)
            mujoco.mj_setConst(model, state)
            state.qpos[:], state.qvel[:] = qpos[j].numpy(), qvel[j].numpy()
            state.ctrl[:] = state.qpos[:6] if initial_ctrl is None else self.bound_controls(initial_ctrl[j]).numpy()
        self.forward()

    def step(self, controls, force=None):
        values = self.bound_controls(controls).numpy()
        for i, (model, state) in enumerate(zip(self.models, self.data, strict=True)):
            state.ctrl[:] = values[i]
            state.xfrc_applied[self.brick_body_id, :3] = 0 if force is None else force[i].numpy()
            mujoco.mj_step(model, state)

    def forward(self):
        tips = [self.fixed_tip_geom_id, self.moving_tip_geom_id]
        for i, (model, state) in enumerate(zip(self.models, self.data, strict=True)):
            mujoco.mj_forward(model, state)
            self.qpos[i].numpy()[:] = state.qpos
            self.qvel[i].numpy()[:] = state.qvel
            self.jaw_xyz[i].numpy()[:] = state.geom_xpos[tips]
            self._contacts[i].numpy()[:] = self.monitor.read(model, state)[0]
            self._rim[i] = bool(np.isin(state.contact.geom[state.contact.dist <= 0], self.rims).any())

    def brick_contacts(self):
        return self._contacts[:, 0].clone()

    def all_brick_contacts(self):
        return self._contacts.clone()

    def rim_contacts(self):
        return self._rim.clone()
