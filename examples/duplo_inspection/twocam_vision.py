# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Batched MuJoCo Warp camera observations for the inspection student.

The two registered D415 views use crops of the Studio-calibrated native frames.
Axial depth is unprojected using the same rays that rendered each crop. The
wrist sees the full 16:9 frame before it is reduced to the checkpoint's 64x48.
The depth backend uses the earlier RGB-D recording for its noise model. The RGB
backend renders the complete fixed camera images and passes their pixels through
the same height estimator as the Studio recording and deployment adapter.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .twocam_camera_rig import CELL_M, DEPTH_CAMERAS, DEPTH_RES, GRID, HEIGHT_MAX_M, WRIST_RENDER_WH, WRIST_SIZE
    from .twocam_camera_rig import write_vision_scene as write_vision_scene
else:
    from twocam_camera_rig import CELL_M, DEPTH_CAMERAS, DEPTH_RES, GRID, HEIGHT_MAX_M, WRIST_RENDER_WH, WRIST_SIZE
    from twocam_camera_rig import write_vision_scene as write_vision_scene

CUE_SIGMA_M = 0.006


@dataclass
class DepthNoise:
    hole_fraction: tuple[float, float] = (0.05, 0.40)
    hole_scale_px: int = 8
    edge_jump_m: float = 0.008
    edge_drop_p: float = 0.6
    sigma_m_at_055: float = 0.001
    range_m: tuple[float, float] = (0.16, 1.2)
    extrinsic_rot_deg: float = 0.4
    extrinsic_pos_m: float = 0.002


class RigVision:
    """Batched heightmap + wrist observations rendered from the physics worlds."""

    def __init__(self, sim, num_envs: int, plate_center_xy, device: str, noise: DepthNoise | None = None,
                 seed: int = 0, *, heightmap_source: str = "depth"):
        import mujoco_warp as mjw
        import warp as wp

        if heightmap_source not in ("depth", "rgb"):
            raise ValueError(f"Unknown heightmap source {heightmap_source!r}")
        self.heightmap_source = heightmap_source
        self.rgb_estimator = None
        self.mjw, self.sim, self.n, self.device = mjw, sim, num_envs, device
        self.noise = noise or DepthNoise()
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        model = sim.mj_model
        self.cam_ids = [model.camera(name).id for name in DEPTH_CAMERAS]
        self.res = [DEPTH_RES[name] for name in DEPTH_CAMERAS]
        self.wrist_id = model.camera("wrist_rgb").id
        if sorted(self.cam_ids + [self.wrist_id]) != list(range(model.ncam)):
            raise ValueError("Expected exactly cam_high, cam_low and wrist_rgb")
        if heightmap_source == "rgb":
            if __package__:
                from .twocam_fixed_appearance import fixed_rgb_table
                from .twocam_rgb_height import FIXED_RGB_WH, RGBHeightMap
            else:
                from twocam_fixed_appearance import fixed_rgb_table
                from twocam_rgb_height import FIXED_RGB_WH, RGBHeightMap

            self.rgb_estimator = RGBHeightMap(device=device)
            self.fixed_rgb_wh = FIXED_RGB_WH
            size = {c: self.fixed_rgb_wh for c in self.cam_ids}
            self.fixed_color_tables = {c: torch.from_numpy(fixed_rgb_table(name)).to(device)
                                       for c, name in zip(self.cam_ids, DEPTH_CAMERAS, strict=True)}
            # The scene file contains one inventory. A reset can assign any of
            # its colours to the target and bystanders in each physical world.
            sim.expand_model_fields(("mat_rgba", "geom_matid"))
            self.plastic_ids = torch.tensor([model.material(f"duplo_plastic_{i}").id for i in range(6)], device=device)
            self.ink = model.material("duplo_checker_ink").id
            self.checker_ids = torch.tensor([
                [model.geom(f"checker_{j}" + (f"_{i}" if i else "")).id for j in range(8)] for i in range(6)
            ], device=device)
            self.material_colors = wp.to_torch(sim.wp_model.mat_rgba)
            self.geom_materials = wp.to_torch(sim.wp_model.geom_matid)
        else:
            size = {c: (r, r) for c, r in zip(self.cam_ids, self.res, strict=True)}
        size[self.wrist_id] = WRIST_RENDER_WH
        self.rc = mjw.create_render_context(
            mjm=model, nworld=num_envs, cam_res=[size[i] for i in range(model.ncam)],
            render_rgb=[heightmap_source == "rgb" or i == self.wrist_id for i in range(model.ncam)],
            render_depth=[heightmap_source == "depth" and i != self.wrist_id for i in range(model.ncam)],
            use_textures=True, use_shadows=False, enabled_geom_groups=[0, 1, 2], cam_active=[True] * model.ncam)
        self.rgb_adr = self.rc.rgb_adr.numpy().tolist()
        # Nominal (calibrated) world pose of each fixed camera.
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)  # mj_kinematics leaves cam_xpos/cam_xmat at zero
        self.cam_pos = torch.tensor(np.stack([data.cam_xpos[i] for i in self.cam_ids]), device=device, dtype=torch.float32)
        self.cam_rot = torch.tensor(np.stack([data.cam_xmat[i].reshape(3, 3) for i in self.cam_ids]), device=device,
                                    dtype=torch.float32)
        # Warp concatenates primary rays in active camera ID order. Using the
        # renderer's rays preserves each off-centre crop and unequal focal lengths.
        self.rays = []
        if heightmap_source == "depth":
            self.depth_adr = self.rc.depth_adr.numpy().tolist()
            primary = wp.to_torch(self.rc.ray)
            rays_by_camera = primary.split([size[i][0] * size[i][1] for i in range(model.ncam)])
            for cam, res in zip(self.cam_ids, self.res, strict=True):
                directions = rays_by_camera[cam].reshape(res, res, 3)
                self.rays.append(directions / -directions[..., 2:3])
        self.origin = torch.tensor(plate_center_xy, device=device, dtype=torch.float32) - GRID * CELL_M / 2
        coords = (torch.arange(GRID, device=device) + 0.5) * CELL_M
        self.cell_x, self.cell_y = coords[None, :] + self.origin[0], coords[:, None] + self.origin[1]
        # Per-episode corruption state.
        self.hole_fraction = torch.zeros(num_envs, 2, device=device)
        self.rot_err = torch.eye(3, device=device).repeat(num_envs, 2, 1, 1)
        self.pos_err = torch.zeros(num_envs, 2, 3, device=device)
        self.wrist_gain = torch.ones(num_envs, 1, device=device)
        self.resample(torch.arange(num_envs, device=device))

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def resample(self, ids: torch.Tensor) -> None:
        """New per-episode calibration error, hole rate and wrist photometrics."""
        if len(ids) == 0:
            return
        lo, hi = self.noise.hole_fraction
        self.hole_fraction[ids] = lo + (hi - lo) * self._rand(len(ids), 2)
        axis_angle = self._randn(len(ids), 2, 3) * np.radians(self.noise.extrinsic_rot_deg)
        self.rot_err[ids] = _axis_angle_matrix(axis_angle)
        self.pos_err[ids] = self._randn(len(ids), 2, 3) * self.noise.extrinsic_pos_m
        # Neutral exposure variation. A moving wrist cannot identify a separate
        # per-channel response or black-level shift from these RGB videos.
        self.wrist_gain[ids] = 0.95 + 0.10 * self._rand(len(ids), 1)

    def set_layout_colors(self, ids: torch.Tensor, colors) -> None:
        """Apply the physical six-brick inventory to the RGB render before the next frame."""
        if self.rgb_estimator is None or not len(ids):
            return
        from plate_scene import PALETTE

        rgba = torch.tensor([[PALETTE[color] for color in row] for row in colors],
                            dtype=torch.float32, device=self.device)
        white = torch.tensor([[color == "white_checker" for color in row] for row in colors], device=self.device)
        self.material_colors[ids[:, None], self.plastic_ids[None, :]] = rgba
        materials = torch.where(white, self.ink, self.plastic_ids).to(self.geom_materials.dtype)
        self.geom_materials[ids[:, None, None], self.checker_ids[None]] = materials[:, :, None]

    def render(self) -> None:
        self.mjw.refit_bvh(self.sim.wp_model, self.sim.wp_data, self.rc)
        self.mjw.render(self.sim.wp_model, self.sim.wp_data, self.rc)

    def depth(self) -> list[torch.Tensor]:
        """Per D415 planar depth [N,H,W] in metres (0 = no hit)."""
        import warp as wp

        raw = wp.to_torch(self.rc.depth_data)
        out = []
        for cam, res in zip(self.cam_ids, self.res, strict=True):
            a = self.depth_adr[cam]
            out.append(raw[:, a:a + res * res].reshape(self.n, res, res))
        return out

    def corrupt(self, depth: torch.Tensor, cam: int) -> torch.Tensor:
        cfg = self.noise
        n, h, w = depth.shape
        flat = depth[:, None]
        jump = (F.max_pool2d(flat, 3, 1, 1) + F.max_pool2d(-flat, 3, 1, 1))[:, 0]
        edge = (jump > cfg.edge_jump_m) & (self._rand(n, h, w) < cfg.edge_drop_p)
        cells = max(2, h // cfg.hole_scale_px)
        coarse = self._rand(n, 1, cells, cells)
        # Bilinear upsampling keeps the coarse field's quantiles closely enough.
        rank = (self.hole_fraction[:, cam] * (cells * cells - 1)).long()
        threshold = coarse.reshape(n, -1).sort(-1).values.gather(-1, rank[:, None])
        field = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        holes = field < threshold[:, :, None]
        sigma = cfg.sigma_m_at_055 * (depth / 0.55).square()
        noisy = torch.round((depth + sigma * self._randn(n, h, w)) * 1000) / 1000
        lo, hi = cfg.range_m
        bad = holes | edge | (depth <= 0) | (noisy < lo) | (noisy > hi)
        return torch.where(bad, torch.zeros_like(noisy), noisy)

    def _cell_heights(self, depth: torch.Tensor, cam: int) -> torch.Tensor:
        n = depth.shape[0]
        points = self.rays[cam][None] * depth[..., None]  # camera frame, [N,H,W,3]
        rot = self.cam_rot[cam] @ self.rot_err[:, cam]  # believed = nominal * calibration error
        pos = self.cam_pos[cam] + self.pos_err[:, cam]
        world = (points.reshape(n, -1, 3) @ rot.transpose(1, 2)) + pos[:, None]
        ix = torch.floor((world[..., 0] - self.origin[0]) / CELL_M).long()
        iy = torch.floor((world[..., 1] - self.origin[1]) / CELL_M).long()
        z = world[..., 2]
        ok = (depth.reshape(n, -1) > 0) & (ix >= 0) & (ix < GRID) & (iy >= 0) & (iy < GRID)
        ok &= (z > -0.01) & (z < HEIGHT_MAX_M)
        env = torch.arange(n, device=self.device)[:, None].expand_as(ix)
        index = (env * GRID + iy) * GRID + ix
        height = torch.full((n * GRID * GRID,), -1.0, device=self.device)
        height.scatter_reduce_(0, index[ok], z[ok], reduce="amax")
        return height.reshape(n, GRID, GRID)

    def heightmap(self, depths: list[torch.Tensor]) -> torch.Tensor:
        """Per-camera planar depth -> [N,4,G,G] uint8: (height, observed) for high, then low."""
        channels = []
        for cam, depth in enumerate(depths):
            height = self._cell_heights(depth, cam)
            seen = height > -0.5
            channels += [(height.clamp(0, HEIGHT_MAX_M) / HEIGHT_MAX_M * 255).round() * seen, seen * 255.0]
        return torch.stack(channels, 1).to(torch.uint8)

    def observe_depth(self, clean: bool = False) -> torch.Tensor:
        depths = self.depth()
        if not clean:
            depths = [self.corrupt(d, cam) for cam, d in enumerate(depths)]
        return self.heightmap(depths)

    def fixed_rgb(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Uncropped, synchronized Studio top and side RGB, uint8 NHWC."""
        if self.rgb_estimator is None:
            raise RuntimeError("Fixed RGB capture requires heightmap_source='rgb'")
        top, side = (self._rgb_pixels(cam, self.fixed_rgb_wh, self.fixed_color_tables[cam]) for cam in self.cam_ids)
        return top, side

    def observe_map(self, clean: bool = False) -> torch.Tensor:
        """Build the selected observation using only that backend's sensor streams."""
        if self.rgb_estimator is not None:
            return self.rgb_estimator.from_rgb(*self.fixed_rgb())
        return self.observe_depth(clean=clean)

    def blob(self, xy: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        """[N,2] world xy -> [N,G,G] uint8 Gaussian cue."""
        d2 = (self.cell_x[None] - xy[:, 0, None, None]).square() + (self.cell_y[None] - xy[:, 1, None, None]).square()
        value = torch.exp(-0.5 * d2 / CUE_SIGMA_M**2)
        if weight is not None:
            value = value * weight[:, None, None]
        return (value * 255).round().to(torch.uint8)

    def _rgb_pixels(self, camera: int, size_wh: tuple[int, int], color_table=None) -> torch.Tensor:
        import warp as wp

        packed = wp.to_torch(self.rc.rgb_data)
        w, h = size_wh
        a = self.rgb_adr[camera]
        raw = packed[:, a:a + h * w].reshape(self.n, h, w).to(torch.int32)
        if color_table is not None:
            # Upper six bits of each packed R, G, B value index the camera response.
            index = (((raw >> 18) & 63) << 12) | (((raw >> 10) & 63) << 6) | ((raw >> 2) & 63)
            return color_table[index]
        return torch.stack(((raw >> 16) & 255, (raw >> 8) & 255, raw & 255), -1).to(torch.uint8)

    def wrist(self) -> torch.Tensor:
        rgb = self._rgb_pixels(self.wrist_id, WRIST_RENDER_WH).permute(0, 3, 1, 2).float() / 255
        rgb = F.interpolate(rgb, size=WRIST_SIZE, mode="area")
        rgb = rgb * self.wrist_gain[:, :, None, None]
        rgb = rgb + 0.002 * self._randn(*rgb.shape)
        return (rgb.clamp(0, 1) * 255).round().to(torch.uint8)


def _axis_angle_matrix(v: torch.Tensor) -> torch.Tensor:
    angle = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k = v / angle
    kx, ky, kz = k.unbind(-1)
    zero = torch.zeros_like(kx)
    skew = torch.stack((zero, -kz, ky, kz, zero, -kx, -ky, kx, zero), -1).reshape(*v.shape[:-1], 3, 3)
    eye = torch.eye(3, device=v.device).expand_as(skew)
    s, c = torch.sin(angle)[..., None], torch.cos(angle)[..., None]
    return eye + s * skew + (1 - c) * (skew @ skew)
