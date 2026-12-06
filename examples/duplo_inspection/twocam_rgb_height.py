# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Calibrated, RGB-only partial height evidence shared by replay and simulation.

This is a colour visual-hull estimate, not a replacement for measured depth.
Two views constrain the upper envelope of red/amber/blue/green surfaces. Neutral
surfaces and yellow matching the plate cannot be separated reliably and remain
unknown. In particular, zero height with ``seen=0`` means unknown, never free.
The calibration is approximate (see ``twocam_fixed_calibration``); shadows,
reflections, occlusion and repeated colours can still change the hull. Confidence
is a support/ambiguity score, not a calibrated probability or metric accuracy.

Grid rows increase +Y, columns +X, relative to the yellow plate floor centre.
No simulator state, depth, object labels, tracking or per-episode fit is used.
"""

from __future__ import annotations

import math

import numpy as np
import torch

if __package__:
    from .twocam_deploy_contract import HEIGHT_CHANNELS as CHANNEL_NAMES
    from .twocam_fixed_calibration import FIT_PLATE_CENTERS_RELATIVE_YELLOW_M, FIXED_CAMERAS
else:
    from twocam_deploy_contract import HEIGHT_CHANNELS as CHANNEL_NAMES
    from twocam_fixed_calibration import FIT_PLATE_CENTERS_RELATIVE_YELLOW_M, FIXED_CAMERAS

GRID = 64
CELL_M = 0.003
HEIGHT_MAX_M = 0.160
HEIGHT_STEP_M = 0.004
FIXED_RGB_WH = (256, 144)
_RESIZE_LOOKUPS = {}


def project_points(points_m, camera: str, size_wh=FIXED_RGB_WH) -> np.ndarray:
    """Yellow-floor-relative XYZ -> image UV with the shared full-frame pinhole.

    ``camera`` is cam_high/top or cam_low/side. Points behind the camera produce
    NaN. Pixel coordinates follow image boundaries (centre at W/2,H/2).
    """
    name = {"top": "cam_high", "side": "cam_low"}.get(camera, camera)
    position, right, up, fovy = FIXED_CAMERAS[name]
    right, up = np.asarray(right), np.asarray(up)
    delta = np.asarray(points_m, dtype=np.float64) - np.asarray(position)
    depth = -(delta @ np.cross(right, up))
    width, height = size_wh
    focal = height / (2 * math.tan(math.radians(fovy) / 2))
    safe = np.where(depth > 0, depth, np.nan)
    return np.stack((width / 2 + focal * (delta @ right) / safe, height / 2 - focal * (delta @ up) / safe), -1)


def resize_rgb(rgb, *, device=None) -> torch.Tensor:
    """RGB uint8 NHWC -> the identical full 16:9 frame used by both callers.

    Fixed-point bilinear resizing is identical on CPU/GPU and introduces no crop.
    Returns NHWC uint8. Accepts a single HWC frame or an NHWC batch.
    """
    if isinstance(rgb, np.ndarray) and any(stride < 0 for stride in rgb.strides):
        rgb = rgb.copy()
    value = torch.as_tensor(rgb, device=device)
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if value.ndim != 4 or value.shape[-1] != 3 or value.dtype != torch.uint8:
        raise ValueError("Expected RGB uint8 [H,W,3] or [N,H,W,3]")
    h, w = value.shape[1:3]
    if abs(w / h - 16 / 9) > 0.02:
        raise ValueError("Fixed-camera RGB must be a full uncropped 16:9 frame")
    if (w, h) == FIXED_RGB_WH:
        return value
    key = (str(value.device), h, w)
    if key not in _RESIZE_LOOKUPS:
        out_w, out_h = FIXED_RGB_WH
        yy, xx = np.meshgrid(
            (np.arange(out_h) + 0.5) * h / out_h - 0.5, (np.arange(out_w) + 0.5) * w / out_w - 0.5, indexing="ij"
        )
        x0, y0 = np.floor(xx).astype(int), np.floor(yy).astype(int)
        fx, fy = xx - x0, yy - y0
        indices = [
            (np.clip(y0 + dy, 0, h - 1) * w + np.clip(x0 + dx, 0, w - 1)).ravel()
            for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
        weights = [
            np.rint(weight.ravel() * 65536).astype(np.int32)
            for weight in ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy)
        ]
        weights.append(65536 - sum(weights))
        _RESIZE_LOOKUPS[key] = (
            [torch.tensor(index, device=value.device) for index in indices],
            [torch.tensor(weight[:, None], device=value.device) for weight in weights],
        )
    indices, weights = _RESIZE_LOOKUPS[key]
    pixels = value.reshape(len(value), -1, 3)
    result = sum(pixels[:, index].to(torch.int32) * weight for index, weight in zip(indices, weights))
    return (
        ((result + 32768) // 65536)
        .clamp(0, 255)
        .to(torch.uint8)
        .reshape(len(value), FIXED_RGB_WH[1], FIXED_RGB_WH[0], 3)
    )


class RGBHeightMap:
    """Precomputed colour-hull lookup with bounded batched working memory.

    ``from_rgb`` returns [N,6,64,64] uint8. Height is linear 0..255 for 0..160 mm;
    seen/foreground are 0 or 255. A floor-consistent, textureless colour match is
    ambiguous; only a bounded upper silhouette at least 16 mm above the floor is retained. The two
    luma channels are floor-plane projections, *not* registered surface texture.
    They retain directly observable appearance when a height is unavailable.
    """

    channel_names = CHANNEL_NAMES

    def __init__(self, device="cpu", *, chunk_size: int = 16):
        self.device = torch.device(device)
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        axis = (np.arange(GRID, dtype=np.float64) + 0.5 - GRID / 2) * CELL_M
        xx, yy = np.meshgrid(axis, axis)
        self.xy_m = np.stack((xx, yy), -1)
        heights = np.arange(0, HEIGHT_MAX_M + HEIGHT_STEP_M / 2, HEIGHT_STEP_M)
        self.heights_m = torch.tensor(heights, dtype=torch.float32, device=self.device)
        xyz = np.empty((len(heights), GRID, GRID, 3), dtype=np.float64)
        xyz[..., :2] = self.xy_m
        xyz[..., 2] = heights[:, None, None]
        indices, validity = [], []
        width, height = FIXED_RGB_WH
        for name in ("cam_high", "cam_low"):
            uv = project_points(xyz, name)
            # The nearest pixel centre to the continuous pinhole coordinate.
            px, py = np.floor(uv[..., 0]).astype(int), np.floor(uv[..., 1]).astype(int)
            valid = np.isfinite(uv).all(-1) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
            index = np.clip(py, 0, height - 1) * width + np.clip(px, 0, width - 1)
            indices.append(torch.tensor(index.reshape(-1), dtype=torch.long, device=self.device))
            validity.append(torch.tensor(valid, device=self.device))
        self._indices = indices
        self._valid = validity[0] & validity[1]
        self._levels = len(heights)
        # Suppress the known neighbouring plates in image space. Their large
        # coloured silhouettes otherwise carve false elevated volumes over the
        # yellow workspace. Only the relevant observed plate hue is excluded.
        self._plate_masks = []
        pixel_y, pixel_x = np.meshgrid(np.arange(height) + 0.5, np.arange(width) + 0.5, indexing="ij")
        for name in ("cam_high", "cam_low"):
            masks = []
            for plate in ("orange", "green"):
                centre = np.asarray(FIT_PLATE_CENTERS_RELATIVE_YELLOW_M[plate])
                angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
                rings = [
                    np.column_stack((
                        centre[0] + radius * np.cos(angle),
                        centre[1] + radius * np.sin(angle),
                        np.full(64, z),
                    ))
                    for radius, z in ((0.078, 0), (0.090, 0.0226))
                ]
                uv = project_points(np.concatenate(rings), name)
                # Convex hull, computed once from calibration, with no CV library.
                points = sorted(map(tuple, uv.tolist()))

                def cross(o, a, b):
                    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

                halves = []
                for ordered in (points, list(reversed(points))):
                    hull = []
                    for point in ordered:
                        while len(hull) >= 2 and cross(hull[-2], hull[-1], point) <= 0:
                            hull.pop()
                        hull.append(point)
                    halves.extend(hull[:-1])
                hull = np.asarray(halves)
                inside = np.ones((height, width), dtype=bool)
                for a, b in zip(hull, np.roll(hull, -1, axis=0)):
                    inside &= ((b[0] - a[0]) * (pixel_y - a[1]) - (b[1] - a[1]) * (pixel_x - a[0])) >= -1.0
                masks.append(torch.tensor(inside, device=self.device))
            self._plate_masks.append(masks)

    def _features(self, rgb: torch.Tensor, camera: int):
        value = rgb.float() / 255
        red, green, blue = value.unbind(-1)
        maximum = value.amax(-1)
        minimum = value.amin(-1)
        chroma = maximum - minimum
        saturated = (chroma > 0.12) & (maximum > 0.13) & (chroma > maximum * 0.60)
        # The actual warm brick and lemon plate have a small, camera-dependent
        # hue gap. Ratios are exposure-invariant; dark yellow shadows stay yellow.
        red_dominant = (red >= green) & (red >= blue)
        warm_ratio = (green - blue) / (red - blue).clamp_min(0.03)
        label = torch.zeros_like(red, dtype=torch.uint8)
        label[saturated & red_dominant & (warm_ratio < 0.43)] = 1  # red
        # Stricter overhead gate excludes the yellow floor/rim, including shade.
        amber_max = 0.70 if camera == 0 else 0.80
        label[saturated & red_dominant & (warm_ratio >= 0.43) & (warm_ratio < amber_max)] = 2
        label[saturated & (blue > red * 1.15) & (blue > green * 1.05)] = 3
        label[saturated & (green > red * 1.15) & (green > blue * 1.05)] = 4
        # A frame filled by one untextured material has no stereo boundary.
        # Apply this before static plate masks, which must not invent edges.
        uniform = (label != 0).sum((1, 2)) > 0.60 * label.shape[1] * label.shape[2]
        label[uniform] = 0
        orange, green_plate = self._plate_masks[camera]
        label[orange[None] & ((label == 1) | (label == 2))] = 0
        label[green_plate[None] & (label == 4)] = 0
        # Hue-like descriptor tolerates exposure changes between physical views.
        ratio = warm_ratio.clamp(0, 1)
        luma = (red * 0.299 + green * 0.587 + blue * 0.114) * 255
        return label.flatten(1), ratio.flatten(1), luma.round().to(torch.uint8).flatten(1)

    @torch.no_grad()
    def from_rgb(self, top, side) -> torch.Tensor:
        """Synchronized full-frame RGB, as HWC or batched NHWC uint8 arrays."""
        top = resize_rgb(top, device=self.device)
        side = resize_rgb(side, device=self.device)
        if top.shape != side.shape:
            raise ValueError("Top and side batches must have the same shape")
        n = top.shape[0]
        output = torch.zeros((n, len(CHANNEL_NAMES), GRID, GRID), dtype=torch.uint8, device=self.device)
        for start in range(0, n, self.chunk_size):
            end = min(n, start + self.chunk_size)
            feature_top = self._features(top[start:end], 0)
            feature_side = self._features(side[start:end], 1)
            count = end - start
            a = feature_top[0][:, self._indices[0]].reshape(count, self._levels, GRID, GRID)
            b = feature_side[0][:, self._indices[1]].reshape_as(a)
            match = (a != 0) & (a == b) & self._valid[None]
            # Red and amber must also have compatible chromaticity. Faces can
            # differ in brightness, so direct RGB Euclidean matching is unsuitable.
            ar = feature_top[1][:, self._indices[0]].reshape_as(a)
            br = feature_side[1][:, self._indices[1]].reshape_as(a)
            match &= (ar - br).abs() < 0.24
            levels = torch.arange(self._levels, device=self.device)[None, :, None, None]
            highest = torch.where(match, levels, 0).amax(1)
            lowest = torch.where(match, levels, self._levels).amin(1)
            span = (highest - lowest).clamp_min(0).float() * HEIGHT_STEP_M
            support = match.sum(1)
            # A broad uniform patch consistent with the ground gives no elevated
            # depth evidence. Never turn an identical flat colour into a tall box.
            floor_ambiguous = match[:, :2].any(1)
            bounded = (highest >= 4) & (highest < self._levels - 1)
            seen = (support > 0) & bounded
            # Grounded coloured solids also match the floor rays. Their bounded
            # side silhouette still constrains an upper envelope; keep it, with
            # reduced confidence, rather than deleting every grounded object.
            height = self.heights_m[highest]
            confidence = (1 - span / 0.080).clamp(0.08, 1)
            # The hull's upper surface has only colour-silhouette evidence.
            confidence *= torch.where(floor_ambiguous, 0.45, 0.75)
            confidence *= seen
            target = output[start:end]
            target[:, 0] = (height / HEIGHT_MAX_M * 255).round().to(torch.uint8) * seen
            target[:, 1] = seen.to(torch.uint8) * 255
            target[:, 2] = (confidence * 255).round().to(torch.uint8)
            # Foreground records colour support, including unresolved/flat cases.
            target[:, 3] = (support > 0).to(torch.uint8) * 255
            for cam, features in enumerate((feature_top, feature_side)):
                plane_index = self._indices[cam][: GRID * GRID]
                target[:, 4 + cam] = features[2][:, plane_index].reshape(count, GRID, GRID)
        return output
