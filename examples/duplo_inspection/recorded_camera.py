# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Student camera preprocessing and empirical optics for the December 5 rig.

The fixed views are ordered low (409522061795), high (243722064948).
Packets carry registered RGB and axial depth in metres. Only simulated
packets receive the optical and stereo errors estimated from the recordings.
"""

# Numeric thresholds and stream identities belong to this measured camera profile.
# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, docstring-missing-returns]

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.special import ndtr

# Rows are input RGB plus a constant; columns are output RGB (0..1).
# Least-squares fit to the orange, green and yellow plates, red brick, table
# and dark background. Cast/contrast differ markedly even on the two D415s.
_COLOR_RESPONSE = np.array(
    [
        [[1.091, -0.020, -0.089], [-0.134, 0.788, 0.114], [-0.104, 0.001, 0.691], [-0.007, -0.004, 0.015]],
        [[0.758, 0.009, 0.028], [-0.120, 0.444, -0.063], [0.047, 0.222, 0.720], [0.028, -0.023, -0.030]],
        [[0.667, 0.123, 0.218], [-0.037, 0.523, 0.253], [-0.103, -0.047, 0.179], [0.039, 0.040, 0.119]],
    ],
    dtype=np.float32,
)
# Lower end of the per-frame 10-90% edge spread divided by 2.56, in
# native (640x480) pixels. The residual varies across captures below.
_BASE_SIGMA = (0.8, 1.2, 3.0)
# Zero-return fractions in six image rows and eight columns, averaged over
# the recording. The coarse grid avoids replaying the moving arm or a brick
# silhouette, while preserving the stereo blind strip and near-field loss.
_MISSING_PERCENT = np.array(
    [
        [
            [100, 26, 36, 49, 62, 50, 50, 50],
            [99, 10, 22, 38, 39, 21, 30, 35],
            [99, 13, 21, 33, 25, 13, 21, 24],
            [98, 13, 14, 28, 22, 8, 18, 23],
            [97, 58, 22, 32, 19, 10, 11, 12],
            [98, 96, 53, 55, 54, 66, 75, 44],
        ],
        [
            [96, 46, 21, 27, 35, 56, 43, 29],
            [98, 9, 8, 23, 21, 23, 14, 5],
            [99, 4, 9, 15, 13, 11, 33, 10],
            [100, 9, 6, 5, 13, 9, 20, 6],
            [100, 17, 2, 2, 4, 9, 5, 2],
            [100, 25, 0, 8, 17, 12, 3, 2],
        ],
    ],
    dtype=np.float32,
)


def wrist_reference_rgb(rgb: np.ndarray) -> np.ndarray:
    """Undo the fitted webcam color mixing before classifying neutral, yellow and blue plastics."""
    matrix = _COLOR_RESPONSE[2]
    return np.clip((rgb.astype(np.float32) - 255 * matrix[3]) @ np.linalg.inv(matrix[:3]), 0, 255)


def _low_backdrop(depth: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Two cardboard faces behind the rig are absent in the MJCF. Inverse axial
    # depth of a plane is affine in pixel coordinates. Both fits used static
    # brown pixels in the low recording, retaining residuals under 8 mm.
    h, w = depth.shape[-2:]
    y, x = np.mgrid[:h, :w]
    x, y = (x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5
    left = 1.462 - 1.162 * x - 0.086 * y
    right = 1.209 + 1.603 * x - 0.048 * y
    wall = 1 / np.maximum(left, right)
    color = np.where((left > right)[..., None], [141, 124, 76], [160, 138, 96])
    behind = np.isfinite(depth) & (depth > wall)
    return np.where(behind, wall, depth), np.where(behind[..., None], color, rgb).astype(np.uint8)


def _resize_rgb(images: np.ndarray, size: tuple[int, int], base_sigma: float) -> np.ndarray:
    height, width = size
    result = np.empty((*images.shape[:-3], height, width, 3), dtype=np.uint8)
    for source, output in zip(
        images.reshape(-1, *images.shape[-3:]), result.reshape(-1, height, width, 3), strict=True,
    ):
        image = source
        if base_sigma:
            sigma = (base_sigma * image.shape[0] / 480, base_sigma * image.shape[1] / 640, 0)
            image = ndimage.gaussian_filter(image.astype(np.float32), sigma, mode="nearest").round().astype(np.uint8)
        output[:] = Image.fromarray(image).resize((width, height), Image.Resampling.BOX)
    return result


def resize_camera_packet(
    packet: dict[str, np.ndarray],
    depth_size: tuple[int, int] = (72, 96),
    wrist_size: tuple[int, int] = (48, 64),
    *,
    simulated_optics: bool = False,
    depth_scale_m: float | None = None,
) -> dict[str, np.ndarray]:
    """Area-resample RGB and point-sample registered metric depth, preserving holes.

    Use on hardware before calling the recorded-rig extractor. Pass the device
    depth scale explicitly for integer frames. This also accepts leading batch
    dimensions. Depth must already be registered to the corresponding color view.

    Raises:
        ValueError: Stream shapes, RGB format, depth units or output dimensions are invalid.
    """
    if min(*depth_size, *wrist_size) < 1:
        msg = "Camera output dimensions must be positive"
        raise ValueError(msg)
    depth = np.asarray(packet["depth"])
    fixed = np.asarray(packet["depth_rgb"])
    wrist = np.asarray(packet["wrist_rgb"])
    valid_fixed = depth.ndim >= 3 and depth.shape[-3] == 2 and fixed.shape == (*depth.shape, 3)
    valid_wrist = wrist.ndim >= 3 and wrist.shape[-1] == 3 and wrist.shape[:-3] == depth.shape[:-3]
    if not valid_fixed or not valid_wrist:
        msg_0 = "Expected aligned low/high depth and RGB plus wrist RGB with matching batch dimensions"
        raise ValueError(msg_0)
    if fixed.dtype != np.uint8 or wrist.dtype != np.uint8:
        msg_0 = "Expected uint8 RGB camera frames"
        raise ValueError(msg_0)
    if depth_scale_m is None and not np.issubdtype(depth.dtype, np.floating):
        msg_0 = "Integer depth requires the measured device depth_scale_m"
        raise ValueError(msg_0)
    if depth_scale_m is not None and (not np.isfinite(depth_scale_m) or depth_scale_m <= 0):
        msg_0 = "depth_scale_m must be positive and finite"
        raise ValueError(msg_0)
    if simulated_optics and (depth_scale_m is not None or not np.issubdtype(depth.dtype, np.floating)):
        msg = "Simulated optics expect rendered metric depth"
        raise ValueError(msg)
    if simulated_optics:
        depth = depth.copy()
        fixed = fixed.copy()
        depth[..., 0, :, :], fixed[..., 0, :, :, :] = _low_backdrop(depth[..., 0, :, :], fixed[..., 0, :, :, :])
    height, width = depth_size
    y = ((np.arange(height) + 0.5) * depth.shape[-2] / height).astype(int)
    x = ((np.arange(width) + 0.5) * depth.shape[-1] / width).astype(int)
    metres = depth[..., y[:, None], x].astype(np.float32)
    if depth_scale_m is not None:
        metres *= depth_scale_m
    metres[~np.isfinite(metres) | (metres <= 0)] = np.nan
    sigmas = _BASE_SIGMA if simulated_optics else (0, 0, 0)
    return {
        "depth": metres,
        "depth_rgb": np.stack([_resize_rgb(fixed[..., i, :, :, :], depth_size, sigmas[i]) for i in range(2)], axis=-4),
        "wrist_rgb": _resize_rgb(wrist, wrist_size, sigmas[2]),
    }


def student_camera_packet(
    packet: dict[str, np.ndarray], depth_size: tuple[int, int], wrist_size: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Prepare a native metric packet or reuse one already at policy resolution.

    Raises:
        ValueError: Integer depth has no associated metric depth scale.
    """
    depth = np.asarray(packet["depth"])
    if not np.issubdtype(depth.dtype, np.floating):
        msg = "Convert integer depth to metres with resize_camera_packet and depth_scale_m"
        raise ValueError(msg)
    if depth.shape[-2:] != depth_size or packet["wrist_rgb"].shape[-3:-1] != wrist_size:
        return resize_camera_packet(packet, depth_size, wrist_size)
    return packet


def _sensor_color(image: np.ndarray, channel: int, focus: float) -> np.ndarray:
    # Variance of the residual PSF in student pixels. A three-tap filter
    # represents subpixel blur that a point-sampled Gaussian would round away.
    sigma2 = ((1.4, 1.55, 4.0)[channel] ** 2 - _BASE_SIGMA[channel] ** 2) * focus
    rgb = image.astype(np.float32)
    for axis, native in ((0, 480), (1, 640)):
        var = sigma2 * (image.shape[axis] / native) ** 2
        if var < 0.5:
            rgb = ndimage.convolve1d(rgb, [var / 2, 1 - var, var / 2], axis=axis, mode="nearest")
        else:
            rgb = ndimage.gaussian_filter1d(rgb, np.sqrt(var), axis=axis, mode="nearest")
    matrix = _COLOR_RESPONSE[channel]
    rgb = rgb @ matrix[:3] + 255 * matrix[3]
    if channel == 2:
        # The webcam meters exposure. Its frame-wise 90th percentile luma
        # has a recording median of 181 DN (5th-95th percentiles 173-201).
        luma = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        rgb *= np.clip(181 / max(np.percentile(luma, 90), 1), 0.92, 1.18)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _stereo_depth(
    z: np.ndarray, channel: int, pattern_rng: np.random.Generator, frame_rng: np.random.Generator,
) -> np.ndarray:
    height, width = z.shape
    y, x = np.mgrid[:height, :width]
    prior = _MISSING_PERCENT[channel]
    probability = (
        ndimage.map_coordinates(
            prior, [(y + 0.5) * 6 / height - 0.5, (x + 0.5) * 8 / width - 0.5], order=1, mode="nearest",
        )
        / 100
    )
    # Stereo matching breaks down near depth discontinuities. Count only
    # finite surfaces, so missing input values never turn into valid returns.
    valid = np.isfinite(z) & (z > 0) & (z < 1.2)
    safe = np.where(valid, z, 0)
    edge = ndimage.maximum_filter(safe, size=3) - ndimage.minimum_filter(safe, size=3) > 0.035
    probability = np.clip(probability + 0.10 * edge, 0, 1)
    # Correlated patches recur across frames; some pixels fluctuate on top.
    smooth_px = max(0.6, width / 48)
    field = ndimage.gaussian_filter(pattern_rng.standard_normal(z.shape), smooth_px, mode="reflect")
    field /= max(field.std(), 1e-6)
    score = ndtr(0.97 * field + np.sqrt(1 - 0.97**2) * frame_rng.standard_normal(z.shape))
    holes = (score < probability) | (x < width * 0.105) | (z < 0.20)
    sigma = 0.00035 + 0.0013 * np.minimum(safe, 1.2) ** 2
    noisy = np.rint((safe + frame_rng.normal(0, sigma)) * 1000) * 0.001
    return np.where(valid & ~holes, noisy, np.nan).astype(np.float32)


def recorded_sensor_response(packet: dict[str, np.ndarray], seed: int, step: int) -> dict[str, np.ndarray]:
    """Apply the fitted color response, focus variation and stereo noise once to simulated pixels."""
    out = {key: np.asarray(value).copy() for key, value in packet.items()}
    depth = out["depth"].reshape(-1, *out["depth"].shape[-3:])
    fixed = out["depth_rgb"].reshape(-1, *out["depth_rgb"].shape[-4:])
    wrist = out["wrist_rgb"].reshape(-1, *out["wrist_rgb"].shape[-3:])
    for i in range(len(depth)):
        for channel, image in enumerate((*fixed[i], wrist[i])):
            rng = np.random.default_rng(np.random.SeedSequence([seed, i, channel, step, 17]))
            image[:] = _sensor_color(image, channel, rng.uniform())
            if channel < 2:
                pattern = np.random.default_rng(np.random.SeedSequence([seed, i, channel, step // 6, 19]))
                depth[i, channel] = _stereo_depth(depth[i, channel], channel, pattern, rng)
    return out


def pool_depth(depth: np.ndarray, *, valid_only: bool) -> np.ndarray:
    """Return two 8 by 8 range and coverage maps in the deployed feature order."""
    valid = np.isfinite(depth) & (depth > 0.025) & (depth < 1.2)
    blocks = (2, 8, depth.shape[1] // 8, 8, depth.shape[2] // 8)
    coverage = valid.reshape(blocks).mean(axis=(2, 4))
    proximity = np.where(valid, 1 - depth / 1.2, 0).reshape(blocks).mean(axis=(2, 4))
    if valid_only:
        # Estimate range from good returns. Taper cells below 25% support so
        # one isolated speckle cannot represent an entire nearly empty cell.
        proximity /= np.maximum(coverage, 0.25)
    return np.stack((proximity, coverage), axis=1)
