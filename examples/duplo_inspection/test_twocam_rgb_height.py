# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Geometry and abstention checks for the shared RGB-only observation path."""

import math

import numpy as np
import pytest
import torch
from twocam_fixed_calibration import FIXED_CAMERAS
from twocam_rgb_height import CHANNEL_NAMES, FIXED_RGB_WH, RGBHeightMap, project_points


def _box_views(lo, hi, color=(220, 10, 5)):
    """Analytic pinhole ray/box RGB fixture; no depth enters the estimator."""
    width, height = FIXED_RGB_WH
    yy, xx = np.meshgrid(np.arange(height) + 0.5, np.arange(width) + 0.5, indexing="ij")
    frames = []
    for camera in ("cam_high", "cam_low"):
        pos, right, up, fovy = FIXED_CAMERAS[camera]
        pos, right, up = np.asarray(pos), np.asarray(right), np.asarray(up)
        focal = height / (2 * math.tan(math.radians(fovy) / 2))
        rays = (
            (xx - width / 2)[..., None] / focal * right
            + (height / 2 - yy)[..., None] / focal * up
            - np.cross(right, up)
        )
        distances = np.stack(((np.asarray(lo) - pos) / rays, (np.asarray(hi) - pos) / rays))
        near = distances.min(0).max(-1)
        far = distances.max(0).min(-1)
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[(far >= near) & (far > 0)] = color
        frames.append(rgb[None])
    return frames


@pytest.fixture(scope="module")
def estimator():
    # Small tensor operations otherwise pay a large 96-thread CI launch cost.
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield RGBHeightMap(chunk_size=2)
    torch.set_num_threads(previous)


@pytest.mark.parametrize("z", [0.032, 0.080, 0.124])
def test_triangulated_rgb_point_height(estimator, z):
    images = []
    point = np.array([[0.0015, 0.0015, z]])
    width, height = FIXED_RGB_WH
    for camera in ("top", "side"):
        rgb = np.zeros((1, height, width, 3), dtype=np.uint8)
        u, v = np.floor(project_points(point, camera)[0]).astype(int)
        rgb[0, v, u] = (230, 8, 2)
        images.append(rgb)
    result = estimator.from_rgb(*images)
    assert result.shape == (1, len(CHANNEL_NAMES), 64, 64)
    assert result.dtype == torch.uint8
    assert result[0, 1, 32, 32] == 255
    assert abs(float(result[0, 0, 32, 32]) * 160 / 255 - z * 1000) <= 4.1


def test_grounded_cube_has_bounded_visible_height(estimator):
    result = estimator.from_rgb(*_box_views((-0.016, -0.016, 0), (0.016, 0.016, 0.032)))
    region = result[0, :, 28:36, 28:36]
    heights = region[0][region[1] > 0].float() * 160 / 255
    assert len(heights) >= 24
    assert 28 <= heights.median() <= 40


def test_resolution_and_batch_chunk_do_not_change_evidence(estimator):
    frames = _box_views((-0.016, -0.016, 0.04), (0.016, 0.016, 0.072))
    baseline = estimator.from_rgb(*frames)
    assert torch.equal(estimator.from_rgb(frames[0][0], frames[1][0]), baseline)
    # Integer replication has exactly the same area-averaged pixels.
    larger = [np.repeat(np.repeat(frame, 3, axis=1), 3, axis=2) for frame in frames]
    assert torch.equal(estimator.from_rgb(*larger), baseline)
    batched = [np.repeat(frame, 5, axis=0) for frame in frames]
    assert torch.equal(estimator.from_rgb(*batched), baseline.expand(5, -1, -1, -1))


@pytest.mark.parametrize("color", [(0, 0, 0), (225, 210, 15), (90, 84, 6), (220, 220, 220), (220, 5, 2)])
def test_uninformative_flat_frames_never_become_elevated(estimator, color):
    width, height = FIXED_RGB_WH
    image = np.full((1, height, width, 3), color, dtype=np.uint8)
    result = estimator.from_rgb(image, image)
    assert not result[:, :3].any()
    assert result[:, 4:].any() == bool(max(color))


def test_ground_plane_red_patch_is_not_a_cube(estimator):
    result = estimator.from_rgb(*_box_views((-0.016, -0.016, -0.0001), (0.016, 0.016, 0.0001)))
    assert not result[:, 1].any()


def test_one_missing_camera_remains_unknown(estimator):
    top, side = _box_views((-0.016, -0.016, 0.04), (0.016, 0.016, 0.072))
    result = estimator.from_rgb(top, np.zeros_like(side))
    assert not result[:, :4].any()
    assert result[:, 4].any()
    assert not result[:, 5].any()


def test_rejects_cropped_or_non_rgb_input(estimator):
    with pytest.raises(ValueError, match="16:9"):
        estimator.from_rgb(np.zeros((1, 64, 64, 3), np.uint8), np.zeros((1, 64, 64, 3), np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        estimator.from_rgb(torch.zeros(1, 144, 256, 3), torch.zeros(1, 144, 256, 3))
