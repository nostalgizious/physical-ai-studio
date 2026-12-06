# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Target colors, simple contours, and loss models independent of simulation."""

# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, assert]

import numpy as np
import pytest

from examples.duplo_inspection.plate_vision import COLORS, augment, color_masks, wrist_contour
from examples.duplo_inspection.recorded_camera import pool_depth, resize_camera_packet


@pytest.mark.parametrize(
    ("color", "pixels"),
    [
        ("red", [210, 25, 18]),
        ("yellow", [255, 199, 10]),
        ("baby_blue", [76, 173, 235]),
        ("white_checker", [235, 235, 228]),
    ],
)
def test_all_plastics_have_contours_without_a_visible_print(color: str, pixels: list[int]) -> None:
    """The unmarked white side and all chromatic colors produce compact contours."""
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[20:44, 18:46] = pixels
    # The plate is orange and the arm is yellow; red/blue/white reject both.
    rgb[3:13, 3:13] = [240, 92, 12]
    mask, values = wrist_contour(rgb, color, np.array([32, 32]), radius=23)
    assert mask.sum() >= 650
    assert values[0] > 0.3
    assert np.isfinite(values).all()
    assert not mask[3:13, 3:13].any()
    assert color_masks(rgb)[color][30, 30]


def test_orange_is_not_a_yellow_target_or_white_target() -> None:
    """The warm orange support surface cannot acquire either light-colored target."""
    rgb = np.full((64, 64, 3), [240, 100, 10], dtype=np.uint8)
    masks = color_masks(rgb)
    assert not masks["yellow"].any()
    assert not masks["white_checker"].any()


def test_sensor_corruption_is_reproducible_batched_and_does_not_mutate_input() -> None:
    """All camera streams keep their shape and their raw capture remains intact."""
    raw = {
        "depth": np.full((3, 2, 64, 96), 0.3, dtype=np.float32),
        "depth_rgb": np.full((3, 2, 64, 96, 3), 90, dtype=np.uint8),
        "wrist_rgb": np.full((3, 64, 64, 3), 90, dtype=np.uint8),
    }
    before = {key: value.copy() for key, value in raw.items()}
    first, second = augment(raw, "reflection", seed=19), augment(raw, "reflection", seed=19)
    for key, value in raw.items():
        np.testing.assert_array_equal(value, before[key])
        np.testing.assert_array_equal(first[key], second[key])
        assert first[key].shape == value.shape
    assert np.isnan(first["depth"]).any()
    lost = augment(raw, "blackout")
    assert np.isnan(lost["depth"]).all()
    assert not lost["depth_rgb"].any()
    assert not lost["wrist_rgb"].any()
    assert COLORS == ("red", "yellow", "baby_blue", "white_checker")


def test_recorded_pooling_keeps_range_and_coverage_separate() -> None:
    """A stable surface keeps its range through dropout, and empty cells stay finite."""
    depth = np.full((2, 16, 32), .6, dtype=np.float32)
    depth[:, ::2, :] = np.nan
    depth[:, :2, :4] = 0
    maps = pool_depth(depth, valid_only=True)
    np.testing.assert_array_equal(maps[:, :, 0, 0], 0.)
    np.testing.assert_allclose(maps[:, :, 1:, :], .5)
    np.testing.assert_allclose(pool_depth(depth, valid_only=False)[:, 0, 1:, :], .25)


def test_native_recorded_packet_preserves_missing_depth_and_registered_channels() -> None:
    """Raw hardware Z16 needs a depth scale and RGB area sampling preserves fine patterns."""
    z = np.full((2, 8, 16), 500, dtype=np.uint16)
    z[0, :, :8] = 0
    z[1] = 700
    fixed = np.repeat(np.where(z[..., None] == 0, 32, 128), 3, axis=-1).astype(np.uint8)
    wrist = np.repeat((np.indices((8, 8)).sum(0) % 2 * 254)[..., None], 3, axis=-1).astype(np.uint8)
    packet = {"depth": z, "depth_rgb": fixed, "wrist_rgb": wrist}
    with pytest.raises(ValueError, match="depth_scale"):
        resize_camera_packet(packet)
    result = resize_camera_packet(packet, (4, 8), (4, 4), depth_scale_m=.001)
    assert np.isnan(result["depth"][0, :, :4]).all()
    np.testing.assert_allclose(result["depth"][0, :, 4:], .5)
    np.testing.assert_allclose(result["depth"][1], .7)
    np.testing.assert_array_equal(result["depth_rgb"][0, :, :4], 32)
    np.testing.assert_array_equal(result["wrist_rgb"], 127)


def test_recorded_sensor_response_is_reproducible_and_preserves_invalid_values() -> None:
    """The stereo border, quantization and seed apply to simulated packets only."""
    raw = {
        "depth": np.full((2, 72, 96), .5435, dtype=np.float32),
        "depth_rgb": np.full((2, 72, 96, 3), 120, dtype=np.uint8),
        "wrist_rgb": np.full((48, 64, 3), 120, dtype=np.uint8),
    }
    raw["depth"][1, 35:40, 60:65] = np.nan
    result = augment(raw, "recorded", seed=4, step=3)
    again = augment(raw, "recorded", seed=4, step=3)
    for key, original in raw.items():
        np.testing.assert_array_equal(result[key], again[key])
        assert not np.shares_memory(original, result[key])
    assert np.isnan(result["depth"][:, :, :10]).all()
    assert np.isnan(result["depth"][1, 35:40, 60:65]).all()
    valid = result["depth"][np.isfinite(result["depth"])] * 1000
    assert len(valid) > 100
    np.testing.assert_allclose(valid, np.round(valid), atol=.0001)
    assert not np.array_equal(result["depth"], augment(raw, "recorded", 4, 4)["depth"], equal_nan=True)
