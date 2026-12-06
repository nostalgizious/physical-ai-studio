# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Pixel-only encoding and repeatable reflective-camera corruption checks."""

# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, assert]

import numpy as np

from examples.duplo_inspection.inspection_sensors import FEATURE_DIM, augment, encode, quality, wrist_contour


def _raw() -> dict[str, np.ndarray]:
    rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
    rgb[20:44, 18:46] = [220, 20, 10]
    return {"depth": np.full((2, 48, 64), 0.4, dtype=np.float32), "wrist_rgb": rgb}


def test_native_encode_has_no_simulator_dependency_or_metadata_leakage() -> None:
    """Extra privileged metadata cannot change the pixel-only native encoding."""
    raw = _raw()
    before = encode(raw)
    raw["qpos"] = np.arange(13)
    raw["brick_pose"] = np.array([1, 2, 3])
    np.testing.assert_array_equal(before, encode(raw))
    assert before.shape == (FEATURE_DIM,)


def test_batched_encoding_matches_single_images_and_preserves_shape() -> None:
    """Batched replay and live single captures use identical feature layout."""
    raw = _raw()
    batch = {key: np.stack([value, value]).reshape((1, 2, *value.shape)) for key, value in raw.items()}
    features = encode(batch)
    assert features.shape == (1, 2, FEATURE_DIM)
    np.testing.assert_array_equal(features[0, 0], encode(raw))
    np.testing.assert_array_equal(features[0, 1], encode(raw))


def test_shiny_red_contour_retains_silhouette_and_rejects_yellow_arm() -> None:
    """A neutral highlight inside red plastic retains the outside boundary."""
    rgb = _raw()["wrist_rgb"]
    rgb[5:55, 3:12] = [255, 210, 25]
    rgb[24:39, 29:34] = [255, 250, 245]
    mask, features = wrist_contour(rgb)
    assert mask.sum() >= 600
    assert features[0] > 0.5
    assert mask[30, 31]
    assert not mask[:, 3:12].any()


def test_missing_sensors_are_finite_zero_features_and_fail_closed() -> None:
    """Both missing cameras produce an explicit unusable observation."""
    raw = augment(_raw(), "blackout")
    np.testing.assert_array_equal(encode(raw), np.zeros(FEATURE_DIM, dtype=np.float32))
    result = quality(raw)
    assert not result["usable"]
    np.testing.assert_array_equal(result["depth_valid_fraction"], [0, 0])
    assert result["wrist_signal"] == 0


def test_reflection_is_reproducible_without_mutating_capture() -> None:
    """Seeded augmentation is repeatable and leaves raw sensor data intact."""
    original = _raw()
    copy = {key: value.copy() for key, value in original.items()}
    first = augment(original, "reflection", seed=9, step=17)
    second = augment(original, "reflection", seed=9, step=17)
    for key in original:
        np.testing.assert_array_equal(original[key], copy[key])
        np.testing.assert_array_equal(first[key], second[key])
    assert np.isnan(first["depth"]).any()
    assert np.isfinite(encode(first)).all()
    assert wrist_contour(first["wrist_rgb"])[1][0] > 0.4


def test_severe_loss_has_repeatable_temporal_and_correlated_bursts() -> None:
    """A shared outage lasts eight captures and affects all three sensors."""
    raw = _raw()
    found = False
    for seed in range(100):
        start = augment(raw, "severe", seed=seed, step=0)
        if np.isnan(start["depth"]).all() and not start["wrist_rgb"].any():
            end = augment(raw, "severe", seed=seed, step=7)
            assert np.isnan(end["depth"]).all()
            assert not end["wrist_rgb"].any()
            found = True
            break
    assert found
