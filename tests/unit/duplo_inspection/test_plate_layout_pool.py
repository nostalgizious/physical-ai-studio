# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Cached training layouts retain the sampler's physical reset constraints."""

# ruff: file-ignore[implicit-namespace-package, assert, magic-value-comparison, import-private-name, import-outside-top-level]

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from examples.duplo_inspection.plate_scene import (
    BLOCKER_GAP,
    FOOTPRINT_MARGIN,
    INVENTORY,
    PLATE_CENTER,
    SAFE_RADIUS,
    Layout,
    LayoutPool,
    _pooled_footprint_gaps,
    footprint,
    footprint_gap,
    sample_layout,
)

_TARGET = np.array([0.235, 0, 0.00965, 1, 0, 0, 0])


def _assert_physical(layout: Layout, target: np.ndarray) -> None:
    np.testing.assert_array_equal(layout.poses[0], target)
    assert Counter(layout.colors) == Counter(INVENTORY)
    polygons = [footprint(pose) for pose in layout.poses]
    for polygon in polygons[1:]:
        assert np.linalg.norm(polygon - PLATE_CENTER, axis=1).max() <= SAFE_RADIUS + 1e-12
    for a in range(6):
        for b in range(a):
            assert footprint_gap(polygons[a], polygons[b]) >= FOOTPRINT_MARGIN - 1e-12
    assert layout.blocker_count == sum(footprint_gap(polygons[0], p) < BLOCKER_GAP for p in polygons[1:])
    rng = np.random.default_rng(layout.seed)
    slot = int(rng.integers(6))
    identities = [slot, *rng.permutation([i for i in range(6) if i != slot])]
    assert layout.target_slot == slot
    assert layout.colors == tuple(INVENTORY[i] for i in identities)
    if target[2] > 0.035:
        assert np.linalg.norm(layout.poses[1:, :2] - target[:2], axis=-1).min() >= 0.05


def test_vectorized_polygon_gaps_match_exact_scalar_geometry() -> None:
    """SAT and corner-to-edge distance agree for overlap, separation and tilt."""
    polygons = np.array([footprint(p) for seed in range(6) for p in sample_layout(_TARGET, seed).poses[1:]])
    for dx, dy, quat in ((0, 0, [1, 0, 0, 0]), (0.021, 0.004, [1, 0, 0, 0]), (0, 0, [0.9, 0.1, 0.2, 0.3])):
        target = _TARGET.copy()
        target[:2] += [dx, dy]
        target[3:] = quat
        polygon = footprint(target)
        expected = np.array([footprint_gap(polygon, p) for p in polygons])
        np.testing.assert_allclose(_pooled_footprint_gaps(polygon, polygons), expected, atol=1e-15)


def test_pool_is_lazy_bounded_and_keeps_seed_appearance_and_density() -> None:
    """A cold batch already reuses layouts while continuing to grow diversity."""
    pool = LayoutPool(12)
    assert pool.size == pool.hits == pool.misses == 0
    layouts = [pool.sample(_TARGET, seed) for seed in range(192)]
    assert pool.size == pool.capacity == 12
    assert pool.hits > 150
    assert pool.hits + pool.misses == pool.requests == len(layouts)
    assert len({tuple(layout.poses[1:].ravel()) for layout in layouts}) == pool.size
    for seed, layout in enumerate(layouts):
        assert layout.blocker_count == seed % 6
        _assert_physical(layout, _TARGET)
    # Neither caller mutations nor a different appearance permutation change
    # the stored geometry or expose a target-only inventory marker.
    layouts[0].poses[1:] = np.nan
    fresh = pool.sample(_TARGET, 294)
    _assert_physical(fresh, _TARGET)
    explicit = pool.sample(_TARGET, 298, target_slot=5)
    assert explicit.target_slot == 5
    assert explicit.colors == sample_layout(_TARGET, 298, target_slot=5).colors


def test_continuous_shift_rotation_and_held_targets_are_checked_without_rounding() -> None:
    """Hits remain valid at a different continuous target, including held resets."""
    pool = LayoutPool(48)
    rng = np.random.default_rng(19)
    hits_by_mode = Counter()
    for seed in range(96):
        target = _TARGET.copy()
        if seed % 3 == 0:
            target[:2] += rng.uniform(-0.002, 0.002, 2)
        elif seed % 3 == 1:
            target[:2] += np.array([0.014, 0.012]) + rng.uniform(-0.001, 0.001, 2)
        else:
            target[:3] += np.array([0.008, 0, 0.11]) + rng.uniform(-0.001, 0.001, 3)
        yaw = rng.uniform(-0.2, 0.2)
        target[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        previous_hits = pool.hits
        layout = pool.sample(target, 4000 + seed)
        hits_by_mode[seed % 3] += pool.hits - previous_hits
        _assert_physical(layout, target)
    assert min(hits_by_mode.values()) > 0


def test_rejected_reuse_immediately_tries_live_same_seed_and_does_not_cache_rejections() -> None:
    """An arm-specific rejection cannot trap a reset in an unsuitable pool."""
    pool = LayoutPool(3)
    pool.sample(_TARGET, 0)
    candidates = []

    def reject_reuse(layout: Layout) -> bool:
        candidates.append(layout)
        return len(candidates) == 2

    selected = pool.sample(_TARGET, 6, accept=reject_reuse)
    assert len(candidates) == 2
    np.testing.assert_array_equal(selected.poses, sample_layout(_TARGET, 6).poses)
    assert pool.size == 2
    assert pool.hits == 0
    size = pool.size
    with pytest.raises(ValueError, match="physical reset acceptance"):
        pool.sample(_TARGET, 12, accept=lambda _: False)
    assert pool.size == size


@pytest.mark.parametrize("capacity", [0, -1, 4097])
def test_pool_rejects_unbounded_or_empty_capacity(capacity: int) -> None:
    """The explicitly disabled path stays with the caller, outside the pool."""
    with pytest.raises(ValueError, match="capacity"):
        LayoutPool(capacity)


def test_vectorized_arm_acceptance_preserves_contact_threshold_and_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both geom orders and exact threshold semantics match the old contact loop."""
    from mjlab.tasks.duplo_grasp.plate_env import PlateEnv

    env = object.__new__(PlateEnv)
    env.physics = SimpleNamespace(sim=SimpleNamespace(mj_model=SimpleNamespace(qpos0=np.zeros(48))))
    env._robot_geoms = np.array([False, True, False, False])
    env._obstacle_geoms = np.array([False, False, True, False])
    monkeypatch.setattr("mujoco.mj_forward", lambda *_: None)
    layout = sample_layout(_TARGET, 13)
    for geoms, distances in (
        ([], []),
        ([[1, 2], [2, 1]], [-0.00015, -0.00014]),
        ([[1, 2]], [-0.00015001]),
        ([[2, 1]], [-0.001]),
        ([[1, 3], [2, 3]], [-0.01, -0.01]),
    ):
        geom = np.asarray(geoms, dtype=int).reshape(-1, 2)
        dist = np.asarray(distances)
        env._reset_data = SimpleNamespace(qpos=np.empty(48), contact=SimpleNamespace(geom=geom, dist=dist))
        expected = not any(
            distance < -0.00015
            and ((env._obstacle_geoms[a] and env._robot_geoms[b]) or (env._obstacle_geoms[b] and env._robot_geoms[a]))
            for (a, b), distance in zip(geom, dist, strict=True)
        )
        assert env._layout_avoids_arm(layout, np.zeros(13)) == expected
