# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Packing and appearance checks for the six free-body inspection scene."""

# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, assert]

from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import pytest

from examples.duplo_inspection.plate_scene import (
    BODY_NAMES,
    FOOTPRINT_MARGIN,
    INVENTORY,
    PALETTE,
    PLATE_CENTER,
    SAFE_RADIUS,
    footprint,
    footprint_gap,
    sample_layout,
    set_appearance,
)

_SCENE = Path(__file__).resolve().parents[3] / "artifacts/duplo_inspection/plate/scene.xml"
_TARGET = np.array([0.235, 0, 0.00965, 1, 0, 0, 0])


def _assert_packed(poses: np.ndarray) -> None:
    polygons = [footprint(pose) for pose in poses]
    for polygon in polygons[1:]:
        assert np.linalg.norm(polygon - PLATE_CENTER, axis=1).max() <= SAFE_RADIUS + 1e-10
    for first in range(6):
        for second in range(first):
            assert footprint_gap(polygons[first], polygons[second]) >= FOOTPRINT_MARGIN - 1e-10


def test_nominal_layouts_are_reproducible_fresh_and_balance_blocker_counts() -> None:
    """Seeds vary density continuously while retaining every inventory item."""
    layouts = [sample_layout(_TARGET, seed) for seed in range(24)]
    assert Counter(layout.blocker_count for layout in layouts) == dict.fromkeys(range(6), 4)
    assert len({tuple(layout.poses.ravel()) for layout in layouts}) == len(layouts)
    for layout in layouts:
        duplicate = sample_layout(_TARGET, layout.seed)
        np.testing.assert_array_equal(layout.poses, duplicate.poses)
        np.testing.assert_array_equal(layout.poses[0], _TARGET)
        assert Counter(layout.colors) == Counter(INVENTORY)
        _assert_packed(layout.poses)


@pytest.mark.parametrize("target_slot", range(6))
def test_inventory_identity_moves_to_target_without_a_render_marker(target_slot: int) -> None:
    """Every physical slot can carry the checker, and only white shows print."""
    model = mujoco.MjModel.from_xml_path(str(_SCENE))
    layout = sample_layout(_TARGET, 71, target_slot=target_slot)
    set_appearance(model, layout.colors)
    assert layout.colors[0] == INVENTORY[target_slot]
    assert (model.nq, model.nv, model.neq) == (48, 42, 0)
    for index, color in enumerate(layout.colors):
        suffix = f"_{index}" if index else ""
        assert model.body(BODY_NAMES[index]).jntnum == 1
        np.testing.assert_array_equal(model.geom(f"duplo_visual{suffix}").rgba, np.float32(PALETTE[color]))
        patches = [model.geom(f"checker_{square}{suffix}") for square in range(8)]
        assert all(patch.rgba[3] == (color == "white_checker") for patch in patches)
        assert all(patch.pos[1] < -0.0159 for patch in patches)
        assert all(patch.contype == 0 and patch.conaffinity == 0 for patch in patches)


@pytest.mark.parametrize(
    "target",
    [
        [0.2377130836, 0.0208390318, 0.00960000046, 0.9995365143, 0, 0, -0.0304427333],
        [0.243, 0, 0.12, 1, 0, 0, 0],
        [0.22, 0.01, 0.12, 1, 0, 0, 0],
        [0.3, 0.06, 0.12, 1, 0, 0, 0],
    ],
)
def test_bank_edge_and_held_resets_keep_exact_target_and_five_plate_distractors(target: list[float]) -> None:
    """Real near-edge starts relax blocker counts instead of dropping objects."""
    for seed in range(6):
        layout = sample_layout(np.array(target), 418139 + seed)
        np.testing.assert_array_equal(layout.poses[0], target)
        _assert_packed(layout.poses)
        if target[2] > 0.035:
            assert np.linalg.norm(layout.poses[1:, :2] - np.array(target[:2]), axis=1).min() >= 0.05


def test_packed_snapshots_have_no_initial_body_penetration_and_settle_on_solid_contacts() -> None:
    """Free boxes and studs support all six parts through actual CPU dynamics."""
    model = mujoco.MjModel.from_xml_path(str(_SCENE))
    data = mujoco.MjData(model)
    for seed in range(6):
        layout = sample_layout(_TARGET, seed)
        data.qpos[:] = model.qpos0
        data.qpos[6:] = layout.poses.ravel()
        data.qvel[:] = 0
        data.ctrl[:] = data.qpos[:6]
        mujoco.mj_forward(model, data)
        assert data.ncon == 0
        for _ in range(60):
            mujoco.mj_step(model, data)
        assert np.max(np.abs(data.qpos[6:].reshape(6, 7)[:, :2] - layout.poses[:, :2])) < 0.003
        assert data.ncon > 0
        assert data.qpos[6:].reshape(6, 7)[:, 2].min() > 0.008


def test_invalid_inventory_is_rejected_before_recoloring() -> None:
    """A renderer cannot accidentally reveal a unique seventh target color."""
    model = mujoco.MjModel.from_xml_path(str(_SCENE))
    with pytest.raises(ValueError, match="exactly"):
        set_appearance(model, ("red",) * 6)
