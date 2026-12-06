# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: file-ignore[implicit-namespace-package]
"""Geometry-pair limits for admitting and restoring plate sampler snapshots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from plate_scene import BODY_NAMES

if TYPE_CHECKING:
    import mujoco

WORLD_LIMIT_M = 0.002
# At 80 ms decision boundaries the 95th percentile in the 24 training
# demonstrations is 3.37 mm for jaw contact and 3.44 mm for bystander support.
JAW_BRICK_LIMIT_M = 0.0035
BYSTANDER_SUPPORT_LIMIT_M = 0.0035


def contact_pair_groups(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Mark the two contact classes with demonstrated compliant overlap.

    Returns:
        Symmetric geometry-pair masks for jaw-to-brick and bystander-to-horizontal-support contact.
    """
    brick = np.isin(model.geom_bodyid, [model.body(name).id for name in BODY_NAMES])
    bystander = np.isin(model.geom_bodyid, [model.body(name).id for name in BODY_NAMES[1:]])
    floor = np.array([(model.geom(i).name or "") in {"plate_floor", "table"} for i in range(model.ngeom)])
    jaw = np.array([(model.geom(i).name or "").startswith(("fixed_jaw_", "moving_jaw_")) for i in range(model.ngeom)])
    pad_against_brick = (jaw[:, None] & brick[None, :]) | (brick[:, None] & jaw[None, :])
    supported_bystander = (floor[:, None] & bystander[None, :]) | (bystander[:, None] & floor[None, :])
    return pad_against_brick, supported_bystander


def bank_contact_limits(model: mujoco.MjModel) -> np.ndarray:
    """Return the permitted overlap for each unordered geometry pair, in meters."""
    pad_against_brick, supported_bystander = contact_pair_groups(model)
    limits = np.where(supported_bystander, BYSTANDER_SUPPORT_LIMIT_M, WORLD_LIMIT_M)
    limits[pad_against_brick] = JAW_BRICK_LIMIT_M
    return limits
