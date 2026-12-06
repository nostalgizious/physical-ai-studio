# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Effective colour response of the Studio top and side cameras relative to the wrist-lit scene."""

from functools import lru_cache

import numpy as np

# Corresponding matte samples in the rendered and recorded images. The rows
# represent the yellow, coral and green plates, table, red brick, and amber brick.
# Fitted on episode starts 0, 3, 5, 8 and 15 in cad4bf20. The blue anchor has
# identity gain because there was no blue calibration target in these episodes.
_PAIRS = {
    "cam_high": (
        ((193, 175, 128), (187, 97, 94), (51, 141, 119), (173, 175, 186), (169, 22, 16), (205, 160, 9)),
        ((179, 146, 23), (191, 51, 0), (15, 128, 95), (160, 159, 161), (137, 17, 3), (208, 149, 28)),
    ),
    "cam_low": (
        ((172, 155, 114), (167, 87, 84), (44, 125, 105), (155, 156, 166), (127, 15, 11), (155, 121, 6)),
        ((186, 166, 47), (223, 89, 24), (0, 170, 134), (175, 189, 195), (166, 15, 1), (210, 156, 21)),
    ),
}


@lru_cache(maxsize=2)
def fixed_rgb_table(camera: str) -> np.ndarray:
    """Tabulate a smooth response by chromaticity. A surface retains its shading and texture."""
    source, recorded = (np.asarray(values, dtype=np.float32) for values in _PAIRS[camera])
    source = np.vstack((source, [55, 121, 165])).astype(np.float32)
    recorded = np.vstack((recorded, source[-1])).astype(np.float32)
    brightness = source.sum(axis=1, keepdims=True)
    anchor = source / brightness
    change = (recorded - source) / brightness
    levels = np.arange(64, dtype=np.float32) * 4 + 1.5
    pixels = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), -1).reshape(-1, 3)
    strength = pixels.sum(axis=1, keepdims=True)
    distance = ((pixels[:, None, :] / strength[:, None, :] - anchor) ** 2).sum(axis=2)
    # Inverse-distance weights interpolate near measured colours. The identity
    # term damps extrapolation for backgrounds outside the calibrated inventory.
    weights = 1 / (0.00015 + distance) ** 2
    correction = (weights @ change) / (weights.sum(axis=1, keepdims=True) + 40)
    return np.clip(np.rint(pixels + strength * correction), 0, 255).astype(np.uint8)
