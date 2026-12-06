# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Collect right-camera inspection images with a pixel-only glare check."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

if TYPE_CHECKING:
    from depth_geometry import DepthGeometry

PHASE_FACES = {
    "view_top": "+z",
    "view_underside": "-z",
    "view_positive_x": "+x",
    "view_negative_x": "-x",
    "view_positive_y_regrasp": "+y",
    "view_negative_y_regrasp": "-y",
}


@dataclass(frozen=True)
class InspectionCrop:
    """A measured detector crop and its photometric acceptance measurements."""

    pixels: np.ndarray
    box_xyxy: tuple[int, int, int, int]
    area_px: int
    clipped_fraction: float
    color_fraction: float
    full_rgb: np.ndarray | None = None
    diffuse: bool = False
    exposure_gain: float = 1.0
    captured_at: float = 0.0


def camera_crop(rgb: np.ndarray) -> InspectionCrop | None:
    """Find the red brick on a neutral inspection background and reject clipped or poorly exposed frames."""
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("The fixed inspection camera must supply an 8-bit RGB image")
    r, g, b = image.astype(np.float32).transpose(2, 0, 1)
    color = (r > 30) & (r > 1.65 * g + 5) & (r > 1.5 * b + 5)
    labels, n = ndimage.label(ndimage.binary_closing(color, iterations=2))
    if n == 0:
        return None
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    y, x = np.nonzero(labels == np.argmax(counts))
    if len(x) < 250:
        return None
    # Bright plastic can split a row of studs from the colored body. Include
    # entire neighboring red components before grading glare or cropping.
    reach = int(max(np.ptp(x), np.ptp(y)) * 0.8)
    neighborhood = labels[max(0, y.min() - reach) : y.max() + reach + 1, max(0, x.min() - reach) : x.max() + reach + 1]
    nearby = np.unique(neighborhood)
    nearby = nearby[(nearby != 0) & (counts[nearby] >= max(6, 0.002 * len(x)))]
    y, x = np.nonzero(np.isin(labels, nearby))
    xy = np.column_stack((x, y))
    corner = xy.min(0)
    size = xy.max(0) - corner + 1
    if min(size) < 10 or np.any(corner <= 1) or x.max() >= image.shape[1] - 2 or y.max() >= image.shape[0] - 2:
        return None
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return None
    surface = Image.new("1", tuple(map(int, size)))
    ImageDraw.Draw(surface).polygon([tuple(map(int, p)) for p in xy[hull.vertices] - corner], fill=1)
    lx, ty = map(int, corner)
    rx, by = (xy.max(0) + 1).tolist()
    mask = np.asarray(surface, dtype=bool)
    surface_rgb = image[ty:by, lx:rx][mask]
    clipped = float((surface_rgb.min(-1) >= 225).mean())
    colored = float(color[ty:by, lx:rx][mask].mean())
    if clipped > 0.15 or colored < 0.48 or np.median(surface_rgb[:, 0]) < 43:
        return None
    pad = max(8, int(0.24 * max(size)))
    bounds = (max(0, lx - pad), max(0, ty - pad), min(image.shape[1], rx + pad), min(image.shape[0], by + pad))
    x0, y0, x1, y1 = bounds
    return InspectionCrop(image[y0:y1, x0:x1].copy(), bounds, int(mask.sum()), clipped, colored, full_rgb=image)


@dataclass
class InspectionExposure:
    """Raw primary and selected images, geometry check and actual exposure count."""

    direct: np.ndarray
    selected: np.ndarray
    crop: InspectionCrop | None
    at_gripper: bool
    diffuse: bool
    short_exposures: int


def capture_view(
    capture_rgb: Callable[[bool, float], np.ndarray],
    geometry: DepthGeometry,
    depths: np.ndarray,
    jaw_midpoint: np.ndarray,
    *,
    diffuse: bool,
    bracket: bool,
) -> InspectionExposure:
    """Acquire a fresh, registered RGB view. The callback sets diffuse lighting and relative exposure."""
    direct = capture_rgb(False, 1.0)
    gains = (1.0, 0.5, 0.25) if bracket else (1.0,)
    for short, gain in enumerate(gains):
        image = capture_rgb(diffuse, gain) if diffuse or short else direct
        crop = camera_crop(image)
        near = crop is not None and geometry.crop_at_gripper(crop.box_xyxy, image, depths, jaw_midpoint)
        if near:
            break
    if near:
        bounds = geometry.held_part_bounds(crop.box_xyxy, image, jaw_midpoint)
        x0, y0, x1, y1 = bounds
        crop = replace(crop, box_xyxy=bounds, pixels=image[y0:y1, x0:x1].copy())
    if crop is not None:
        crop = replace(crop, diffuse=diffuse, exposure_gain=gain)
    return InspectionExposure(direct, image, crop, near, diffuse, short)


class ViewRecorder:
    """Keep the clearest available crop from each commanded inspection hold."""

    def __init__(self) -> None:
        self.images: dict[str, InspectionCrop] = {}
        self.phase = ""
        self.since: float | None = None
        self.last: float | None = None

    def observe(
        self, phase: str, now: float, crop: InspectionCrop | None, joint_speed: np.ndarray, object_at_gripper: bool
    ) -> None:
        """Accept an image only after a continuous 0.24 s stationary inspection hold."""
        if self.last is not None and now <= self.last:
            raise ValueError("Inspection image timestamps must increase")
        if phase != self.phase or self.last is None or now - self.last > 0.13:
            self.since = None
        self.phase, self.last = phase, now
        if phase not in PHASE_FACES or np.max(np.abs(joint_speed)) > 0.20:
            self.since = None
            return
        if crop is None or not object_at_gripper:
            self.since = None
            return
        if self.since is None:
            self.since = now
        if now - self.since < 0.24 - 1e-7:
            return
        face = PHASE_FACES[phase]

        def score(image: InspectionCrop) -> float:
            return (1 - image.clipped_fraction) * image.color_fraction * image.area_px

        if face not in self.images or score(crop) > score(self.images[face]):
            self.images[face] = replace(
                crop, full_rgb=None if crop.full_rgb is None else crop.full_rgb.copy(), captured_at=now
            )

    @property
    def complete(self) -> bool:
        return len(self.images) == len(PHASE_FACES)
