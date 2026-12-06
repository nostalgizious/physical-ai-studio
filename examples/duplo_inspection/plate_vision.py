# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Target-conditioned camera observations for the six-brick inspection task.

``PlateCameras.capture`` is the simulation boundary: only that method accepts
simulation qpos or display colors. ``PlateFeatures`` receives camera arrays,
fixed optical calibration, a measured starting hover cue, and robot encoders.
It never reads brick poses, segmentation images, object names, or slot indices.
Create one extractor per environment/episode and call ``reset`` at episode
boundaries; passing a batch to one stateful extractor is intentionally rejected.
"""

# Numeric thresholds belong together in this calibrated image-processing example.
# MuJoCo is lazy-loaded so native pixel utilities need no simulator installation.
# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, too-many-locals, too-many-statements, too-many-branches, import-outside-top-level]

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from scipy import ndimage

if __package__:
    from .inspection_sensors import DEPTH_CAMERAS, WRIST_FEATURE_NAMES
    from .recorded_camera import (
        pool_depth,
        recorded_sensor_response,
        resize_camera_packet,
        student_camera_packet,
        wrist_reference_rgb,
    )
else:
    from inspection_sensors import DEPTH_CAMERAS, WRIST_FEATURE_NAMES
    from recorded_camera import (
        pool_depth,
        recorded_sensor_response,
        resize_camera_packet,
        student_camera_packet,
        wrist_reference_rgb,
    )

if TYPE_CHECKING:
    from collections.abc import Sequence

    import mujoco

DEPTH_SIZE = (64, 96)
WRIST_SIZE = (64, 64)
# The recorded RealSense and wrist streams are all 640 by 480. Retain the
# historical square/3:2 captures unless the recorded rig is selected.
RECORDED_DEPTH_SIZE = (72, 96)
RECORDED_WRIST_SIZE = (48, 64)
RECORDED_DEPTH_CAMERAS = ("cam_low", "cam_high")
# Low/high optical fits in the robot frame, relative to the yellow plate.
# Fit projected 180 mm rim contours and metric depths on stationary surfaces.
# Each row is optical origin (m), camera right, camera up, and vertical FOV.
RECORDED_OPTICS = (
    ((.248, .275, .111), (-.85280, .52223, -.00182), (-.04530, -.07049, .99648), 43.2),
    ((.0425, .3255, .5294), (-.99314, -.09882, .06248), (.11688, -.85156, .51107), 43.3),
)
# The Innomaker view keeps the fixed jaw on the image right and the moving jaw
# on the left. This local mount shift aligns both tip silhouettes while the
# camera orientation and 65-degree vertical field of view remain unchanged.
RECORDED_WRIST_POS_M = np.array([0.042, -0.072, -0.054])
FEATURE_DIM = 352
COLORS = ("red", "yellow", "baby_blue", "white_checker")
TARGET_SLICE = slice(256, 272)
OBJECT_SLICE = slice(272, 336)
WRIST_SLICE = slice(336, 352)
# Coordinates are centered on the calibrated work area, not on any object.
WORLD_CENTER = np.array([0.235, 0.0, 0.04])
WORLD_SCALE = np.array([0.10, 0.10, 0.20])


def _canonical(color: str | None) -> str | None:
    if color is None or color == "auto":
        return None
    aliases = {"blue": "baby_blue", "baby blue": "baby_blue", "white": "white_checker"}
    value = aliases.get(color, color)
    if value not in COLORS:
        msg = f"Unknown target color {color!r}"
        raise ValueError(msg)
    return value


def color_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Classify visible plastic by chromaticity, including unmarked white faces.

    Returns:
        One Boolean seed mask for each canonical color.
    """
    image = np.asarray(rgb, dtype=np.float32) / 255
    red, green, blue = image.transpose(2, 0, 1)
    maximum, minimum = image.max(axis=-1), image.min(axis=-1)
    # Ratios retain shaded plastic and reject the orange plate. Yellow remains
    # ambiguous with robot paint; depth, workspace, and object shape resolve it.
    return {
        "red": (red > 1.55 * green + 0.025) & (red > 1.45 * blue + 0.025) & (red > 0.15),
        "yellow": (green > 0.53 * red)
        & (green < 1.12 * red)
        & (red > 1.55 * blue + 0.05)
        & (green > 1.8 * blue + 0.025)
        & (red > 0.22),
        "baby_blue": (blue > 1.25 * red + 0.025) & (green > 1.20 * red) & (blue > 0.20),
        "white_checker": (maximum - minimum < 0.20 * np.maximum(maximum, 0.1)) & (minimum > 0.31),
    }


def wrist_contour(
    rgb: np.ndarray,
    color: str | None,
    center: np.ndarray | None = None,
    radius: float = 27.0,
    *,
    recorded: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a simple target-color silhouette and 16 image shape measurements.

    A projected, camera-derived track chooses among matching contours. White
    plastic uses neutral brightness, so a checker marking is never required.
    The optional center is a pixel coordinate computed from calibration and FK.
    """
    image = np.asarray(rgb, dtype=np.float32) / 255
    height, width = image.shape[:2]
    features = np.zeros(len(WRIST_FEATURE_NAMES), dtype=np.float32)
    if color is None:
        return np.zeros((height, width), dtype=bool), features
    if recorded and color == "red":
        # The webcam renders red plastic magenta and the orange plate pink.
        # Their blue-minus-green separation persists as auto exposure changes.
        red, green, blue = image.transpose(2, 0, 1)
        magenta = (red - green > .13) & (red - blue > .055) & (blue - green > .32 * (red - green))
        strong = magenta & (green < .51 * red)
        # A high-chroma core anchors the component. Recover its softly focused
        # boundary without growing through the similarly colored orange plate.
        cores, _ = ndimage.label(strong)
        supported = strong & (np.bincount(cores.ravel())[cores] >= 4)
        seeds = magenta & ndimage.binary_dilation(supported, iterations=1)
    else:
        seeds = color_masks(wrist_reference_rgb(rgb) if recorded else rgb)[color]
    yy, xx = np.mgrid[:height, :width]
    if center is not None:
        seeds &= (xx - center[0]) ** 2 + (yy - center[1]) ** 2 < radius**2
    value = image.max(axis=-1)
    highlights = (value > 0.72) & (image.min(axis=-1) > 0.55)
    mask = seeds | (highlights & ndimage.binary_dilation(seeds, iterations=2))
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask))
    labels, count = ndimage.label(mask)
    if not count:
        return np.zeros_like(mask), features
    best_score, best = -np.inf, 0
    for index in range(1, count + 1):
        y, x = np.nonzero(labels == index)
        if len(x) < 5 or len(x) > 0.75 * height * width:
            continue
        distance = 0.0 if center is None else np.linalg.norm(np.array([x.mean(), y.mean()]) - center)
        score = np.sqrt(len(x)) - 0.35 * distance
        if score > best_score:
            best_score, best = score, index
    if not best:
        return np.zeros_like(mask), features
    mask = labels == best
    y, x = np.nonzero(mask)
    area = len(x)
    boundary = mask & ~ndimage.binary_erosion(mask)
    perimeter = int(boundary.sum())
    points = np.column_stack((x, y))
    values, vectors = np.linalg.eigh(np.cov(points.T))
    angle = np.arctan2(vectors[1, -1], vectors[0, -1])
    elongation = np.sqrt(max(values[-1], 1e-6) / max(values[0], 1e-6))
    bbox_area = (x.max() - x.min() + 1) * (y.max() - y.min() + 1)
    solidity = area / bbox_area
    gradient = np.hypot(ndimage.sobel(value, axis=0), ndimage.sobel(value, axis=1))
    edge = float(np.clip(gradient[boundary] / 0.6, 0, 1).mean())
    border = (x <= 1) | (x >= width - 2) | (y <= 1) | (y >= height - 2)
    compactness = min(4 * np.pi * area / max(perimeter**2, 1), 1.0)
    confidence = min(area / 25, 1) * np.sqrt(solidity * compactness) * (0.4 + 0.6 * edge)
    confidence *= 1 - 0.6 * border.mean()
    red, green, _blue = image.transpose(2, 0, 1)
    features[:] = [
        confidence,
        2 * x.mean() / (width - 1) - 1,
        2 * y.mean() / (height - 1) - 1,
        (x.max() - x.min() + 1) / width,
        (y.max() - y.min() + 1) / height,
        area / (height * width),
        perimeter / (2 * (height + width)),
        solidity,
        min(elongation / 5, 1),
        np.sin(2 * angle),
        np.cos(2 * angle),
        (red - green)[mask].mean(),
        highlights[mask].mean(),
        value[mask].mean(),
        edge,
        border.mean(),
    ]
    return mask, features


@dataclass
class Detection:
    """A colored compact surface reconstructed exclusively from camera pixels."""

    color: str
    xyz: np.ndarray
    extent: np.ndarray
    confidence: float
    support: int
    yaw: float


@dataclass
class OpticalFrame:
    """Calibrated optical rays, with the same -Z convention as depth_geometry."""

    origin: np.ndarray
    rays: np.ndarray

    @classmethod
    def from_values(cls, values: dict[str, Any], height: int, width: int) -> OpticalFrame:
        """Construct world rays from fixed installation calibration.

        Returns:
            The optical origin and one world ray per image pixel.
        """
        fx, fy, cx, cy = values["intrinsics_fx_fy_cx_cy"]
        row, col = np.mgrid[:height, :width]
        local = np.stack(((col - cx) / fx, -(row - cy) / fy, -np.ones_like(row)), axis=-1)
        rotation = np.asarray(values["rotation_world_from_camera"])
        return cls(np.asarray(values["position_world_m"]), local @ rotation.T)

    def points(self, depth: np.ndarray) -> np.ndarray:
        """Unproject measured metric depth without any simulator object state.

        Returns:
            World XYZ points with the depth image's height and width.
        """
        return self.origin + depth[..., None] * self.rays


class PlateFeatures:
    """Per-episode target identity and obstacle features from calibrated cameras."""

    def __init__(
        self,
        model: mujoco.MjModel,
        calibration: dict[str, Any],
        depth_size: tuple[int, int] | None = None,
        depth_cameras: tuple[str, str] | None = None,
        wrist_size: tuple[int, int] | None = None,
        *,
        recorded: bool = False,
    ) -> None:
        """Allocate independent encoder FK and tracking history."""
        import mujoco

        self._mj = mujoco
        self._model = model
        self._fk = mujoco.MjData(model)
        depth_size = depth_size or (RECORDED_DEPTH_SIZE if recorded else DEPTH_SIZE)
        wrist_size = wrist_size or (RECORDED_WRIST_SIZE if recorded else WRIST_SIZE)
        if depth_cameras is None:
            depth_cameras = (
                RECORDED_DEPTH_CAMERAS if all(n in calibration for n in RECORDED_DEPTH_CAMERAS) else DEPTH_CAMERAS
            )
        self.frames = [OpticalFrame.from_values(calibration[name], *depth_size) for name in depth_cameras]
        self._wrist_id = model.camera("wrist_rgb").id
        self._tip_ids = [model.geom(name).id for name in ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")]
        self._wrist_intrinsics = np.asarray(calibration["wrist_rgb"]["intrinsics_fx_fy_cx_cy"])
        self.depth_size = depth_size
        self.wrist_size = wrist_size
        self.recorded = recorded
        self.reset()

    def reset(self) -> None:
        """Clear identity memory; call once when this environment starts an episode."""
        self.target: Detection | None = None
        self.color: str | None = None
        self.lost = 0
        self._last_jaw: np.ndarray | None = None
        self._last_mount: np.ndarray | None = None
        self.acquisition_ok = False
        self.ambiguous = False
        self.focus_scores: dict[str, float] = {}
        self._anchor: np.ndarray | None = None
        self.last_detections: list[Detection] = []
        self.last_wrist_mask = np.zeros(self.wrist_size, dtype=bool)

    def jaw_midpoint(self, joints: np.ndarray) -> np.ndarray:
        """Evaluate robot CAD FK using only the six measured robot encoders.

        Returns:
            Measured jaw midpoint in world metres.

        Raises:
            ValueError: The encoder vector does not contain six joint values.
        """
        joints = np.asarray(joints, dtype=float)
        if joints.shape != (6,):
            msg = "joints must contain six measured robot encoders"
            raise ValueError(msg)
        self._fk.qpos[:6] = joints
        self._mj.mj_kinematics(self._model, self._fk)
        self._mj.mj_camlight(self._model, self._fk)
        return self._fk.geom_xpos[self._tip_ids].mean(axis=0).copy()

    def cue_from_joints(self, joints: np.ndarray) -> np.ndarray:
        """Return initial hover XY measured by robot encoders, without object truth.

        Returns:
            Measured jaw XY at the initial hover.
        """
        return self.jaw_midpoint(joints)[:2]

    def _detect(self, packet: dict[str, np.ndarray]) -> list[Detection]:
        detections: list[Detection] = []
        red_clouds: list[np.ndarray] = []
        for frame, depth, rgb in zip(self.frames, packet["depth"], packet["depth_rgb"], strict=True):
            points = frame.points(depth)
            x, y, z = points.transpose(2, 0, 1)
            valid = np.isfinite(depth) & (depth > 0.025) & (depth < 1.2)
            roi = valid & (x > 0.11) & (x < 0.39) & (np.abs(y) < 0.16) & (z > 0.008) & (z < 0.31)
            for color, seeds in color_masks(rgb).items():
                if color == "red":
                    red_clouds.append(points[seeds & roi])
                    continue
                mask = seeds & roi
                # Fill small optical holes only within the valid measured ROI.
                labels, count = ndimage.label(mask)
                for index in range(1, count + 1):
                    cloud = points[labels == index]
                    if len(cloud) < 5:
                        continue
                    lo, hi = np.quantile(cloud, [0.04, 0.96], axis=0)
                    extent = hi - lo
                    # A 32 mm brick can rotate and show studs; long robot links
                    # and broad neutral backgrounds fail this metric shape test.
                    if extent.max() > 0.065 or extent[:2].max() < 0.010 or extent.sum() < 0.020:
                        continue
                    center = (lo + hi) * 0.5
                    # Lifted yellow robot components are rejected outside the
                    # jaw neighborhood below; tabletop candidates stay usable.
                    covariance = np.cov(cloud[:, :2].T)
                    _, axes = np.linalg.eigh(covariance)
                    yaw = float(np.arctan2(axes[1, -1], axes[0, -1]))
                    confidence = float(min(len(cloud) / 32, 1) * min(extent[:2].max() / 0.022, 1))
                    detections.append(Detection(color, center, extent, confidence, len(cloud), yaw))
        if red_clouds:
            detections.extend(self._red_instances(np.concatenate(red_clouds)))
        # Associate the two views by measured proximity, never by simulated slot.
        merged: list[Detection] = []
        for item in sorted(detections, key=lambda detection: -detection.support):
            match = next(
                (
                    other
                    for other in merged
                    if other.color == item.color and np.linalg.norm(other.xyz - item.xyz) < 0.023
                ),
                None,
            )
            if match is None:
                merged.append(item)
            else:
                total = match.support + item.support
                match.xyz = (match.xyz * match.support + item.xyz * item.support) / total
                match.extent = np.maximum(match.extent, item.extent)
                match.confidence = max(match.confidence, item.confidence)
                match.support = total
        return merged

    @staticmethod
    def _red_instances(cloud: np.ndarray) -> list[Detection]:
        """Separate up to three red bricks using their metric visible surfaces.

        The inventory bounds the count. The smallest partition that fits known
        brick dimensions is used, so occlusion does not force three detections.
        This resolves same-color image regions connected by projection overlap.

        Returns:
            Up to three supported compact red surfaces.
        """
        if len(cloud) < 8:
            return []
        labels = np.zeros(len(cloud), dtype=int)
        for count in range(1, 4):
            centers = [cloud[np.argmin(cloud[:, 0])]]
            for _ in range(count - 1):
                distance = np.min(np.linalg.norm(cloud[:, None] - np.asarray(centers), axis=-1), axis=1)
                centers.append(cloud[np.argmax(distance)])
            centers_array = np.asarray(centers)
            for _ in range(12):
                labels = np.argmin(np.linalg.norm(cloud[:, None] - centers_array, axis=-1), axis=1)
                new_centers = np.array([
                    cloud[labels == index].mean(axis=0) if np.any(labels == index) else centers_array[index]
                    for index in range(count)
                ])
                if np.max(np.abs(new_centers - centers_array)) < 0.0001:
                    break
                centers_array = new_centers
            spans = [
                np.ptp(np.quantile(cloud[labels == index], [0.04, 0.96], axis=0), axis=0)
                for index in range(count)
                if np.count_nonzero(labels == index) >= 5
            ]
            if spans and max(span.max() for span in spans) < 0.046:
                break
        results = []
        for index in range(count):
            part = cloud[labels == index]
            if len(part) < 8:
                continue
            lo, hi = np.quantile(part, [0.04, 0.96], axis=0)
            extent = hi - lo
            if extent.max() > 0.065 or extent[:2].max() < 0.010:
                continue
            _, axes = np.linalg.eigh(np.cov(part[:, :2].T))
            yaw = float(np.arctan2(axes[1, -1], axes[0, -1]))
            results.append(Detection("red", (lo + hi) * 0.5, extent, min(len(part) / 40, 1), len(part), yaw))
        return results

    def _focus(
        self,
        packet: dict[str, np.ndarray],
        xy: np.ndarray,
        color: str | None,
        predicted_xyz: np.ndarray | None = None,
        max_z: float | None = None,
    ) -> Detection | None:
        """Resolve overlapping silhouettes in metric space around a measured cue.

        Connected red silhouettes can contain several touching bricks. A local
        calibrated support window isolates the selected brick without assigning
        instance IDs, and naturally supports a different cue on identical pixels.

        Returns:
            The supported color and surface location, or None when absent.
        """
        clouds: dict[str, list[np.ndarray]] = {name: [] for name in COLORS}
        for frame, depth, rgb in zip(self.frames, packet["depth"], packet["depth_rgb"], strict=True):
            points = frame.points(depth)
            distance = np.linalg.norm(points[..., :2] - xy, axis=-1)
            roi = np.isfinite(depth) & (distance < 0.025) & (points[..., 2] > 0.008)
            if predicted_xyz is None:
                roi &= points[..., 2] < 0.045
            else:
                roi &= np.linalg.norm(points - predicted_xyz, axis=-1) < 0.040
            if max_z is not None:
                roi &= points[..., 2] < max_z
            for name, mask in color_masks(rgb).items():
                if color is None or color == name:
                    clouds[name].append(points[roi & mask])
        winner: tuple[float, Detection] | None = None
        self.focus_scores = {}
        for name, pieces in clouds.items():
            if not pieces:
                continue
            cloud = np.concatenate(pieces)
            if len(cloud) < 5:
                continue
            distance = np.linalg.norm(cloud[:, :2] - xy, axis=-1)
            weights = np.exp(-0.5 * (distance / 0.011) ** 2)
            support = float(weights.sum())
            if support < 3.5:
                continue
            # Exclude a sliver of a neighboring object that enters the outside
            # of the search disk, but has no measured surface near its center.
            if np.count_nonzero(distance < 0.016) < 4:
                continue
            lo, hi = np.quantile(cloud, [0.04, 0.96], axis=0)
            center = np.average(cloud, weights=weights, axis=0)
            extent = hi - lo
            if extent[:2].max() < 0.009 or extent.sum() < 0.017:
                continue
            covariance = np.cov(cloud[:, :2].T, aweights=weights)
            _, axes = np.linalg.eigh(covariance)
            yaw = float(np.arctan2(axes[1, -1], axes[0, -1]))
            self.focus_scores[name] = support
            candidate = Detection(name, center, extent, min(support / 20, 1), len(cloud), yaw)
            if winner is None or support > winner[0]:
                winner = support, candidate
        scores = sorted(self.focus_scores.values(), reverse=True)
        self.ambiguous = len(scores) > 1 and scores[1] > 0.80 * scores[0]
        return None if winner is None else winner[1]

    @staticmethod
    def _height_ceiling(color: str | None, observed_z: float, jaw_z: float, *, attached: bool) -> float | None:
        """Bound target pixels by table or known brick radius around measured jaws.

        Returns:
            A metric upper depth-point height, or None for unrestricted colors.
        """
        if not attached and observed_z < 0.055:
            return 0.045
        if color == "yellow":
            return jaw_z + 0.025
        return None

    def features(
        self,
        packet: dict[str, np.ndarray],
        cue_color: str | None,
        cue_xy: np.ndarray,
        joints: np.ndarray,
    ) -> np.ndarray:
        """Encode one observation and update this episode's color/position track.

        Initial identity is the closest visible compact object to the measured
        hover XY. ``None``/``auto`` infers its color from registered RGB. After
        acquisition, matching uses the previous camera track and measured jaw
        motion. Invalid camera frames retain a decaying last observation.

        Returns:
            A finite 352-dimensional camera and target-tracking feature vector.

        Raises:
            ValueError: Images are batched or the measured XY cue is invalid.
        """
        if self.recorded:
            packet = student_camera_packet(packet, self.depth_size, self.wrist_size)
        depth = np.asarray(packet["depth"], dtype=np.float32)
        if depth.shape != (2, *self.depth_size):
            msg = "features accepts a single environment; allocate one extractor per episode"
            raise ValueError(msg)
        cue_xy = np.asarray(cue_xy, dtype=float)
        if cue_xy.shape != (2,) or not np.isfinite(cue_xy).all():
            msg = "cue_xy must be a finite measured XY pair"
            raise ValueError(msg)
        jaw = self.jaw_midpoint(joints)
        closed_encoders = np.asarray(joints).copy()
        closed_encoders[5] = 0.16
        mount = self.jaw_midpoint(closed_encoders)
        requested = _canonical(cue_color)
        if requested is not None and self.color is None:
            self.color = requested
        detections = self._detect(packet)
        # Yellow paint above the work surface must coincide with a compact
        # moving target track. Otherwise wrist/arm surfaces are not candidates.
        detections = [
            item
            for item in detections
            if item.color != "yellow"
            or item.xyz[2] < 0.065
            or (self.target is not None and self.color == "yellow" and np.linalg.norm(item.xyz - jaw) < 0.060)
        ]
        self.last_detections = detections
        old = self.target
        if old is None:
            selected = self._focus(packet, cue_xy, self.color)
            self.acquisition_ok = bool(
                selected is not None
                and not self.ambiguous
                and selected.confidence >= 0.25
                and selected.support >= 8
                and np.linalg.norm(selected.xyz[:2] - cue_xy) < 0.022
                and selected.xyz[2] < jaw[2] + 0.003,
            )
            if not self.acquisition_ok:
                selected = None
        else:
            prediction = self._anchor.copy()
            attached = joints[5] < 0.35 or old.xyz[2] > 0.055
            if attached and self._last_mount is not None and np.linalg.norm(old.xyz - self._last_jaw) < 0.065:
                prediction += mount - self._last_mount
            ceiling = self._height_ceiling(self.color, old.xyz[2], jaw[2], attached=attached)
            selected = self._focus(packet, prediction[:2], self.color, prediction, ceiling)
            eligible = [
                item for item in detections if item.color == self.color and (ceiling is None or item.xyz[2] < ceiling)
            ]
            whole = min(eligible, key=lambda item: np.linalg.norm(item.xyz - prediction), default=None)
            # Complete airborne silhouettes stabilize the visible-face offset.
            # On the table, the metric cue window preserves the selected red
            # even when several silhouettes overlap in image coordinates.
            gate = 0.030 if prediction[2] > 0.055 else 0.0
            if whole is not None and np.linalg.norm(whole.xyz - prediction) < gate:
                selected = whole
            if selected is not None and np.linalg.norm(selected.xyz - prediction) > 0.035:
                selected = None
        result = np.zeros(FEATURE_DIM, dtype=np.float32)
        result[:256] = pool_depth(depth, valid_only=self.recorded).reshape(-1)
        if selected is not None:
            self.target, self.color, self.lost = selected, selected.color, 0
            self._anchor = np.r_[cue_xy, selected.xyz[2]] if old is None else prediction
            self._anchor[2] = selected.xyz[2]
        else:
            self.lost += 1
            if old is not None:
                self._anchor = prediction
        wrist_radius = 27.0
        if self.target is not None:
            target = self.target
            velocity = np.zeros(3) if old is None or selected is None else (target.xyz - old.xyz) / WORLD_SCALE
            result[TARGET_SLICE] = np.r_[
                target.confidence * 0.85**self.lost,
                (target.xyz - WORLD_CENTER) / WORLD_SCALE,
                velocity,
                np.sin(2 * target.yaw),
                np.cos(2 * target.yaw),
                float(selected is not None),
                min(self.lost / 20, 1),
                np.linalg.norm(target.xyz[:2] - cue_xy) / 0.15,
                min(target.support / 100, 1),
                target.extent / WORLD_SCALE,
            ]
            wrist_rotation = self._fk.cam_xmat[self._wrist_id].reshape(3, 3)
            wrist_origin = self._fk.cam_xpos[self._wrist_id]
            optical = (target.xyz - wrist_origin) @ wrist_rotation
            fx, fy, cx, cy = self._wrist_intrinsics
            center = (
                None
                if optical[2] >= -0.01
                else np.array([fx * optical[0] / -optical[2] + cx, -fy * optical[1] / -optical[2] + cy])
            )
            if center is not None:
                wrist_radius = float(np.clip(fx * 0.032 / -optical[2], 6, 27))
        else:
            center = None
        self.last_wrist_mask, result[WRIST_SLICE] = wrist_contour(
            packet["wrist_rgb"],
            self.color if center is not None else None,
            center,
            wrist_radius,
            recorded=self.recorded,
        )
        ordered = sorted(detections, key=lambda item: np.linalg.norm(item.xyz[:2] - cue_xy))[:8]
        for index, item in enumerate(ordered):
            onehot = np.eye(4)[COLORS.index(item.color)]
            result[272 + 8 * index : 280 + 8 * index] = np.r_[
                item.confidence,
                (item.xyz - WORLD_CENTER) / WORLD_SCALE,
                onehot,
            ]
        self._last_jaw = jaw
        self._last_mount = mount
        return np.nan_to_num(result, copy=False)


class PlateCameras:
    """Persistent two depth/registered-color cameras and wrist RGB camera."""

    feature_dim = FEATURE_DIM

    def __init__(
        self,
        scene: Path | str,
        *,
        depth_size: tuple[int, int] | None = None,
        wrist_size: tuple[int, int] | None = None,
        recorded: bool = False,
    ) -> None:
        """Load the optical installation and allocate reusable render contexts.

        Raises:
            ValueError: Depth dimensions cannot be pooled into eight rows/columns.
        """
        import mujoco

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(Path(scene).resolve()))
        self.data = mujoco.MjData(self.model)
        self.depth_cameras = (
            RECORDED_DEPTH_CAMERAS
            if all(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name) >= 0
                for name in RECORDED_DEPTH_CAMERAS
            )
            else DEPTH_CAMERAS
        )
        if recorded:
            self._aim_recorded_cameras()
            self.model.camera("wrist_rgb").pos[:] = RECORDED_WRIST_POS_M
        depth_size = depth_size or (RECORDED_DEPTH_SIZE if recorded else DEPTH_SIZE)
        wrist_size = wrist_size or (RECORDED_WRIST_SIZE if recorded else WRIST_SIZE)
        self.depth_size, self.wrist_size = depth_size, wrist_size
        self.recorded = recorded
        if recorded:
            # Diffuse indoor light reaches the shaded side of the white gripper.
            self.model.vis.headlight.ambient[:] = .36
        if any(size % 8 for size in depth_size):
            msg = "Depth dimensions must be divisible by eight"
            raise ValueError(msg)
        self._option = mujoco.MjvOption()
        self._option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self._option.sitegroup[:] = 0
        render_scale = 2 if recorded else 1
        self._render_depth_size = tuple(size * render_scale for size in depth_size)
        self._render_wrist_size = tuple(size * render_scale for size in wrist_size)
        self._depth = mujoco.Renderer(
            self.model, height=self._render_depth_size[0], width=self._render_depth_size[1],
        )
        self._depth.enable_depth_rendering()
        self._color = mujoco.Renderer(
            self.model, height=self._render_depth_size[0], width=self._render_depth_size[1],
        )
        self._wrist = mujoco.Renderer(
            self.model, height=self._render_wrist_size[0], width=self._render_wrist_size[1],
        )
        self._mj.mj_forward(self.model, self.data)
        self._calibration = self.calibration()

    def _aim_recorded_cameras(self) -> None:
        """Apply photograph-matched aim on this private optical model only.

        Raises:
            ValueError: The expected yellow plate geom is absent.
        """
        plate_id = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_GEOM, "plate_floor")
        if plate_id < 0:
            msg = "Recorded two-camera scene requires plate_floor"
            raise ValueError(msg)
        self._mj.mj_kinematics(self.model, self.data)
        plate_center = self.data.geom_xpos[plate_id]
        for name, (offset, right, up, fovy) in zip(self.depth_cameras, RECORDED_OPTICS, strict=True):
            camera = self.model.camera(name)
            camera.pos[:] = plate_center + offset
            camera.fovy[0] = fovy
            rotation = np.column_stack((right, up, np.cross(right, up)))
            self._mj.mju_mat2Quat(camera.quat, rotation.ravel())

    def calibration(self) -> dict[str, Any]:
        """Return fixed installation calibration plus the current wrist mount pose.

        Returns:
            Camera world poses and pinhole intrinsics keyed by camera name.
        """
        result = {}
        for name in (*self.depth_cameras, "wrist_rgb"):
            camera = self.model.camera(name)
            height, width = self.wrist_size if name == "wrist_rgb" else self.depth_size
            focal = height / (2 * np.tan(np.deg2rad(camera.fovy[0]) / 2))
            result[name] = {
                "position_world_m": self.data.cam_xpos[camera.id].copy(),
                "rotation_world_from_camera": self.data.cam_xmat[camera.id].reshape(3, 3).copy(),
                "intrinsics_fx_fy_cx_cy": [focal, focal, (width - 1) / 2, (height - 1) / 2],
            }
        return result

    def make_extractor(self) -> PlateFeatures:
        """Create independent tracking history for one environment/episode.

        Returns:
            An extractor with empty identity history and independent robot FK.
        """
        return PlateFeatures(
            self.model, self._calibration, self.depth_size, self.depth_cameras, self.wrist_size,
            recorded=self.recorded,
        )

    def capture(
        self,
        qpos: np.ndarray,
        colors: Sequence[str] | Sequence[Sequence[str]] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Render single/batched poses; simulation state stays inside this boundary.

        Display colors are rendered by ``plate_scene.set_appearance`` and never
        attached to the packet.

        Returns:
            depth [...,2,H,W] metres, depth_rgb [...,2,H,W,3] registered uint8 RGB,
            and wrist_rgb [...,H,W,3].

        Raises:
            ValueError: Poses or per-pose colors have incompatible shapes.
        """
        qpos = np.asarray(qpos, dtype=float)
        if qpos.ndim < 1 or qpos.shape[-1] != self.model.nq:
            msg = f"Expected qpos [...,{self.model.nq}], got {qpos.shape}"
            raise ValueError(msg)
        leading = qpos.shape[:-1]
        poses = qpos.reshape(-1, self.model.nq)
        appearances = None if colors is None else np.asarray(colors).reshape(-1, 6)
        if appearances is not None and len(appearances) not in {1, len(poses)}:
            msg = "colors must contain six colors per captured pose"
            raise ValueError(msg)
        depth = np.empty((len(poses), 2, *self._render_depth_size), dtype=np.float32)
        registered = np.empty((len(poses), 2, *self._render_depth_size, 3), dtype=np.uint8)
        wrist = np.empty((len(poses), *self._render_wrist_size, 3), dtype=np.uint8)
        for index, pose in enumerate(poses):
            if appearances is not None:
                if __package__:
                    from .plate_scene import set_appearance
                else:
                    from plate_scene import set_appearance
                set_appearance(self.model, appearances[min(index, len(appearances) - 1)].tolist())
            self.data.qpos[:] = pose
            self._mj.mj_forward(self.model, self.data)
            for camera_index, camera in enumerate(self.depth_cameras):
                self._depth.update_scene(self.data, camera=camera, scene_option=self._option)
                depth[index, camera_index] = self._depth.render()
                self._color.update_scene(self.data, camera=camera, scene_option=self._option)
                registered[index, camera_index] = self._color.render()
            self._wrist.update_scene(self.data, camera="wrist_rgb", scene_option=self._option)
            wrist[index] = self._wrist.render()
        packet = {
            "depth": depth.reshape(*leading, 2, *self._render_depth_size),
            "depth_rgb": registered.reshape(*leading, 2, *self._render_depth_size, 3),
            "wrist_rgb": wrist.reshape(*leading, *self._render_wrist_size, 3),
        }
        if self.recorded:
            return resize_camera_packet(packet, self.depth_size, self.wrist_size, simulated_optics=True)
        return packet

    def close(self) -> None:
        """Release rendering contexts on their owning thread."""
        self._depth.close()
        self._color.close()
        self._wrist.close()

    def __enter__(self) -> Self:
        """Enter the reusable camera context.

        Returns:
            This camera rig.
        """
        return self

    def __exit__(self, *_args: object) -> None:
        """Release render resources when leaving the context."""
        self.close()


def augment(
    packet: dict[str, np.ndarray],
    profile: str = "reflection",
    seed: int = 0,
    step: int = 0,
) -> dict[str, np.ndarray]:
    """Copy camera pixels with reflection, structured holes, and sensor dropout.

    Seed/step controls sensor noise only and is never returned as a policy input.
    All three streams preserve their single/batched shape. ``blackout`` models
    total loss; ``severe`` also includes temporally correlated per-camera loss.

    Returns:
        Copied camera streams with their original single/batched dimensions.

    Raises:
        ValueError: The sensor profile is unknown.
    """
    if profile == "recorded":
        return recorded_sensor_response(packet, seed, step)
    if profile not in {"clean", "reflection", "severe", "blackout"}:
        msg = f"Unknown sensor profile {profile!r}"
        raise ValueError(msg)
    result = {key: np.asarray(value).copy() for key, value in packet.items()}
    if profile == "clean":
        return result
    depth = result["depth"]
    if profile == "blackout":
        depth[:] = np.nan
        result["depth_rgb"][:] = 0
        result["wrist_rgb"][:] = 0
        return result
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(step), 901]))
    severe = profile == "severe"
    depth += rng.normal(0, 0.0025 if severe else 0.0007, depth.shape).astype(np.float32)
    depth[:] = np.rint(depth / 0.001) * 0.001
    dropout = rng.random(depth.shape) < (0.09 if severe else 0.015)
    frames = dropout.reshape(-1, *depth.shape[-2:])
    for frame in frames:
        height, width = frame.shape
        y, x = rng.integers(0, height), rng.integers(0, width)
        frame[y : y + (15 if severe else 6), x : x + (18 if severe else 9)] = True
    depth[dropout] = np.nan
    for key in ("depth_rgb", "wrist_rgb"):
        rgb = result[key]
        frames_rgb = rgb.reshape(-1, *rgb.shape[-3:])
        for image in frames_rgb:
            height, width = image.shape[:2]
            yy, xx = np.mgrid[:height, :width]
            angle = rng.uniform(-np.pi, np.pi)
            cross = (xx - rng.uniform(0, width)) * np.cos(angle) + (yy - rng.uniform(0, height)) * np.sin(angle)
            glare = np.exp(-0.5 * (cross / rng.uniform(1, 3)) ** 2) * rng.uniform(0.10, 0.4 if severe else 0.25)
            value = image.astype(float) / 255 * rng.uniform(0.55 if severe else 0.82, 1.45 if severe else 1.18)
            value = value * (1 - glare[..., None]) + glare[..., None]
            image[:] = np.rint(np.clip(value, 0, 1) * 255).astype(np.uint8)
    if severe:
        burst_rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(step) // 8, 902]))
        d = depth.reshape(-1, 2, *depth.shape[-2:])
        c = result["depth_rgb"].reshape(-1, 2, *result["depth_rgb"].shape[-3:])
        w = result["wrist_rgb"].reshape(-1, *result["wrist_rgb"].shape[-3:])
        for index in range(len(d)):
            for camera in range(2):
                if burst_rng.random() < 0.12:
                    d[index, camera] = np.nan
                    c[index, camera] = 0
            if burst_rng.random() < 0.12:
                w[index] = 0
    return result
