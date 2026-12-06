# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Measure six brick faces from the fixed inspection camera.

The rectangular faces are measured in the body frame using the extents of
``brick_collision``. Rays must hit rendered brick geometry. Studs count toward
+Z; visible cavity geometry counts toward the -Z aperture. Thus -Z records
an underside view, not exhaustive inspection of every interior wall. Robot
visual meshes and the table can occlude a face; collision-only geoms (groups
3/4) are omitted, matching the rendered view.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees, radians, tan

import mujoco
import numpy as np


FACE_NAMES = ("+x", "-x", "+y", "-y", "+z", "-z")
_AXES = ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))


@dataclass(frozen=True)
class FaceMeasurement:
    """One instantaneous camera observation of one physical brick face."""

    face: str
    normal_dot: float
    in_frame_fraction: float
    unoccluded_fraction: float
    visible_fraction: float
    projected_pixels: float
    visible_pixels: float
    passed: bool
    visible_mask: int = 0


class FaceVisibility:
    """Ray-tested face visibility and stable dwell coverage for one episode.

    ``measure(data)`` is stateless. ``update(data, time=...)`` also advances
    dwell and returns the same measurements. Covered face names are in
    ``covered``; current consecutive seconds are in ``dwell``. Call ``finish``
    after the last sample to close accepted intervals, then ``reset`` between
    episodes. ``time`` defaults to ``data.time``.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        camera: str = "inspection",
        *,
        width: int = 640,
        height: int = 480,
        samples: int = 7,
        min_normal_dot: float = 0.55,
        min_visible_fraction: float = 0.70,
        min_visible_pixels: float = 250.0,
        min_dwell: float = 0.24,
        max_translation: float = 0.004,
        max_rotation_deg: float = 10.0,
        max_sample_gap: float = 0.12,
    ) -> None:
        if width <= 0 or height <= 0 or samples < 2:
            raise ValueError("positive image dimensions and at least two samples required")
        self.model = model
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if self.camera_id < 0:
            raise ValueError(f"camera {camera!r} does not exist")
        self.brick_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "duplo_brick")
        self.box_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "brick_collision")
        if self.brick_id < 0 or self.box_id < 0:
            raise ValueError("model needs duplo_brick and brick_collision")
        self.half_size = np.asarray(model.geom_size[self.box_id], dtype=float).copy()
        self.brick_geoms = frozenset(i for i in range(model.ngeom) if model.geom_bodyid[i] == self.brick_id)
        self.width, self.height, self.samples = width, height, samples
        self.min_normal_dot = min_normal_dot
        self.min_visible_fraction = min_visible_fraction
        self.min_visible_pixels = min_visible_pixels
        self.min_dwell = min_dwell
        self.max_translation = max_translation
        self.max_rotation_deg = max_rotation_deg
        self.max_sample_gap = max_sample_gap
        # MuJoCo geom groups 3 and 4 are collision-only gripper/robot proxies.
        self.geomgroup = np.array([1, 1, 1, 0, 0, 1], dtype=np.uint8)
        grid = (np.arange(samples, dtype=float) + 0.5) * 2 / samples - 1
        self.grid = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
        self.reset()

    def reset(self) -> None:
        """Clear episode coverage and consecutive dwell."""
        self.covered: set[str] = set()
        self.dwell = {face: 0.0 for face in FACE_NAMES}
        self._start_time: dict[str, float] = {}
        self._start_pose: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._last_pass_time: dict[str, float] = {}
        self.intervals: dict[str, list[tuple[float, float]]] = {face: [] for face in FACE_NAMES}
        self._last_time: float | None = None

    def _close_interval(self, face: str) -> None:
        start = self._start_time.pop(face, None)
        end = self._last_pass_time.pop(face, None)
        self._start_pose.pop(face, None)
        if start is not None and end is not None and end - start + 1e-9 >= self.min_dwell:
            self.intervals[face].append((start, end))

    def finish(self) -> dict[str, list[tuple[float, float]]]:
        """Close active holds and return accepted time intervals by face."""
        for face in FACE_NAMES:
            self._close_interval(face)
        return self.intervals

    def _face_points(self, axis: int, sign: int) -> tuple[np.ndarray, np.ndarray]:
        other = [i for i in range(3) if i != axis]
        points = np.zeros((len(self.grid), 3))
        points[:, axis] = sign * self.half_size[axis]
        points[:, other[0]] = self.grid[:, 0] * self.half_size[other[0]]
        points[:, other[1]] = self.grid[:, 1] * self.half_size[other[1]]
        corners = np.zeros((4, 3))
        corners[:, axis] = sign * self.half_size[axis]
        corners[:, other[0]] = np.array([-1, 1, 1, -1]) * self.half_size[other[0]]
        corners[:, other[1]] = np.array([-1, -1, 1, 1]) * self.half_size[other[1]]
        return points, corners

    @staticmethod
    def _clip_polygon(poly: np.ndarray, axis: int, bound: float, keep_above: bool) -> np.ndarray:
        if len(poly) == 0:
            return poly
        out = []
        prev = poly[-1]
        prev_in = (prev[axis] >= bound) if keep_above else (prev[axis] <= bound)
        for point in poly:
            inside = (point[axis] >= bound) if keep_above else (point[axis] <= bound)
            if inside != prev_in:
                fraction = (bound - prev[axis]) / (point[axis] - prev[axis])
                out.append(prev + fraction * (point - prev))
            if inside:
                out.append(point)
            prev, prev_in = point, inside
        return np.asarray(out).reshape(-1, 2)

    def _clipped_area(self, corners_uv: np.ndarray) -> float:
        poly = corners_uv
        for axis, bound, above in ((0, 0, True), (0, self.width, False), (1, 0, True), (1, self.height, False)):
            poly = self._clip_polygon(poly, axis, bound, above)
        if len(poly) < 3:
            return 0.0
        return abs(float(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1)))) / 2

    def measure(self, data: mujoco.MjData) -> dict[str, FaceMeasurement]:
        """Return camera geometry, FOV, ray occlusion, and footprint per face."""
        camera_pos = np.asarray(data.cam_xpos[self.camera_id])
        camera_rot = np.asarray(data.cam_xmat[self.camera_id]).reshape(3, 3)
        brick_pos = np.asarray(data.xpos[self.brick_id])
        brick_rot = np.asarray(data.xmat[self.brick_id]).reshape(3, 3)
        f = self.height / (2 * tan(radians(float(self.model.cam_fovy[self.camera_id])) / 2))

        def project(world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            local = (world - camera_pos) @ camera_rot
            depth = -local[:, 2]
            safe_depth = np.where(np.abs(depth) > 1e-8, depth, 1e-8)
            uv = np.column_stack((
                self.width / 2 + f * local[:, 0] / safe_depth,
                self.height / 2 - f * local[:, 1] / safe_depth,
            ))
            return uv, depth

        result = {}
        for face, (axis, sign) in zip(FACE_NAMES, _AXES, strict=True):
            local_normal = np.zeros(3)
            local_normal[axis] = sign
            normal = brick_rot @ local_normal
            center = brick_pos + brick_rot[:, axis] * sign * self.half_size[axis]
            direction = camera_pos - center
            dot = float(np.dot(normal, direction) / np.linalg.norm(direction))
            if dot <= 0:
                result[face] = FaceMeasurement(face, dot, 0, 0, 0, 0, 0, False)
                continue

            points, corners = self._face_points(axis, sign)
            world = points @ brick_rot.T + brick_pos
            corners_world = corners @ brick_rot.T + brick_pos
            uv, depth = project(world)
            corners_uv, corners_depth = project(corners_world)
            if np.any(corners_depth <= 1e-5):
                area = 0.0  # camera intersects the face; never credit it
            else:
                area = self._clipped_area(corners_uv)
            inside = (
                (depth > 1e-5) & (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)
            )
            in_frame = int(np.count_nonzero(inside))
            visible = 0
            mask = 0
            if dot >= self.min_normal_dot and area > 0:
                geom_id = np.full(1, -1, dtype=np.int32)
                for sample in np.flatnonzero(inside):
                    vec = world[sample] - camera_pos
                    distance = float(np.linalg.norm(vec))
                    ray_length = mujoco.mj_ray(
                        self.model,
                        data,
                        camera_pos,
                        vec / distance,
                        self.geomgroup,
                        1,
                        -1,
                        geom_id,
                    )
                    # +Z studs protrude from the nominal box. On the hollow
                    # underside, visible interior walls can lie deeper than
                    # the nominal -Z aperture. A ray through empty space is
                    # not credited.
                    # Convert the face-normal protrusion/depth to a distance
                    # along this particular oblique camera ray.
                    cosine = max(0.1, -float(vec @ normal) / distance)
                    before = 0.0045 / cosine if face == "+z" else 0.001
                    after = 2 * self.half_size[2] / cosine + 0.001 if face == "-z" else 0.001
                    if int(geom_id[0]) in self.brick_geoms and distance - before <= ray_length <= distance + after:
                        visible += 1
                        mask |= 1 << int(sample)
            total = len(world)
            frame_fraction = in_frame / total
            unoccluded = visible / in_frame if in_frame else 0.0
            visible_fraction = visible / total
            # Uniform face samples estimate what share of clipped quad is clear.
            visible_pixels = area * unoccluded
            passed = (
                dot >= self.min_normal_dot
                and visible_fraction >= self.min_visible_fraction
                and visible_pixels >= self.min_visible_pixels
            )
            result[face] = FaceMeasurement(
                face, dot, frame_fraction, unoccluded, visible_fraction, area, visible_pixels, passed, mask
            )
        return result

    def update(self, data: mujoco.MjData, *, time: float | None = None) -> dict[str, FaceMeasurement]:
        """Advance consecutive stable dwell and persistent episode coverage."""
        now = float(data.time if time is None else time)
        if self._last_time is not None and now < self._last_time:
            raise ValueError("sample times must be nondecreasing; call reset for a new episode")
        gap = now - self._last_time if self._last_time is not None else 0.0
        self._last_time = now
        observations = self.measure(data)
        position = np.asarray(data.xpos[self.brick_id]).copy()
        rotation = np.asarray(data.xmat[self.brick_id]).reshape(3, 3).copy()
        for face, observed in observations.items():
            if not observed.passed:
                self.dwell[face] = 0.0
                self._close_interval(face)
                continue
            start = self._start_pose.get(face)
            if start is not None:
                relative = start[1].T @ rotation
                angle = degrees(acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
                stable = np.linalg.norm(position - start[0]) <= self.max_translation and angle <= self.max_rotation_deg
            else:
                stable = False
            if not stable or gap > self.max_sample_gap:
                self._close_interval(face)
                self._start_time[face] = now
                self._start_pose[face] = (position.copy(), rotation.copy())
            self._last_pass_time[face] = now
            self.dwell[face] = now - self._start_time[face]
            if self.dwell[face] + 1e-9 >= self.min_dwell:
                self.covered.add(face)
        return observations
