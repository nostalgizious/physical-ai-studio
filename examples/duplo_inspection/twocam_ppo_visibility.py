# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Training-only, batched certification of the target's five inspection faces.

This is the GPU equivalent of ``twocam_planner.make_visibility``: 7x7 samples,
normal cosine >= .55, visible fraction >= .70, and >= 1000 visible native RGB
pixels. Rays must first hit the target's *visual* geometry, including its studs;
robot meshes, other bricks, the table and plates occlude it. Collision-only geom
groups 3/4 are excluded, as in ``FaceVisibility``. The projected quad is clipped
to the native 1920x1080 frame, not the student's depth crop or reduced RGB input.

Only instantaneous visibility is returned. Stable dwell, pre-pick gating and
persistent episode coverage belong to the reward. No privileged result belongs
in the student's observations. The finite 49-point occlusion estimate and pinhole
optics intentionally have the same approximations as reference certification.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import warp as wp

if __package__:
    from .twocam_fixed_calibration import FIXED_CAMERAS, NATIVE_SIZE_WH
else:
    from twocam_fixed_calibration import FIXED_CAMERAS, NATIVE_SIZE_WH


FACE_NAMES = ("+z", "+x", "-x", "+y", "-y")
CAMERA_NAMES = ("cam_high", "cam_low")
SAMPLES = 7
MIN_NORMAL_DOT = 0.55
MIN_VISIBLE_FRACTION = 0.70
MIN_VISIBLE_PIXELS = 1000.0
_NFACE = 5
_NSAMPLE = SAMPLES * SAMPLES
_NRAY = len(CAMERA_NAMES) * _NFACE * _NSAMPLE
_Poly = wp.types.matrix(shape=(8, 2), dtype=float)
_Vec6 = wp.types.vector(length=6, dtype=float)


@wp.func
def _project(point: wp.vec3, camera: wp.vec3, rotation: wp.mat33, focal: float) -> wp.vec3:
    local = wp.transpose(rotation) * (point - camera)
    depth = -local[2]
    safe = depth
    if wp.abs(depth) <= 1.0e-8:
        safe = 1.0e-8
    return wp.vec3(960.0 + focal * local[0] / safe, 540.0 - focal * local[1] / safe, depth)


@wp.func
def _clipped_area(corners: _Poly) -> float:
    """Sutherland-Hodgman clipping; a clipped convex quad has <= 8 vertices."""
    poly = corners
    count = int(4)
    for boundary in range(4):
        output = _Poly()
        out_count = int(0)
        axis = boundary // 2
        bound = float(0.0)
        if boundary == 1:
            bound = 1920.0
        elif boundary == 3:
            bound = 1080.0
        above = boundary % 2 == 0
        for i in range(count):
            previous = (i + count - 1) % count
            prev_inside = poly[previous, axis] >= bound
            inside = poly[i, axis] >= bound
            if not above:
                prev_inside = poly[previous, axis] <= bound
                inside = poly[i, axis] <= bound
            if inside != prev_inside:
                fraction = (bound - poly[previous, axis]) / (poly[i, axis] - poly[previous, axis])
                for j in range(2):
                    output[out_count, j] = poly[previous, j] + fraction * (poly[i, j] - poly[previous, j])
                out_count += 1
            if inside:
                for j in range(2):
                    output[out_count, j] = poly[i, j]
                out_count += 1
        poly = output
        count = out_count
    area = float(0.0)
    for i in range(count):
        j = (i + 1) % count
        area += poly[i, 0] * poly[j, 1] - poly[i, 1] * poly[j, 0]
    return wp.abs(area) * 0.5


@wp.kernel
def _prepare_rays(
    body: int,
    camera_ids: wp.array[int],
    points: wp.array2d[wp.vec3],
    focal: wp.array[float],
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    cam_xpos: wp.array2d[wp.vec3],
    cam_xmat: wp.array2d[wp.mat33],
    origins: wp.array2d[wp.vec3],
    directions: wp.array2d[wp.vec3],
    distances: wp.array2d[float],
    in_frame: wp.array2d[int],
):
    world, ray = wp.tid()
    camera_index = ray // wp.static(_NFACE * _NSAMPLE)
    face = (ray // wp.static(_NSAMPLE)) % wp.static(_NFACE)
    sample = ray % wp.static(_NSAMPLE)
    camera = camera_ids[camera_index]
    origin = cam_xpos[world, camera]
    point = xpos[world, body] + xmat[world, body] * points[face, sample]
    delta = point - origin
    distance = wp.length(delta)
    direction = delta / wp.max(distance, 1.0e-8)
    projected = _project(point, origin, cam_xmat[world, camera], focal[camera_index])
    inside = projected[2] > 1.0e-5
    inside = inside and projected[0] >= 0.0 and projected[0] < 1920.0
    inside = inside and projected[1] >= 0.0 and projected[1] < 1080.0
    origins[world, ray] = origin
    directions[world, ray] = direction
    distances[world, ray] = distance
    in_frame[world, ray] = int(inside)


@wp.kernel
def _qualify_faces(
    body: int,
    camera_ids: wp.array[int],
    local_normals: wp.array[wp.vec3],
    centers: wp.array[wp.vec3],
    corners: wp.array2d[wp.vec3],
    target_geoms: wp.array[int],
    focal: wp.array[float],
    xpos: wp.array2d[wp.vec3],
    xmat: wp.array2d[wp.mat33],
    cam_xpos: wp.array2d[wp.vec3],
    cam_xmat: wp.array2d[wp.mat33],
    directions: wp.array2d[wp.vec3],
    distances: wp.array2d[float],
    in_frame: wp.array2d[int],
    hit_distance: wp.array2d[float],
    hit_geom: wp.array2d[int],
    passed: wp.array3d[wp.bool],
    normal_dot: wp.array3d[float],
    visible_fraction: wp.array3d[float],
    visible_pixels: wp.array3d[float],
):
    world, camera_index, face = wp.tid()
    camera = camera_ids[camera_index]
    rotation = xmat[world, body]
    position = xpos[world, body]
    origin = cam_xpos[world, camera]
    normal = rotation * local_normals[face]
    toward_camera = wp.normalize(origin - (position + rotation * centers[face]))
    dot = wp.dot(normal, toward_camera)
    area = float(0.0)
    visible = int(0)
    framed = int(0)
    if dot >= wp.static(MIN_NORMAL_DOT):
        polygon = _Poly()
        positive_depth = bool(True)
        for corner in range(4):
            uvz = _project(position + rotation * corners[face, corner], origin,
                           cam_xmat[world, camera], focal[camera_index])
            polygon[corner, 0] = uvz[0]
            polygon[corner, 1] = uvz[1]
            positive_depth = positive_depth and uvz[2] > 1.0e-5
        if positive_depth:
            area = _clipped_area(polygon)
        for sample in range(wp.static(_NSAMPLE)):
            ray = (camera_index * wp.static(_NFACE) + face) * wp.static(_NSAMPLE) + sample
            if in_frame[world, ray] != 0:
                framed += 1
                geom = hit_geom[world, ray]
                if geom >= 0:
                    if target_geoms[geom] != 0:
                        before = float(0.001)
                        if face == 0:
                            cosine = wp.max(0.1, -wp.dot(directions[world, ray], normal))
                            before = 0.0045 / cosine
                        distance = distances[world, ray]
                        hit = hit_distance[world, ray]
                        if hit >= distance - before and hit <= distance + 0.001:
                            visible += 1
    fraction = float(visible) / wp.static(float(_NSAMPLE))
    pixels = float(0.0)
    if framed > 0:
        pixels = area * float(visible) / float(framed)
    normal_dot[world, camera_index, face] = dot
    visible_fraction[world, camera_index, face] = fraction
    visible_pixels[world, camera_index, face] = pixels
    passed[world, camera_index, face] = (
        dot >= wp.static(MIN_NORMAL_DOT)
        and fraction >= wp.static(MIN_VISIBLE_FRACTION)
        and pixels >= wp.static(MIN_VISIBLE_PIXELS)
    )


class InspectionVisibility:
    """Measure actual target visibility in all ``inner.physics.sim`` worlds.

    ``measure()`` returns a bool tensor ``[N,5]`` in ``FACE_NAMES`` order, true
    when either fixed camera qualifies. ``last_passed_by_camera`` is a live bool
    ``[N,2,5]`` view in ``CAMERA_NAMES`` order; the reward can require
    ``[:,0,0]`` for pre-pick top credit from cam_high. Other ``last_*`` arrays
    expose instantaneous certification diagnostics for training/evaluation only.

    Geometry, mesh BVHs, kernels and ray/output buffers are cached. Each measure
    refits the scene BVH and casts 490 rays per world in one batched launch; it
    does not render images, synchronize to the CPU, or loop over worlds.
    """

    def __init__(self, inner):
        import mujoco_warp as mjw

        self.sim = inner.physics.sim
        self.num_envs = inner.num_envs
        self.device = inner.physics.device
        self._mjw = mjw
        model = self.sim.mj_model
        self._body = model.body("duplo_brick").id
        half_size = np.asarray(model.geom_size[model.geom("brick_collision").id])
        camera_ids = [model.camera(name).id for name in CAMERA_NAMES]
        # Depth scenes replace cam_fovy with an off-centre ROI. Its physical
        # native FOV still comes from the shared calibration, while both camera
        # poses below are always read from the current simulator state.
        fovys = [FIXED_CAMERAS[name][3] if model.cam_sensorsize[cid, 1] > 0 else float(model.cam_fovy[cid])
                 for name, cid in zip(CAMERA_NAMES, camera_ids, strict=True)]
        focal = [NATIVE_SIZE_WH[1] / (2 * math.tan(math.radians(fovy) / 2)) for fovy in fovys]
        grid = (np.arange(SAMPLES, dtype=np.float32) + 0.5) * 2 / SAMPLES - 1
        grid = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
        points, corners, normals, centers = [], [], [], []
        for axis, sign in ((2, 1), (0, 1), (0, -1), (1, 1), (1, -1)):
            other = [i for i in range(3) if i != axis]
            face_points = np.zeros((_NSAMPLE, 3), dtype=np.float32)
            face_points[:, axis] = sign * half_size[axis]
            face_points[:, other] = grid * half_size[other]
            face_corners = np.zeros((4, 3), dtype=np.float32)
            face_corners[:, axis] = sign * half_size[axis]
            face_corners[:, other] = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half_size[other]
            normal = np.zeros(3, dtype=np.float32)
            normal[axis] = sign
            points.append(face_points)
            corners.append(face_corners)
            normals.append(normal)
            centers.append(normal * half_size)
        with wp.ScopedDevice(self.device):
            self._camera_ids = wp.array(camera_ids, dtype=int)
            self._focal = wp.array(focal, dtype=float)
            self._points = wp.array(np.stack(points), dtype=wp.vec3)
            self._corners = wp.array(np.stack(corners), dtype=wp.vec3)
            self._normals = wp.array(np.stack(normals), dtype=wp.vec3)
            self._centers = wp.array(np.stack(centers), dtype=wp.vec3)
            self._target_geoms = wp.array((model.geom_bodyid == self._body).astype(np.int32), dtype=int)
            self._origins = wp.empty((self.num_envs, _NRAY), dtype=wp.vec3)
            self._directions = wp.empty((self.num_envs, _NRAY), dtype=wp.vec3)
            self._distances = wp.empty((self.num_envs, _NRAY), dtype=float)
            self._in_frame = wp.empty((self.num_envs, _NRAY), dtype=int)
            self._hit_distance = wp.empty((self.num_envs, _NRAY), dtype=float)
            self._hit_geom = wp.empty((self.num_envs, _NRAY), dtype=int)
            self._hit_normal = wp.empty((self.num_envs, _NRAY), dtype=wp.vec3)
            self._bodyexclude = wp.full(_NRAY, -1, dtype=int)
            shape = (self.num_envs, len(CAMERA_NAMES), _NFACE)
            self._passed = wp.zeros(shape, dtype=wp.bool)
            self._normal_dot = wp.zeros(shape, dtype=float)
            self._visible_fraction = wp.zeros(shape, dtype=float)
            self._visible_pixels = wp.zeros(shape, dtype=float)
            # BVH-only context: no sensor-sized image buffers or primary rays.
            self._rc = mjw.create_render_context(
                mjm=model, nworld=self.num_envs, cam_active=[False] * model.ncam,
                use_textures=False, use_shadows=False, enabled_geom_groups=[0, 1, 2, 5],
            )
        self.last_passed_by_camera = wp.to_torch(self._passed)
        self.last_normal_dot = wp.to_torch(self._normal_dot)
        self.last_visible_fraction = wp.to_torch(self._visible_fraction)
        self.last_visible_pixels = wp.to_torch(self._visible_pixels)

    @torch.no_grad()
    def measure(self) -> torch.Tensor:
        """Return current qualified visibility; never advance physics or episode state."""
        data = self.sim.wp_data
        common = [data.xpos, data.xmat, data.cam_xpos, data.cam_xmat]
        with wp.ScopedDevice(self.device):
            wp.launch(_prepare_rays, dim=(self.num_envs, _NRAY), inputs=[
                self._body, self._camera_ids, self._points, self._focal, *common,
                self._origins, self._directions, self._distances, self._in_frame,
            ])
            self._mjw.refit_bvh(self.sim.wp_model, data, self._rc)
            self._mjw.rays(
                self.sim.wp_model, data, self._origins, self._directions,
                _Vec6(-1, -1, -1, 0, 0, -1), True, self._bodyexclude,
                self._hit_distance, self._hit_geom, self._hit_normal, rc=self._rc,
            )
            wp.launch(_qualify_faces, dim=(self.num_envs, len(CAMERA_NAMES), _NFACE), inputs=[
                self._body, self._camera_ids, self._normals, self._centers, self._corners,
                self._target_geoms, self._focal, *common, self._directions, self._distances,
                self._in_frame, self._hit_distance, self._hit_geom, self._passed,
                self._normal_dot, self._visible_fraction, self._visible_pixels,
            ])
        return self.last_passed_by_camera.any(dim=1)
