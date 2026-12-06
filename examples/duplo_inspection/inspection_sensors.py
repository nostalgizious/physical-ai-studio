# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Pixel-only depth and wrist RGB observations for inspection distillation.

``capture`` is the simulation/hardware boundary. A real camera driver can return
the same two metric depth arrays and RGB array; ``encode`` and ``augment`` never
inspect a MuJoCo model, brick pose, segmentation image, or geometry identifier.
Use ``MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1`` for CPU-rendered training captures.
The wrist detector is calibrated to the red brick and excludes the yellow arm.
Other target colors require camera color calibration and detector revalidation.
"""

# This standalone calibrated example keeps numeric imaging thresholds together
# and loads MuJoCo lazily so native image encoding needs no simulation context.
# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, too-many-locals, import-outside-top-level]

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Self
from xml.etree import ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import] -- trusted local MJCF assets

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

DEPTH_SIZE = (48, 64)
WRIST_SIZE = (64, 64)
DEPTH_CAMERAS = ("inspection", "depth_aux")
FEATURE_DIM = 272
PROFILES = ("clean", "reflection", "severe", "blackout")
DEPTH_RANGE_M = (0.025, 1.2)
WRIST_FEATURE_NAMES = (
    "confidence",
    "center_x",
    "center_y",
    "width",
    "height",
    "area",
    "perimeter",
    "solidity",
    "elongation",
    "sin_2angle",
    "cos_2angle",
    "red_chroma",
    "highlight_fraction",
    "brightness",
    "edge_support",
    "border_fraction",
)


def _look_at(position: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> str:
    """Return MuJoCo camera right/up axes for an optical -Z view."""
    forward = np.asarray(target, dtype=float) - position
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0]) if up is None else up
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return " ".join(f"{x:.10g}" for x in np.r_[right, np.cross(right, forward)])


def write_sensor_scene(source: Path, output: Path, *, glossy: bool = False) -> Path:
    """Add only optical cameras, preserving the source scene's dynamics.

    The primary right camera is copied exactly. The auxiliary view is also on
    the robot's right (-Y), with a 23 cm horizontal baseline. The wrist optical
    frame bolts to the existing gripper camera bracket and looks at the jaws.
    Asset paths are rebased when the derived file lives in another directory.

    Returns:
        Absolute path of the written camera-only scene variant.

    Raises:
        ValueError: The output overwrites the source or required mounts are absent.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        msg = "The sensor scene must be a separate derived file"
        raise ValueError(msg)
    root = ET.parse(source).getroot()  # ruff: ignore[suspicious-xml-element-tree-usage] -- trusted local MJCF assets
    world = root.find("worldbody")
    if world is None or world.find("camera[@name='inspection']") is None:
        msg = "Expected the fixed inspection camera in the source scene"
        raise ValueError(msg)
    if glossy:
        asset = root.find("asset")
        visible_brick = world.find(".//geom[@name='duplo_visual']")
        if asset is None or visible_brick is None:
            msg = "The glossy optical variant requires the visible brick mesh"
            raise ValueError(msg)
        ET.SubElement(asset, "material", name="glossy_plastic", rgba="0.82 0.12 0.07 1",
                      specular="1", shininess="0.24")
        visible_brick.set("material", "glossy_plastic")
        ET.SubElement(world, "light", name="oblique_inspection_light", directional="true",
                      pos="0.55 -0.45 0.32", dir="-0.50 0.75 -0.42", diffuse="0.25 0.25 0.25",
                      specular="1 1 1", castshadow="false")
        ET.SubElement(world, "light", name="overhead_inspection_light", directional="true",
                      pos="0.01 0.08 0.50", dir="0.38 -0.33 -0.86", diffuse="0.12 0.12 0.12",
                      specular="0.82 0.82 0.82", castshadow="false")
    compiler = root.find("compiler")
    asset_base = source.parent
    mesh_base = asset_base / compiler.get("meshdir", "") if compiler is not None else asset_base
    texture_base = asset_base / compiler.get("texturedir", "") if compiler is not None else asset_base
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)
    for element in root.findall("./asset/*[@file]"):
        base = texture_base if element.tag == "texture" else mesh_base
        element.set("file", os.path.relpath(base / element.get("file", ""), output.parent))
    for camera in root.iter("camera"):
        if camera.get("name") in {"depth_aux", "wrist_rgb"}:
            msg = "Source already contains derived sensor cameras"
            raise ValueError(msg)
    position = np.array([0.11, -0.26, 0.23])
    ET.SubElement(
        world,
        "camera",
        name="depth_aux",
        pos="0.11 -0.26 0.23",
        fovy="45",
        xyaxes=_look_at(position, np.array([0.235, 0.0, 0.105])),
    )
    bracket = world.find(".//body[@name='camera_mount']")
    if bracket is None:
        msg = "Expected SO101 gripper camera_mount body"
        raise ValueError(msg)
    position = np.array([0.003, -0.065, -0.045])
    ET.SubElement(
        bracket,
        "camera",
        name="wrist_rgb",
        pos="0.003 -0.065 -0.045",
        fovy="65",
        xyaxes=_look_at(position, np.array([0.003, 0.0, -0.100]), np.array([0.0, 0.0, -1.0])),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(output, encoding="unicode")
    return output


def _raw_batch(raw: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    depth = np.asarray(raw["depth"], dtype=np.float32)
    rgb = np.asarray(raw["wrist_rgb"])
    if depth.ndim < 3 or depth.shape[-3] != 2:
        msg = "depth must have shape [..., 2, H, W]"
        raise ValueError(msg)
    if rgb.ndim < 3 or rgb.shape[-1] != 3 or depth.shape[:-3] != rgb.shape[:-3]:
        msg = "wrist_rgb must have matching batch dimensions and shape [..., H, W, 3]"
        raise ValueError(msg)
    leading = depth.shape[:-3]
    return depth.reshape((-1, *depth.shape[-3:])), rgb.reshape((-1, *rgb.shape[-3:])), leading


def wrist_contour(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detect red plastic with connected highlights and return 16 shape features.

    Chroma seeds keep neutral specular streaks from being separate objects.
    Nearby white highlights and enclosed dark pixels are then filled to retain
    a shiny brick's outer silhouette. Confidence combines size, compactness,
    convexity, and image-derived edge support; no object label is available.

    Returns:
        Boolean silhouette mask and the ordered WRIST_FEATURE_NAMES vector.

    Raises:
        ValueError: The image does not have HxWx3 dimensions.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        msg = "Expected one HxWx3 RGB image"
        raise ValueError(msg)
    image = rgb.astype(np.float32) / (255.0 if rgb.dtype.kind in "ui" else 1.0)
    red, green, blue = np.moveaxis(image, -1, 0)
    chroma = red - np.maximum(green, blue)
    seeds = (red > 0.11) & (chroma > 0.055) & (red > 1.28 * green) & (red > 1.2 * blue)
    value = image.max(axis=-1)
    highlights = (value > 0.68) & (image.min(axis=-1) > 0.45)
    nearby = ndimage.binary_dilation(seeds, iterations=3)
    mask = seeds | (highlights & nearby)
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=1))
    labels, count = ndimage.label(mask)
    features = np.zeros(16, dtype=np.float32)
    if count == 0:
        return np.zeros_like(mask), features
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    index = int(np.argmax(sizes))
    mask = labels == index
    y, x = np.nonzero(mask)
    height, width = mask.shape
    area = len(x)
    if area < 5 or area > 0.70 * height * width:
        return np.zeros_like(mask), features
    boundary = mask & ~ndimage.binary_erosion(mask)
    perimeter = int(boundary.sum())
    points = np.column_stack((x, y))
    hull_area = float(area)
    with contextlib.suppress(QhullError):
        hull_area = max(float(ConvexHull(points).volume), float(area))
    solidity = min(area / hull_area, 1.0)
    covariance = np.cov(points.T)
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, -1]
    angle = np.arctan2(axis[1], axis[0])
    elongation = np.sqrt(max(values[-1], 1e-6) / max(values[0], 1e-6))
    gradient = np.hypot(ndimage.sobel(value, axis=0), ndimage.sobel(value, axis=1))
    edge_support = float(np.clip(gradient[boundary] / 0.6, 0, 1).mean())
    border = (x <= 1) | (x >= width - 2) | (y <= 1) | (y >= height - 2)
    compactness = min(4 * np.pi * area / max(perimeter**2, 1), 1.0)
    confidence = np.clip(area / 35, 0, 1) * solidity * np.sqrt(compactness) * (0.35 + 0.65 * edge_support)
    confidence *= 1 - 0.6 * border.mean()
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
        chroma[mask].mean(),
        highlights[mask].mean(),
        value[mask].mean(),
        edge_support,
        border.mean(),
    ]
    return mask, features


def encode(raw: dict[str, np.ndarray]) -> np.ndarray:
    """Encode only supplied camera pixels into [..., 272] float32 features.

    Features 0:256 are [camera, channel, row, column] flattened: channel 0 is
    mean inverse range ``1-depth/1.2`` and channel 1 is the valid fraction of
    each 8x8 pooled image. Invalid/background pixels are zero. Features 256:272
    are ``WRIST_FEATURE_NAMES``. RGB is RGB order, never BGR.

    Returns:
        Finite camera-only feature vectors with the original batch dimensions.

    Raises:
        ValueError: Depth image dimensions are not divisible by eight.
    """
    depth, rgb, leading = _raw_batch(raw)
    height, width = depth.shape[-2:]
    if height % 8 or width % 8:
        msg = "Depth height and width must be divisible by eight"
        raise ValueError(msg)
    valid = np.isfinite(depth) & (depth > DEPTH_RANGE_M[0]) & (depth < DEPTH_RANGE_M[1])
    inverse = np.where(valid, 1 - depth / DEPTH_RANGE_M[1], 0)
    blocks = (len(depth), 2, 8, height // 8, 8, width // 8)
    inverse = inverse.reshape(blocks).mean(axis=(3, 5))
    fractions = valid.reshape(blocks).mean(axis=(3, 5))
    pooled = np.stack([inverse, fractions], axis=2).reshape(len(depth), 256)
    contours = np.stack([wrist_contour(frame)[1] for frame in rgb])
    return np.concatenate([pooled, contours], axis=-1).astype(np.float32).reshape((*leading, FEATURE_DIM))


def _burst(seed: int, step: int, stream: int, probability: float) -> bool:
    """Use deterministic eight-frame intervals for temporally correlated loss.

    Returns:
        Whether the selected sensor stream is absent during this interval.
    """
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(step) // 8, stream]))
    return bool(rng.random() < probability)


def quality(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Report transport quality and contour confidence from camera arrays only.

    ``usable`` requires at least 10 percent valid pixels in either depth frame
    or textured, nonblack/nonsaturated wrist RGB (standard deviation >= 0.025).
    A visible brick is not required for transport quality: an empty view still
    tells a controller something different from a lost camera.

    Returns:
        Batched depth_valid_fraction, wrist_confidence, wrist_signal, and usable.
    """
    depth, rgb, leading = _raw_batch(raw)
    valid = np.isfinite(depth) & (depth > DEPTH_RANGE_M[0]) & (depth < DEPTH_RANGE_M[1])
    fractions = valid.mean(axis=(-2, -1)).astype(np.float32)
    pixels = rgb.astype(np.float32) / 255
    signal = pixels.std(axis=(1, 2, 3))
    mean = pixels.mean(axis=(1, 2, 3))
    signal = np.where((mean > 0.015) & (mean < 0.985), signal, 0).astype(np.float32)
    confidence = np.asarray([wrist_contour(frame)[1][0] for frame in rgb], dtype=np.float32)
    usable = (fractions.max(axis=-1) >= 0.10) | (signal >= 0.025)
    return {
        "depth_valid_fraction": fractions.reshape((*leading, 2)),
        "wrist_confidence": confidence.reshape(leading),
        "wrist_signal": signal.reshape(leading),
        "usable": usable.reshape(leading),
    }


def augment(raw: dict[str, np.ndarray], profile: str = "clean", seed: int = 0, step: int = 0) -> dict[str, np.ndarray]:
    """Copy pixels with reproducible reflective-plastic sensor imperfections.

    ``clean`` preserves pixels. ``reflection`` adds modest exposure changes,
    specular RGB streaks, quantized noisy depth, and structured invalid patches.
    ``severe`` adds larger missing regions and eight-frame sensor-loss bursts.
    A shared seed/step gives repeatable frame noise. Advance step once per
    capture and retain seed per episode for temporal bursts. NaN means invalid
    depth; a black RGB frame means lost wrist input.

    Returns:
        Copied raw arrays with matching batch dimensions.

    Raises:
        ValueError: The requested profile is unknown.
    """
    if profile not in PROFILES:
        msg = f"Unknown profile {profile!r}; choose from {PROFILES}"
        raise ValueError(msg)
    depth, rgb, leading = _raw_batch(raw)
    depth, rgb = depth.copy(), rgb.astype(np.uint8, copy=True)
    if profile == "blackout":
        depth[:] = np.nan
        rgb[:] = 0
    if profile == "clean":
        return {
            "depth": depth.reshape((*leading, *depth.shape[-3:])),
            "wrist_rgb": rgb.reshape((*leading, *rgb.shape[-3:])),
        }
    if profile == "blackout":
        return {
            "depth": depth.reshape((*leading, *depth.shape[-3:])),
            "wrist_rgb": rgb.reshape((*leading, *rgb.shape[-3:])),
        }
    severe = profile == "severe"
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(step), 37]))
    for index in range(len(depth)):
        image = rgb[index].astype(np.float32) / 255
        exposure = rng.uniform(0.45, 1.8) if severe else rng.uniform(0.78, 1.3)
        image = np.clip(image * exposure + rng.normal(0, 0.012 if severe else 0.004, image.shape), 0, 1)
        height, width = image.shape[:2]
        yy, xx = np.mgrid[:height, :width]
        # Glare crosses the actual camera image, without an object oracle.
        center_x, center_y = rng.uniform(0, width), rng.uniform(0, height)
        angle = rng.uniform(-np.pi, np.pi)
        cross = (xx - center_x) * np.cos(angle) + (yy - center_y) * np.sin(angle)
        along = -(xx - center_x) * np.sin(angle) + (yy - center_y) * np.cos(angle)
        glare = np.exp(-0.5 * ((cross / rng.uniform(1.5, 4)) ** 2 + (along / (height * 0.3)) ** 2))
        glare *= rng.uniform(0.35, 0.85) if severe else rng.uniform(0.15, 0.45)
        image = image * (1 - glare[..., None]) + glare[..., None]
        rgb[index] = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
        sample = depth[index]
        sample += rng.normal(0, 0.0025 if severe else 0.0007, sample.shape).astype(np.float32)
        sample[:] = np.rint(sample / 0.001) * 0.001
        dropout = rng.random(sample.shape) < (0.09 if severe else 0.015)
        # Missing depth at discontinuities models mixed foreground/background
        # returns. This uses only camera depth, without a simulated object mask.
        finite_sample = np.nan_to_num(sample, nan=DEPTH_RANGE_M[1], posinf=DEPTH_RANGE_M[1])
        edge = np.abs(np.diff(finite_sample, axis=-1, prepend=finite_sample[..., :1])) > 0.012
        edge |= np.abs(np.diff(finite_sample, axis=-2, prepend=finite_sample[..., :1, :])) > 0.012
        dropout |= edge & (rng.random(sample.shape) < (0.45 if severe else 0.15))
        for camera in range(2):
            dh, dw = sample.shape[-2:]
            patch_h = int(rng.integers(4, 18 if severe else 10))
            patch_w = int(rng.integers(5, 22 if severe else 12))
            py, px = int(rng.integers(0, dh)), int(rng.integers(0, dw))
            dropout[camera, py : py + patch_h, px : px + patch_w] = True
            if severe and _burst(seed + index, step, camera + 1, 0.12):
                dropout[camera] = True
        sample[dropout] = np.nan
        # Common transport/power disruption, plus independent wrist failures.
        if severe and _burst(seed + index, step, 11, 0.06):
            sample[:] = np.nan
            rgb[index] = 0
        elif severe and _burst(seed + index, step, 12, 0.10):
            rgb[index] = 0
    return {
        "depth": depth.reshape((*leading, *depth.shape[-3:])),
        "wrist_rgb": rgb.reshape((*leading, *rgb.shape[-3:])),
    }


class InspectionSensors:
    """Reuse one MuJoCo model, data object, and renderer for low-resolution captures.

    ``capture`` assigns qpos only in this private rendering model and calls
    forward kinematics. It never steps or modifies the caller's simulation.
    Batched inputs reuse contexts and avoid model reloads. Rendering is serial;
    OpenGL contexts must stay on the thread that constructed this object.
    """

    feature_dim = FEATURE_DIM
    encode = staticmethod(encode)
    augment = staticmethod(augment)
    quality = staticmethod(quality)

    def __init__(
        self,
        scene_path: Path,
        *,
        depth_size: tuple[int, int] = DEPTH_SIZE,
        wrist_size: tuple[int, int] = WRIST_SIZE,
    ) -> None:
        """Load the derived scene and allocate persistent rendering contexts.

        Raises:
            ValueError: A required optical camera is absent from the scene.
        """
        import mujoco

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(Path(scene_path).resolve()))
        self.data = mujoco.MjData(self.model)
        self.depth_size, self.wrist_size = tuple(depth_size), tuple(wrist_size)
        self._option = mujoco.MjvOption()
        self._option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self._option.sitegroup[:] = 0
        self._depth_renderer = mujoco.Renderer(self.model, height=depth_size[0], width=depth_size[1])
        self._depth_renderer.enable_depth_rendering()
        self._rgb_renderer = mujoco.Renderer(self.model, height=wrist_size[0], width=wrist_size[1])
        for camera in (*DEPTH_CAMERAS, "wrist_rgb"):
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
                msg = f"Missing camera {camera!r}; use write_sensor_scene first"
                raise ValueError(msg)

    def capture(self, qpos: np.ndarray) -> dict[str, np.ndarray]:
        """Render qpos [..., nq] into metric depth and uint8 RGB camera arrays.

        Returns:
            depth [..., 2, H, W] metres and wrist_rgb [..., H, W, 3] pixels.

        Raises:
            ValueError: qpos has an incorrect number of generalized coordinates.
        """
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.ndim == 0 or qpos.shape[-1] != self.model.nq:
            msg = f"Expected qpos [..., {self.model.nq}], got {qpos.shape}"
            raise ValueError(msg)
        leading = qpos.shape[:-1]
        batch = qpos.reshape((-1, self.model.nq))
        depth = np.empty((len(batch), 2, *self.depth_size), dtype=np.float32)
        rgb = np.empty((len(batch), *self.wrist_size, 3), dtype=np.uint8)
        for index, pose in enumerate(batch):
            self.data.qpos[:] = pose
            self._mj.mj_forward(self.model, self.data)
            for camera_index, camera in enumerate(DEPTH_CAMERAS):
                self._depth_renderer.update_scene(self.data, camera=camera, scene_option=self._option)
                depth[index, camera_index] = self._depth_renderer.render()
            self._rgb_renderer.update_scene(self.data, camera="wrist_rgb", scene_option=self._option)
            rgb[index] = self._rgb_renderer.render()
        return {
            "depth": depth.reshape((*leading, 2, *self.depth_size)),
            "wrist_rgb": rgb.reshape((*leading, *self.wrist_size, 3)),
        }

    def calibration(self, qpos: np.ndarray | None = None) -> dict[str, Any]:
        """Report optical extrinsics for checking installation, never for encode.

        Returns:
            Per-camera positions, rotation matrices, and pinhole intrinsics.
        """
        if qpos is not None:
            self.data.qpos[:] = qpos
        self._mj.mj_forward(self.model, self.data)
        result = {}
        for name in (*DEPTH_CAMERAS, "wrist_rgb"):
            camera = self.model.camera(name)
            camera_id = camera.id
            height, width = self.wrist_size if name == "wrist_rgb" else self.depth_size
            focal = height / (2 * np.tan(np.deg2rad(camera.fovy[0]) / 2))
            result[name] = {
                "position_world_m": self.data.cam_xpos[camera_id].tolist(),
                "rotation_world_from_camera": self.data.cam_xmat[camera_id].reshape(3, 3).tolist(),
                "intrinsics_fx_fy_cx_cy": [focal, focal, (width - 1) / 2, (height - 1) / 2],
                "optical_axes": "MuJoCo +X right, +Y up, -Z forward; image +Y down",
            }
        return result

    def close(self) -> None:
        """Release both OpenGL renderer contexts."""
        self._depth_renderer.close()
        self._rgb_renderer.close()

    def __enter__(self) -> Self:
        """Return the persistent sensor capture context.

        Returns:
            This sensor capture context.
        """
        return self

    def __exit__(self, *_args: object) -> None:
        """Release renderer resources when leaving the context."""
        self.close()


def _table_checks(depth: np.ndarray, calibration: dict[str, Any]) -> dict[str, Any]:
    """Measure depth against the unoccluded table patch for the saved audit.

    Returns:
        Per-camera median and maximum absolute error in metres.
    """
    checks = {}
    for index, name in enumerate(DEPTH_CAMERAS):
        camera = calibration[name]
        rotation = np.asarray(camera["rotation_world_from_camera"])
        position = np.asarray(camera["position_world_m"])
        focal, _, cx, cy = camera["intrinsics_fx_fy_cx_cy"]
        yy, xx = np.mgrid[: DEPTH_SIZE[0], : DEPTH_SIZE[1]]
        rays = np.stack([(xx - cx) / focal, -(yy - cy) / focal, -np.ones_like(xx)], axis=-1)
        rays @= rotation.T
        expected = -position[2] / rays[..., 2]
        error = np.abs(depth[index, -5:, -8:] - expected[-5:, -8:])
        checks[name] = {"median_error_m": float(np.median(error)), "max_error_m": float(error.max())}
    return checks


def main() -> None:
    """Derive a sensor scene and save camera evidence from reference qpos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/duplo_inspection/multiview/scene.xml"))
    parser.add_argument("--references", type=Path, default=Path("artifacts/duplo_inspection/multiview/references.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/duplo_inspection/sensors"))
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--glossy", action="store_true", help="Render the part with a shiny material and oblique lighting")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scene = write_sensor_scene(args.source, args.output / "scene_sensors.xml", glossy=args.glossy)
    from PIL import Image

    with np.load(args.references) as references:
        phases = references["phase"][0]
        chosen = ["pregrasp", "lift_0", "view_top", "view_underside", "view_positive_x", "handoff"]
        indices = [int(np.flatnonzero(phases == phase)[-1]) for phase in chosen]
        qpos = references["qpos"][0, indices]
    with InspectionSensors(scene) as sensors:
        import time

        start = time.perf_counter()
        raw = sensors.capture(qpos)
        elapsed = time.perf_counter() - start
        calibration = sensors.calibration(qpos[-1])
    metrics: dict[str, Any] = {
        "source_scene_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "glossy_render": args.glossy,
        "depth_shape": list(raw["depth"].shape),
        "wrist_shape": list(raw["wrist_rgb"].shape),
        "feature_dim": FEATURE_DIM,
        "capture_seconds_per_pose": elapsed / len(qpos),
        "profiles": {},
        "calibration_at_handoff": calibration,
        "encoder_inputs": ["two raw metric depth images", "one wrist RGB image"],
        "depth_cameras_world_right_negative_y": True,
        "table_plane_depth_check_at_handoff": _table_checks(raw["depth"][-1], calibration),
        "wrist_color_calibration": "red plastic; yellow/orange arm excluded; other colors require revalidation",
    }
    for profile in PROFILES:
        altered = augment(raw, profile, seed=args.seed)
        features = encode(altered)
        rows = []
        for index in range(len(chosen)):
            rgb = altered["wrist_rgb"][index]
            mask, _contour = wrist_contour(rgb)
            rgb_large = np.repeat(np.repeat(rgb, 3, axis=0), 3, axis=1)
            boundary = mask & ~ndimage.binary_erosion(mask)
            overlay = rgb.copy()
            overlay[boundary] = [0, 255, 180]
            tiles = [rgb_large, np.repeat(np.repeat(overlay, 3, axis=0), 3, axis=1)]
            for depth in altered["depth"][index]:
                valid = np.isfinite(depth) & (depth > DEPTH_RANGE_M[0]) & (depth < DEPTH_RANGE_M[1])
                scaled = np.where(valid, np.clip(1 - depth / 0.8, 0, 1), 0)
                color = np.stack([scaled, scaled**2, 1 - scaled], axis=-1)
                color[~valid] = 0
                tile = np.rint(color * 255).astype(np.uint8)
                tile = np.repeat(np.repeat(tile, 3, axis=0), 3, axis=1)
                tiles.append(np.pad(tile, ((24, 24), (0, 0), (0, 0))))
            rows.append(np.concatenate(tiles, axis=1))
        Image.fromarray(np.concatenate(rows, axis=0)).save(args.output / f"{profile}_views.png")
        metrics["profiles"][profile] = {
            "phases": chosen,
            "wrist_confidence": features[:, 256].tolist(),
            "wrist_mask_pixels": [int(wrist_contour(frame)[0].sum()) for frame in altered["wrist_rgb"]],
            "valid_depth_fraction": quality(altered)["depth_valid_fraction"].tolist(),
            "usable": quality(altered)["usable"].tolist(),
            "features_finite": bool(np.isfinite(features).all()),
        }
    # The camera-only payload is safe for native encoder replay. Reference qpos
    # stays in the existing teacher dataset rather than in a sensor artifact.
    np.savez_compressed(args.output / "camera_samples.npz", **raw, phases=chosen)
    (args.output / "sensor_audit.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "seconds_per_pose": elapsed / len(qpos)}, indent=2))  # ruff: ignore[print] -- CLI


if __name__ == "__main__":
    main()
