# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Use the calibrated right-hand depth rig for approach selection and grasp verification."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from inspection_sensors import DEPTH_CAMERAS, InspectionSensors, augment
from scipy import ndimage


@dataclass
class OpticalFrame:
    origin: np.ndarray
    rotation: np.ndarray
    intrinsics: np.ndarray
    rays: np.ndarray

    @classmethod
    def from_values(cls, values: dict, height: int = 48, width: int = 64) -> OpticalFrame:
        intrinsics = np.asarray(values["intrinsics_fx_fy_cx_cy"])
        fx, fy, cx, cy = intrinsics
        row, col = np.mgrid[:height, :width]
        rays = np.stack(((col - cx) / fx, -(row - cy) / fy, -np.ones_like(row)), axis=-1)
        rotation = np.asarray(values["rotation_world_from_camera"])
        return cls(np.asarray(values["position_world_m"]), rotation, intrinsics, rays @ rotation.T)

    def points(self, depth: np.ndarray) -> np.ndarray:
        if depth.shape != self.rays.shape[:2]:
            raise ValueError("Depth dimensions must match intrinsics")
        return self.origin + depth[..., None] * self.rays

    def project(self, world: np.ndarray) -> np.ndarray:
        fx, fy, cx, cy = self.intrinsics
        xyz = (world - self.origin) @ self.rotation
        z = -xyz[..., 2]
        return np.stack((fx * xyz[..., 0] / z + cx, -fy * xyz[..., 1] / z + cy), axis=-1)


class DepthGeometry:
    """Calibrated tabletop localization from two depth images and a known brick footprint."""

    def __init__(self, calibration: dict, bias_xy_m: np.ndarray | None = None) -> None:
        self.frames = [OpticalFrame.from_values(calibration[name]) for name in DEPTH_CAMERAS]
        self.bias = np.zeros(2) if bias_xy_m is None else np.asarray(bias_xy_m, dtype=float)

    def on_table(self, depths: np.ndarray) -> np.ndarray | None:
        """Estimate the loose brick center before descent, while the jaws are above the workspace."""
        candidates = []
        for depth, frame in zip(depths, self.frames, strict=True):
            p = frame.points(depth)
            x, y, z = p.transpose(2, 0, 1)
            roi = (x > 0.19) & (x < 0.27) & (y > -0.04) & (y < 0.055) & (z > 0.005) & (z < 0.045)
            # Reject isolated flying depth pixels and retain the connected brick.
            labels, n = ndimage.label(roi, structure=np.ones((3, 3)))
            if not n:
                continue
            count = np.bincount(labels.ravel())
            count[0] = 0
            points = p[labels == count.argmax()]
            if len(points) < 7:
                continue
            lo, hi = np.quantile(points[:, :2], [0.08, 0.92], axis=0)
            if np.any(hi - lo > 0.057) or max(hi - lo) < 0.010:
                continue
            candidates.append((lo + hi) * 0.5)
        if not candidates or (len(candidates) > 1 and np.linalg.norm(candidates[0] - candidates[1]) > 0.018):
            return None
        return np.mean(candidates, axis=0) + self.bias

    def crop_at_gripper(
        self, box: tuple[int, int, int, int], rgb: np.ndarray, depths: np.ndarray, tip: np.ndarray
    ) -> bool:
        """Verify that red pixels in the inspection crop have metric depth close to the measured jaws."""
        primary = self.frames[0]
        height, width = depths[0].shape
        h, w = rgb.shape[:2]
        sx, sy = w / width, h / height
        x0, y0, x1, y1 = box
        center = (primary.project(tip) + 0.5) * [sx, sy] - 0.5
        optical_depth = -((tip - primary.origin) @ primary.rotation)[2]
        if optical_depth <= 0:
            return False
        # The visible face can end about one centimetre short of the jaw
        # midpoint in projection. Actual near-jaw depth points are required below.
        margin = 0.010 * primary.intrinsics[:2] * [sx, sy] / optical_depth
        if not (x0 - margin[0] <= center[0] <= x1 + margin[0] and y0 - margin[1] <= center[1] <= y1 + margin[1]):
            return False
        row, col = np.mgrid[:height, :width]
        u, v = np.minimum(((col + 0.5) * sx).astype(int), w - 1), np.minimum(((row + 0.5) * sy).astype(int), h - 1)
        red, green, blue = rgb[v, u].astype(float).transpose(2, 0, 1)
        mask = (u >= x0) & (u < x1) & (v >= y0) & (v < y1) & (red > 1.65 * green + 5) & (red > 1.5 * blue + 5)
        points = primary.points(depths[0])[mask & np.isfinite(depths[0])]
        if len(points) >= 4 and np.median(np.linalg.norm(points - tip, axis=1)) < 0.035:
            return True
        # Reproject measured auxiliary points into the primary color crop. A
        # conflicting valid primary range rules out an occluded auxiliary point.
        auxiliary = self.frames[1].points(depths[1])
        near = np.linalg.norm(auxiliary - tip, axis=-1) < 0.035
        if near.sum() < 4:
            return False
        points = auxiliary[near]
        optical_z = -((points - primary.origin) @ primary.rotation)[:, 2]
        uv = primary.project(points)
        color_uv = np.rint((uv + 0.5) * [sx, sy] - 0.5).astype(int)
        inside = (
            (optical_z > 0)
            & (color_uv[:, 0] >= x0)
            & (color_uv[:, 0] < x1)
            & (color_uv[:, 1] >= y0)
            & (color_uv[:, 1] < y1)
        )
        if inside.sum() < 4:
            return False
        pixels = color_uv[inside]
        red, green, blue = rgb[pixels[:, 1], pixels[:, 0]].astype(float).T
        depth_uv = np.rint(uv[inside]).astype(int).clip([0, 0], [width - 1, height - 1])
        primary_z = depths[0, depth_uv[:, 1], depth_uv[:, 0]]
        consistent = (~np.isfinite(primary_z)) | (np.abs(primary_z - optical_z[inside]) < 0.012)
        return bool(np.count_nonzero(consistent & (red > 1.65 * green + 5) & (red > 1.5 * blue + 5)) >= 4)

    def held_part_bounds(
        self, color_box: tuple[int, int, int, int], rgb: np.ndarray, tip: np.ndarray
    ) -> tuple[int, int, int, int]:
        """Keep the whole held part in the delivered image even if a wall or studs disappear into shadow."""
        frame = self.frames[0]
        h, w = rgb.shape[:2]
        # A 2x2 brick fits within 26 mm of its center. Allow another 10 mm
        # between the center and the midpoint of the measured fingertips.
        radius = 0.036
        if -((tip - frame.origin) @ frame.rotation)[2] <= radius:
            return (0, 0, w, h)
        # Opposite corners of the near and far camera-parallel squares bound
        # the entire volume, including perspective at oblique viewing angles.
        corners = radius * np.array([[-1, -1, -1], [1, 1, -1], [-1, -1, 1], [1, 1, 1]])
        uv = frame.project(tip + corners @ frame.rotation.T)
        scale = np.array([w, h]) / frame.rays.shape[1::-1]
        pixels = (uv + 0.5) * scale - 0.5
        lo = np.maximum(0, np.minimum(color_box[:2], np.floor(pixels.min(axis=0))))
        hi = np.minimum([w, h], np.maximum(color_box[2:], np.ceil(pixels.max(axis=0)) + 1))
        return tuple(map(int, (*lo, *hi)))


class JawKinematics:
    """Evaluate the two fingertip positions from the six measured robot encoders."""

    def __init__(self, scene: Path) -> None:
        import mujoco

        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.kinematics = mujoco.mj_kinematics
        self.tip_ids = [self.model.geom(name).id for name in ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")]

    def midpoint(self, encoders: np.ndarray) -> np.ndarray:
        self.data.qpos[:6] = encoders
        self.kinematics(self.model, self.data)
        return self.data.geom_xpos[self.tip_ids].mean(axis=0)


def calibrate(args: argparse.Namespace) -> None:
    """Fit tabletop centroid bias on training placements and report held-out camera localization errors."""
    with np.load(args.references, allow_pickle=False) as bank:
        qpos = bank["qpos"][:, 0].copy()
        split = bank["split"]
        ids = bank["clip_ids"]
    rng = np.random.default_rng(args.seed)
    records = []
    with InspectionSensors(args.scene) as rig:
        calibration = rig.calibration()
        geometry = DepthGeometry(calibration)
        for i, pose in enumerate(qpos):
            for k in range(3):
                q = pose.copy()
                q[6:8] += rng.uniform([-0.003, -0.008], [0.003, 0.008])
                raw = rig.capture(q)
                for profile in ("clean", "reflection", "severe"):
                    packet = augment(raw, profile, args.seed + 17 * i, k)
                    estimate = geometry.on_table(packet["depth"])
                    records.append(
                        dict(
                            clip_id=int(ids[i]),
                            split=str(split[i]),
                            profile=profile,
                            xy_m=q[6:8].tolist(),
                            estimate_raw_m=None if estimate is None else estimate.tolist(),
                        )
                    )
    bias = np.median(
        [
            np.subtract(r["xy_m"], r["estimate_raw_m"])
            for r in records
            if r["split"] == "train" and r["profile"] == "clean" and r["estimate_raw_m"] is not None
        ],
        axis=0,
    )
    scores = {}
    for profile in ("clean", "reflection", "severe"):
        selected = [r for r in records if r["split"] == "eval" and r["profile"] == profile]
        err = np.array([
            np.linalg.norm(np.asarray(r["estimate_raw_m"]) + bias - r["xy_m"])
            for r in selected
            if r["estimate_raw_m"] is not None
        ])
        scores[profile] = {
            "trials": len(selected),
            "estimates": len(err),
            "median_error_mm": float(np.median(err) * 1000),
            "p95_error_mm": float(np.quantile(err, 0.95) * 1000),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                camera_calibration=calibration,
                tabletop_bias_xy_m=bias.tolist(),
                scores=scores,
                seed=args.seed,
                records=records,
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "references", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=21637)
    calibrate(parser.parse_args())
