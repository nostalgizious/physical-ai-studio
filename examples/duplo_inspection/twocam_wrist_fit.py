# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Audit/refine the wrist camera against manually outlined, NEW Studio episodes.

CPU only; uses MuJoCo kinematics and OpenCV silhouette projection, never Warp.
Run with the mjlab Python environment (numpy/scipy/mujoco/opencv/pyarrow):
  python examples/duplo_inspection/twocam_wrist_fit.py --dataset /path/to/extracted/dataset
Add --fit to run a seeded coarse search and local refinement; otherwise evaluate
saved constants. Outputs independent held-out metrics and before/after overlays.

This is an approximate pinhole silhouette fit, not a checkerboard calibration.
Convex outlines intentionally discard tiny contact teeth, texture and occlusion.
Normalized gripper encoder scale/zero are nuisance parameters, not deployment
joint calibration. No global arm joint calibration is needed for a gripper mount.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "artifacts/duplo_inspection/twocam/deployment_camera_fit/wrist"
# Parent-frame right/up/-forward columns of the initial positive-Y camera.
REFERENCE_ROTATION = np.array([[1., 0., 0.], [0., .6459422415, .7633862854], [0., -.7633862854, .6459422415]])
BOUNDS = [(-.04, .035), (.04, .11), (-.085, -.005), (-.5, .5), (-.5, .5), (-.25, .25),
          (40., 100.), (-.2, .2), (.01, .035)]


class SilhouetteFit:
    def __init__(self, dataset: Path, output: Path):
        self.dataset, self.output = dataset, output
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "artifacts/duplo_inspection/sensors/scene_sensors.xml"))
        self.data = mujoco.MjData(self.model)
        self.samples = json.loads((output / "landmarks.json").read_text())["samples"]
        self.rows = {}
        for path in sorted((dataset / "data").glob("*/*.parquet")):
            for row in pq.read_table(path).to_pylist():
                self.rows[row["episode_index"], row["frame_index"]] = row
        self.episodes = {}
        for path in sorted((dataset / "meta/episodes").glob("*/*.parquet")):
            for row in pq.read_table(path).to_pylist():
                self.episodes[row["episode_index"]] = row
        self.meshes = []
        for name in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1"):
            mid = self.model.mesh(name).id
            gi = next(i for i in range(self.model.ngeom)
                      if self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and self.model.geom_dataid[i] == mid)
            start, count = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, self.model.geom_quat[gi])
            vertices = self.model.mesh_vert[start:start + count] @ rotation.reshape(3, 3).T + self.model.geom_pos[gi]
            self.meshes.append((vertices, gi))
        for sample in self.samples:
            sample["state"] = self.rows[sample["episode"], sample["frame"]]["observation.state"]
            sample["targets"] = []
            for key in ("fixed_jaw_polygon_native_px", "moving_jaw_polygon_native_px"):
                polygon = cv2.convexHull((np.array(sample[key]) / 4).astype(np.float32)).astype(np.int32)
                mask = np.zeros((270, 480), np.uint8)
                cv2.fillConvexPoly(mask, polygon, 1)
                boundary = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
                boundary[-2:] = 0  # Frame-bottom clipping is not a physical edge.
                distance = cv2.distanceTransform(1 - boundary, cv2.DIST_L2, 3)
                sample["targets"].append((distance, np.argwhere(boundary)[::2]))

    def polygons(self, parameters: np.ndarray, sample: dict, roll_scale: float = 0.):
        position = parameters[:3]
        rotation = REFERENCE_ROTATION @ Rotation.from_rotvec(parameters[3:6]).as_matrix()
        focal = 135 / np.tan(np.deg2rad(parameters[6]) / 2)
        self.data.qpos[self.model.joint("gripper").qposadr] = parameters[7] + sample["state"][5] * parameters[8]
        mujoco.mj_kinematics(self.model, self.data)
        gripper_id = self.model.body("gripper").id
        gripper_position = self.data.xpos[gripper_id]
        gripper_rotation = self.data.xmat[gripper_id].reshape(3, 3)
        result = []
        for i, (vertices, gi) in enumerate(self.meshes):
            if i:
                body = self.model.geom_bodyid[gi]
                vertices = (vertices @ self.data.xmat[body].reshape(3, 3).T + self.data.xpos[body]
                            - gripper_position) @ gripper_rotation
            vertices = vertices[vertices[:, 2] < -.04]  # Exclude motor housing behind frame.
            if roll_scale:
                # Hypothesis test: fixed camera upstream of wrist_roll; zero/offset
                # is absorbed into camera pose. Reference normalized roll is -30.
                vertices = vertices @ Rotation.from_rotvec([0, 0, roll_scale * (sample["state"][4] + 30)]).as_matrix().T
            camera = (vertices - position) @ rotation
            depth = -camera[:, 2]
            uv = camera[:, :2] / depth[:, None] * [focal, -focal] + [240, 135]
            uv = uv[depth > .001]
            if len(uv) < 3:
                return None
            result.append(cv2.convexHull(uv.astype(np.float32)))
        return result

    def loss(self, parameters: np.ndarray, indices=None, roll_scale: float = 0.):
        indices = indices if indices is not None else [i for i, s in enumerate(self.samples) if s["split"] == "train"]
        total = 0.
        for index in indices:
            sample = self.samples[index]
            polygons = self.polygons(parameters, sample, roll_scale)
            if polygons is None:
                return 1e6
            for polygon, (distance, target_edge) in zip(polygons, sample["targets"], strict=True):
                mask = np.zeros((270, 480), np.uint8)
                cv2.fillConvexPoly(mask, polygon.astype(np.int32), 1)
                edge = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
                edge[-2:] = 0
                y, x = np.nonzero(edge)
                if not len(x):
                    return 1e6
                model_distance = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 3)
                total += np.mean(np.minimum(distance[y, x], 60) ** 2)
                total += np.mean(np.minimum(model_distance[target_edge[:, 0], target_edge[:, 1]], 60) ** 2)
        return float(total / (4 * len(indices)))

    def image(self, sample):
        episode = self.episodes[sample["episode"]]
        file_index = episode["videos/observation.images.wrist/file_index"]
        chunk = episode["videos/observation.images.wrist/chunk_index"]
        path = self.dataset / f"videos/observation.images.wrist/chunk-{chunk:03}/file-{file_index:03}.mp4"
        capture = cv2.VideoCapture(str(path))
        seconds = episode["videos/observation.images.wrist/from_timestamp"] + sample["frame"] / 30
        capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        ok, rgb = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Cannot decode {path} at {seconds}")
        return cv2.resize(rgb, (480, 270))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--parent-test", action="store_true", help="Evaluate plausible upstream roll scales; needs encoder assumption")
    args = parser.parse_args()
    fitter = SilhouetteFit(args.dataset, args.output)
    profile = json.loads((args.output / "fit_parameters.json").read_text())
    parameters = np.asarray(profile["parameters"])
    if args.fit:
        photo = profile["photo_prior"]
        bounds = BOUNDS.copy()
        bounds[2] = (photo["lens_z_m"], photo["lens_z_m"])

        def objective(x):
            lateral = (x[1] - photo["lateral_prior_m"]) / photo["lateral_uncertainty_m"]
            return fitter.loss(x) + lateral**2

        result = differential_evolution(objective, bounds, x0=parameters, seed=7,
                                        popsize=8, maxiter=80, tol=.005, polish=False)
        result = minimize(objective, result.x, method="Powell", bounds=bounds,
                          options={"maxiter": 150, "xtol": 1e-5, "ftol": 1e-5})
        parameters = result.x
        (args.output / "refit_parameters.json").write_text(json.dumps({"parameters": parameters.tolist()}, indent=2) + "\n")
    # Previous deployed mount expressed in this reference orientation.
    old_rotation = np.diag([-1., -1., 1.]) @ REFERENCE_ROTATION
    old_delta = Rotation.from_matrix(REFERENCE_ROTATION.T @ old_rotation).as_rotvec()
    old = np.r_[[.042, -.072, -.054], old_delta, 65., parameters[7:9]]
    metrics = []
    panels = []
    for i, sample in enumerate(fitter.samples):
        entry = {key: sample[key] for key in ("episode", "frame", "split")}
        entry.update(before_outline_rms_native_px=4 * np.sqrt(fitter.loss(old, [i])),
                     after_outline_rms_native_px=4 * np.sqrt(fitter.loss(parameters, [i])))
        metrics.append(entry)
        sides = []
        for label, candidate in (("BEFORE", old), ("AFTER", parameters)):
            image = fitter.image(sample)
            for polygon in fitter.polygons(candidate, sample):
                cv2.polylines(image, [polygon.astype(np.int32)], True, (0, 255, 255), 1)
            for key in ("fixed_jaw_polygon_native_px", "moving_jaw_polygon_native_px"):
                polygon = cv2.convexHull((np.array(sample[key]) / 4).astype(np.float32)).astype(np.int32)
                cv2.polylines(image, [polygon], True, (255, 0, 255), 1)
            cv2.putText(image, f"{label} ep{sample['episode']} f{sample['frame']} {sample['split']}",
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 2)
            sides.append(image)
        panel = np.concatenate(sides, axis=1)
        panels.append(panel)
        cv2.imwrite(str(args.output / f"ep{sample['episode']:02}_f{sample['frame']:03}_before_after.jpg"), panel)
    cv2.imwrite(str(args.output / "before_after_contact.jpg"), np.concatenate(panels, axis=0))
    if args.parent_test:
        for scale in (0., np.deg2rad(1.), np.deg2rad(1.6), -np.deg2rad(1.6)):
            print("upstream_camera_roll_scale_rad_per_normalized_unit", scale,
                  "outline_rms_native_px", 4 * np.sqrt(fitter.loss(parameters, roll_scale=scale)))
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    rotation = REFERENCE_ROTATION @ Rotation.from_rotvec(parameters[3:6]).as_matrix()
    print("WRIST_POS_M", tuple(parameters[:3]))
    print("WRIST_XYAXES", tuple(rotation[:, :2].T.ravel()))
    print("WRIST_FOVY_DEG", parameters[6])


if __name__ == "__main__":
    main()
