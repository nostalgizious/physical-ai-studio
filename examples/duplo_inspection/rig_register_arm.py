# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Register the real arm to the fixed cameras from a Studio recording. No arm needed.

The inspection (IK plan or student) needs the encoders and the cameras to agree on
where the jaws are, to a few millimetres. The rig config's joint calibration is two
operator-entered points per joint, and the plate is wherever it was put down. This
fits, from recorded frames and joint states,

* an angle offset per joint (added to the rig config's radians), and
* the yellow plate's position relative to the arm base (the simulator assumes
  ``twocam_scene.YELLOW_CENTER``),

by making the simulator's arm silhouette match the pixels that changed between two
frames of the same episode, in both fixed cameras. Only the arm moves during an
approach episode, so the changed pixels are the arm at one pose or the other; no
colour model is needed. Frames are first aligned on the yellow plate, so the result
is in the plate's frame, the one the camera estimate lives in.

    PYTHONPATH=examples/duplo_inspection MUJOCO_GL=egl python examples/duplo_inspection/rig_register_arm.py \\
        --dataset ../data/fullpipe --config RIG.json --output OUT_DIR

Writes ``registration.json`` (offsets, plate offset, overlap before/after on held-out
frames), before/after overlays, and with ``--write-config`` a copy of the rig config
with the corrected joint calibration.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq
from ikplan_planner import SCENE
from ikplan_scene import JOINTS, PlateAlignment, full_frame
from scipy.optimize import minimize
from twocam_fixed_calibration import FIXED_CAMERAS
from twocam_hardware import JointCalibration
from twocam_scene import PLATE_FLOOR_Z, YELLOW_CENTER

WH = (480, 270)
CAMERAS = (("top", "cam_high"), ("side", "cam_low"))
PARAMETERS = ("plate_dx_m", "plate_dy_m", "base_dz_m", *(f"{name}_offset_rad" for name in JOINTS))
BOUNDS = np.array([0.06, 0.06, 0.03, 0.35, 0.35, 0.35, 0.35, np.pi, 0.6])
ROLL, GRIPPER = 7, 8


class ArmRenderer:
    """Arm silhouettes from the calibrated fixed cameras, for a plate offset and joint angles."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.qadr = [int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in JOINTS]
        robot_bodies = {self.model.body(name).id for name in
                        ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "camera_mount",
                         "moving_jaw_so101_v1")}
        self.is_robot = np.array([self.model.geom_bodyid[g] in robot_bodies for g in range(self.model.ngeom)] + [False])
        hand = {self.model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
        self.is_hand = np.array([self.model.geom_bodyid[g] in hand for g in range(self.model.ngeom)] + [False])
        brick = self.model.body("duplo_brick")
        self.data.qpos[self.model.jnt_qposadr[brick.jntadr[0]]: self.model.jnt_qposadr[brick.jntadr[0]] + 3] = (5, 5, 0)
        self.nominal = {}
        for _, name in CAMERAS:
            position, right, up, fovy = FIXED_CAMERAS[name]
            cam = self.model.camera(name).id
            rotation = np.stack([right, up, np.cross(right, up)], axis=1).reshape(-1)
            mujoco.mju_mat2Quat(self.model.cam_quat[cam], rotation)
            self.model.cam_fovy[cam] = fovy
            self.nominal[name] = np.r_[YELLOW_CENTER, PLATE_FLOOR_Z] + np.asarray(position)
        self.renderer = mujoco.Renderer(self.model, WH[1], WH[0])
        self.renderer.enable_segmentation_rendering()

    def masks(self, joints: np.ndarray, plate_offset: np.ndarray, hand: bool = False) -> dict[str, np.ndarray]:
        """``plate_offset``: real plate centre minus the simulator's, in the base frame."""
        self.data.qpos[self.qadr] = joints
        for _, name in CAMERAS:
            self.model.cam_pos[self.model.camera(name).id] = self.nominal[name] + plate_offset
        mujoco.mj_forward(self.model, self.data)
        result = {}
        for _, name in CAMERAS:
            self.renderer.update_scene(self.data, camera=name)
            result[name] = (self.is_hand if hand else self.is_robot)[self.renderer.render()[..., 0]]
        return result


def read_frames(dataset: Path, camera: str, episode: dict, indices: list[int]) -> list[np.ndarray]:
    key = f"videos/observation.images.{camera}"
    path = dataset / f"videos/observation.images.{camera}/chunk-{episode[key + '/chunk_index']:03d}/file-{episode[key + '/file_index']:03d}.mp4"
    video = cv2.VideoCapture(str(path))
    frames = []
    for index in indices:
        video.set(cv2.CAP_PROP_POS_MSEC, 1000 * (episode[key + "/from_timestamp"] + index / 30.0))
        ok, bgr = video.read()
        if not ok:
            raise RuntimeError(f"{path}: no frame {index} of episode {episode['episode_index']}")
        frames.append(np.ascontiguousarray(bgr[..., ::-1]))
    video.release()
    return frames


def load_samples(dataset: Path, calibration: JointCalibration, episodes: int, task_contains: str, threshold: int):
    rows = [row for path in sorted(glob.glob(str(dataset / "meta/episodes/*/*.parquet")))
            for row in pq.read_table(path).to_pylist()]
    rows = [row for row in rows if any(task_contains in task for task in row["tasks"])]
    chosen = [rows[i] for i in np.linspace(0, len(rows) - 1, min(episodes, len(rows))).round().astype(int)]
    states = {}
    for path in sorted(glob.glob(str(dataset / "data/*/*.parquet"))):
        table = pq.read_table(path, columns=["index", "observation.state"]).to_pydict()
        states.update(zip(table["index"], table["observation.state"], strict=True))
    alignment = PlateAlignment()
    samples = []
    for episode in chosen:
        last = episode["length"] - 1
        indices = [0, round(0.45 * last), round(0.75 * last), last]
        joints = [calibration.normalized_to_radians(np.asarray(states[episode["dataset_from_index"] + i], dtype=float))
                  for i in indices]
        views = {}
        for role, name in CAMERAS:
            frames = read_frames(dataset, role, episode, indices)
            small = []
            for k, frame in enumerate(frames):
                aligned = alignment.apply(frame, name, remeasure=k == 0)
                small.append(cv2.resize(aligned, WH, interpolation=cv2.INTER_AREA).astype(np.int16))
            padded = full_frame(np.ones_like(frames[0]))
            valid = cv2.resize(padded, WH, interpolation=cv2.INTER_NEAREST)[..., 0] > 0
            views[name] = (small, valid)
        for k in (1, 2, 3):
            sample = {"episode": episode["episode_index"], "frame": indices[k], "q": joints[k], "q0": joints[0],
                      "changed": {}, "valid": {}, "image": {}}
            for _, name in CAMERAS:
                small, valid = views[name]
                changed = (np.abs(small[k] - small[0]).max(-1) > threshold).astype(np.uint8)
                changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool) & valid
                sample["changed"][name], sample["valid"][name] = changed, valid
                sample["image"][name] = small[k].astype(np.uint8)
            samples.append(sample)
    return samples


def predicted(renderer: ArmRenderer, sample: dict, parameters: np.ndarray) -> dict[str, np.ndarray]:
    now = renderer.masks(sample["q"] + parameters[3:], parameters[:3])
    before = renderer.masks(sample["q0"] + parameters[3:], parameters[:3])
    return {name: (now[name] ^ before[name]) & sample["valid"][name] for name in now}


def hand_regions(renderer: ArmRenderer, samples: list[dict], parameters: np.ndarray) -> None:
    """Per sample and camera: the pixels the gripper can cover at any wrist roll."""
    kernel = np.ones((31, 31), np.uint8)
    for sample in samples:
        region = {name: np.zeros(WH[::-1], bool) for _, name in CAMERAS}
        for roll in np.radians(np.arange(-180, 180, 45)):
            candidate = parameters.copy()
            candidate[ROLL] = roll
            for name, mask in renderer.masks(sample["q"] + candidate[3:], candidate[:3], hand=True).items():
                region[name] |= mask
        sample["hand"] = {name: cv2.dilate(mask.astype(np.uint8), kernel).astype(bool) for name, mask in region.items()}


def overlap(renderer: ArmRenderer, samples: list[dict], parameters: np.ndarray, blur: float, hand: bool = False) -> float:
    """Mean soft intersection-over-union of predicted and observed changed pixels.

    ``hand`` scores only the pixels around the gripper (``hand_regions``), where the
    wrist roll and the jaw opening show.
    """
    total = 0.0
    for sample in samples:
        masks = predicted(renderer, sample, parameters)
        for name, mask in masks.items():
            a, b = mask.astype(np.float32), sample["changed"][name].astype(np.float32)
            if hand:
                a, b = a * sample["hand"][name], b * sample["hand"][name]
            if blur > 0:
                a, b = cv2.GaussianBlur(a, (0, 0), blur), cv2.GaussianBlur(b, (0, 0), blur)
            total += float(np.minimum(a, b).sum() / max(float(np.maximum(a, b).sum()), 1.0))
    return total / (2 * len(samples))


def fit_hand(renderer: ArmRenderer, samples: list[dict], parameters: np.ndarray) -> tuple[np.ndarray, list]:
    """Wrist roll and jaw opening: a grid first (the silhouette repeats with roll), then a local fit."""
    hovers = samples[2::3]  # the last frame of each episode: jaws over the plate, in both views
    hand_regions(renderer, hovers, parameters)
    scan = []
    for roll in np.radians(np.arange(-180, 180, 15)):
        for gripper in np.radians((-20, 0, 20)):
            candidate = parameters.copy()
            candidate[[ROLL, GRIPPER]] = roll, gripper
            scan.append((overlap(renderer, hovers, candidate, 2.0, hand=True), float(roll), float(gripper)))
    best = max(scan)
    free = np.zeros(len(parameters), bool)
    free[[ROLL, GRIPPER]] = True
    start = parameters.copy()
    start[[ROLL, GRIPPER]] = best[1:]
    return fit(renderer, hovers, start, free, blurs=(2.0,), hand=True), sorted(scan, reverse=True)[:8]


def fit(renderer: ArmRenderer, samples: list[dict], start: np.ndarray, free: np.ndarray, blurs=(8.0, 3.0),
        hand: bool = False) -> np.ndarray:
    parameters = start.copy()
    for blur in blurs:
        def loss(x, blur=blur):
            candidate = parameters.copy()
            candidate[free] = x
            return 1.0 - overlap(renderer, samples, candidate, blur, hand)

        result = minimize(loss, parameters[free], method="Powell", bounds=list(zip(-BOUNDS[free], BOUNDS[free], strict=True)),
                          options={"xtol": 5e-4, "ftol": 1e-4, "maxiter": 4})
        parameters[free] = result.x
    return parameters


def overlay(renderer: ArmRenderer, sample: dict, parameters: np.ndarray) -> np.ndarray:
    """Recorded frame with the simulator's arm outline at the frame's joint angles."""
    masks = renderer.masks(sample["q"] + parameters[3:], parameters[:3])
    tiles = []
    for _, name in CAMERAS:
        image = np.ascontiguousarray(sample["image"][name][..., ::-1])
        contours, _ = cv2.findContours(masks[name].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (0, 255, 0), 1, cv2.LINE_AA)
        tiles.append(image)
    return np.concatenate(tiles, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--task-contains", default="position the gripper")
    parser.add_argument("--threshold", type=int, default=40, help="Pixel change (0-255) that counts as the arm")
    parser.add_argument("--fix", nargs="*", default=[], choices=PARAMETERS, help="Parameters to leave at zero")
    parser.add_argument("--write-config", type=Path, help="Write a rig config with the corrected joint calibration")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    calibration = JointCalibration.from_dict(config["joint_calibration"])
    started = time.time()
    samples = load_samples(args.dataset, calibration, args.episodes, args.task_contains, args.threshold)
    episodes = sorted({s["episode"] for s in samples})
    train = [s for s in samples if episodes.index(s["episode"]) % 2 == 0]
    held_out = [s for s in samples if episodes.index(s["episode"]) % 2 == 1]
    renderer = ArmRenderer()
    zero = np.zeros(len(PARAMETERS))
    free = np.array([name not in args.fix for name in PARAMETERS])
    # The arm's silhouette hardly changes with wrist roll or jaw opening: first everything else,
    # then those two from the pixels around the gripper, then everything else once more.
    arm = free.copy()
    arm[[ROLL, GRIPPER]] = False
    fitted = fit(renderer, train, zero, arm)
    scan = []
    if free[ROLL] or free[GRIPPER]:
        fitted, scan = fit_hand(renderer, train, fitted)
        fitted = fit(renderer, train, fitted, arm, blurs=(3.0,))
    hovers = held_out[2::3]
    hand_regions(renderer, hovers, fitted)
    report = {
        "dataset": str(args.dataset), "config": str(args.config), "samples": {"fit": len(train), "held_out": len(held_out)},
        "parameters": dict(zip(PARAMETERS, fitted.round(5).tolist(), strict=True)),
        "plate_offset_mm": (1000 * fitted[:3]).round(1).tolist(),
        "joint_offset_deg": dict(zip(JOINTS, np.degrees(fitted[3:]).round(2).tolist(), strict=True)),
        "overlap": {split: {"before": round(overlap(renderer, group, zero, 0.0), 3),
                            "after": round(overlap(renderer, group, fitted, 0.0), 3)}
                    for split, group in (("fit", train), ("held_out", held_out))},
        "gripper_overlap_held_out": {"before": round(overlap(renderer, hovers, zero, 0.0, hand=True), 3),
                                     "after": round(overlap(renderer, hovers, fitted, 0.0, hand=True), 3)},
        "roll_scan_best": [[round(score, 3), round(np.degrees(roll)), round(np.degrees(gripper))] for score, roll, gripper in scan],
        "seconds": round(time.time() - started, 1),
    }
    for sample in held_out[2::3][:6]:
        image = np.concatenate([overlay(renderer, sample, zero), overlay(renderer, sample, fitted)], 0)
        cv2.imwrite(str(args.output / f"episode_{sample['episode']:03d}_before_after.jpg"), image)
    if args.write_config:
        for name, offset in zip(JOINTS, fitted[3:], strict=True):
            entry = config["joint_calibration"][name]
            entry["radian_points"] = [float(value + offset) for value in entry["radian_points"]]
            entry.pop("check_pose", None)
        config["arm_registration"] = {k: report[k] for k in ("dataset", "parameters", "overlap")}
        config["arm"]["motor_calibration"] = str((args.config.parent / config["arm"]["motor_calibration"]).resolve())
        args.write_config.write_text(json.dumps(config, indent=2))
        report["written_config"] = str(args.write_config)
    (args.output / "registration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
