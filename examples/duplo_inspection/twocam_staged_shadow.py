# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Replay the end of each Studio hover episode as a prospective inspection handoff."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

from twocam_deploy import recording_root, wrist_tensor
from twocam_deploy_contract import JOINT_NAMES
from twocam_hardware import JointCalibration
from twocam_planner import MIN_HOVER_HEIGHT
from twocam_rgb_height import CELL_M, RGBHeightMap
from twocam_rgb_replay import StudioRGB
from twocam_scene import LAYOUT, YELLOW_CENTER
from twocam_staged_policy import StagedInspection


def bounded_tip_errors(solver, targets, measured, calibration, hover_height=None):
    """Search for the same two fingertip positions within the configured joint limits."""
    from scipy.optimize import least_squares

    lower, upper = calibration.lower_rad[:5], calibration.upper_rad[:5]
    results = []
    previous = np.clip(measured[:5], lower, upper)
    endpoints = [np.stack(solver._tip_geometry(t[:5], float(t[5]))) for t in targets]
    if hover_height is not None:
        # Probe the existing planner's minimum clearance at the approach and lift.
        # The open descent and closed pinch stay at their measured geometry.
        for high, low in ((0, 1), (3, 2)):
            delta = endpoints[high][:, 2].mean() - endpoints[low][:, 2].mean()
            endpoints[high][:, 2] -= max(0., delta - hover_height)
    for target, desired in zip(targets, endpoints, strict=True):
        gap = float(np.clip(target[5], calibration.lower_rad[5], calibration.upper_rad[5]))

        def error(joints):
            return (np.stack(solver._tip_geometry(joints, gap)) - desired).ravel() * 1000

        starts = (previous, np.clip(target[:5], lower, upper), (lower + upper) / 2)
        fits = [least_squares(error, seed, bounds=(lower, upper), max_nfev=120) for seed in starts]
        best = min(fits, key=lambda fit: np.linalg.norm(fit.fun))
        previous = best.x
        results.append(float(np.linalg.norm(best.fun.reshape(2, 3), axis=1).max()))
    return results


@torch.inference_mode()
def replay(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    config = json.loads(args.rig_config.read_text())
    calibration = JointCalibration.from_dict(config["joint_calibration"])
    if args.studio_heads:
        from twocam_staged_openvino import StudioHead
        localizer = StudioHead(args.studio_heads / "xy", "xy")
        yaw = StudioHead(args.studio_heads / "yaw", "yaw")
    else:
        localizer = torch.jit.load(str(args.localizer), map_location="cpu").eval()
        yaw = torch.jit.load(str(args.yaw_model), map_location="cpu").eval()
    policy = StagedInspection(mujoco.MjModel.from_xml_path(str(args.scene)), localizer, args.view_goals, yaw)
    estimate_map = RGBHeightMap(device="cpu")
    episodes = []
    with recording_root(args.dataset) as root, closing(StudioRGB(root, include_state=True)) as source:
        names = source.info["features"]["observation.state"]["names"]
        expected = [name + ".pos" for name in JOINT_NAMES]
        if sorted(names) != sorted(expected):
            raise ValueError(f"Unexpected recording joints {names}")
        order = [names.index(name) for name in expected]
        for episode, metadata in sorted(source.episodes.items()):
            frame = int(metadata["length"]) - 1
            images, _ = source.images(episode, frame, ("top", "side", "wrist"))
            normalized = np.asarray(source.rows[episode, frame]["observation.state"])[order]
            q = calibration.normalized_to_radians(normalized)
            encoders = torch.tensor(q[None], dtype=torch.float32)
            heightmap = estimate_map.from_rgb(images["top"], images["side"])
            wrist = wrist_tensor(images["wrist"])
            tip, target, axes = policy.grasp_estimate(encoders, heightmap)
            tip_mm = 1000 * (tip.numpy()[0] - YELLOW_CENTER)
            target_mm = 1000 * (target.numpy()[0] - YELLOW_CENTER)
            in_map = bool(np.max(np.abs(tip_mm)) < heightmap.shape[-1] * CELL_M * 500)
            on_plate = bool(np.linalg.norm(target_mm) <= LAYOUT["plate_floor_radius"] * 1000)
            row = {"episode": episode, "frame": frame, "tip_xy_relative_to_plate_mm": tip_mm.tolist(),
                   "predicted_xy_relative_to_plate_mm": target_mm.tolist(), "tip_inside_map": in_map,
                   "predicted_xy_over_plate_floor": on_plate, "wrist_shape": list(wrist.shape),
                   "measured_joints_outside_limits": [name for name, value, low, high in
                       zip(JOINT_NAMES, q, calibration.lower_rad, calibration.upper_rad, strict=True)
                       if not low <= value <= high],
                   "joint_position_rad": q.tolist(), "planned": False}
            if in_map and on_plate:
                goals, reachable = policy.acquisition_goals(encoders, heightmap, estimate=(tip, target, axes))
                if reachable[0]:
                    targets = goals.numpy()[0]
                    violations = ((targets < calibration.lower_rad) | (targets > calibration.upper_rad)).any(0)
                    row.update(planned=True, pickup_waypoints_rad=targets.tolist(),
                               within_configured_joint_limits=not bool(violations.any()),
                               planned_joints_outside_limits=[n for n, v in zip(JOINT_NAMES, violations, strict=True) if v])
                    if args.check_bounded_ik:
                        row["bounded_tip_error_mm"] = bounded_tip_errors(policy.kinematics, targets, q, calibration)
                        row["minimum_hover_bounded_tip_error_mm"] = bounded_tip_errors(
                            policy.kinematics, targets, q, calibration, MIN_HOVER_HEIGHT)
            episodes.append(row)
    report = {"dataset": args.dataset.name, "backend": "studio_openvino_cpu" if args.studio_heads else "torch_cpu",
              "joint_calibration_verified": config.get("calibration_verified") is True,
              "end_frame_assumption": "The last recorded frame of each hover is treated as the inspection handoff.",
              "inside_map": sum(r["tip_inside_map"] for r in episodes), "computed_pickups": sum(r["planned"] for r in episodes),
              "within_configured_joint_limits": sum(r.get("within_configured_joint_limits", False) for r in episodes),
              "episodes": episodes}
    if args.check_bounded_ik:
        report["bounded_ik"] = {
            "criterion": "Both fingertip centres within 2 mm at all four pickup waypoints. Static feasibility only.",
            "matching_pickups": sum(r["planned"] and max(r["bounded_tip_error_mm"]) <= 2 for r in episodes),
            "minimum_hover_mm": MIN_HOVER_HEIGHT * 1000,
            "matching_pickups_at_minimum_hover": sum(r["planned"] and max(r["minimum_hover_bounded_tip_error_mm"]) <= 2
                                                     for r in episodes),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(f"{report['inside_map']}/{len(episodes)} inferred jaw positions landed in the RGB map; "
          f"{report['computed_pickups']} pickup plans, {report['within_configured_joint_limits']} within rig limits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "rig-config", "scene", "view-goals", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--localizer", type=Path)
    backend.add_argument("--studio-heads", type=Path, help="Use the Intel Studio OpenVINO perception packages")
    parser.add_argument("--yaw-model", type=Path)
    parser.add_argument("--check-bounded-ik", action="store_true", help="Search for equivalent tip positions inside the rig limits")
    options = parser.parse_args()
    if bool(options.yaw_model) != bool(options.localizer):
        parser.error("--localizer and --yaw-model supply both Torch perception models")
    replay(options)
