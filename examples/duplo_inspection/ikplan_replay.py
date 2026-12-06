# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run the inspection's camera estimate on recorded real frames. No arm, no cameras.

Input is a LeRobot v3 dataset recorded on the rig through Studio (the SmolVLA data:
top/side/wrist video plus normalized joint states) and the rig config whose joint
calibration turns those states into radians. For the last frame of each approach
episode (gripper hovering over a brick) this

* aligns the top and side frames to the camera calibration (yellow plate outline),
* estimates the brick under the jaws (XY in the base frame, yaw modulo 90 degrees),
* optionally plans the inspection from the recorded hover pose (``--plan``),
* draws the estimate and the forward-kinematics jaw tips into the top and side
  frames, so a person can see whether cameras, joint calibration and estimate agree.

    PYTHONPATH=examples/duplo_inspection python examples/duplo_inspection/ikplan_replay.py \\
        --dataset ../data/fullpipe --config RIG.json --output OUT_DIR --episodes 12 --plan
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from ikplan_planner import plan_many, registered_offset, rig_model
from ikplan_scene import ArmKinematics, SceneEstimator, draw_estimate
from twocam_hardware import JointCalibration
from twocam_scene import YELLOW_CENTER


def frame_at(dataset: Path, camera: str, episode: dict, index: int) -> np.ndarray:
    key = f"videos/observation.images.{camera}"
    path = dataset / f"videos/observation.images.{camera}/chunk-{episode[key + '/chunk_index']:03d}/file-{episode[key + '/file_index']:03d}.mp4"
    video = cv2.VideoCapture(str(path))
    video.set(cv2.CAP_PROP_POS_MSEC, 1000 * (episode[key + "/from_timestamp"] + index / 30.0))
    ok, bgr = video.read()
    video.release()
    if not ok:
        raise RuntimeError(f"{path}: no frame {index} of episode {episode['episode_index']}")
    return np.ascontiguousarray(bgr[..., ::-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Rig config with the joint calibration")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--task-contains", default="position the gripper")
    parser.add_argument("--frame", type=int, default=-1, help="Frame of the episode; -1 is the last")
    parser.add_argument("--plan", action="store_true", help="Also plan the inspection from each recorded hover")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-align", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    calibration = JointCalibration.from_dict(config["joint_calibration"])
    plate_offset = registered_offset(config)
    model = rig_model(plate_offset=plate_offset)
    kinematics = ArmKinematics(model)
    estimator = SceneEstimator(model, align_plates=not args.no_align)
    episodes = [row for path in sorted(glob.glob(str(args.dataset / "meta/episodes/*/*.parquet")))
                for row in pq.read_table(path, columns=None).to_pylist()]
    episodes = [e for e in episodes if any(args.task_contains in task for task in e["tasks"])]
    chosen = [episodes[i] for i in np.linspace(0, len(episodes) - 1, min(args.episodes, len(episodes))).round().astype(int)]
    states = {}
    for path in sorted(glob.glob(str(args.dataset / "data/*/*.parquet"))):
        table = pq.read_table(path, columns=["index", "observation.state"]).to_pydict()
        states.update(zip(table["index"], table["observation.state"], strict=True))
    rows, panels, jobs = [], [], []
    for episode in chosen:
        index = episode["length"] - 1 if args.frame < 0 else min(args.frame, episode["length"] - 1)
        q = calibration.normalized_to_radians(np.asarray(states[episode["dataset_from_index"] + index], dtype=float))
        top, side = (frame_at(args.dataset, camera, episode, index) for camera in ("top", "side"))
        xy, yaw = estimator.from_rgb(top, side, q)
        alignment = {} if estimator.alignment is None else {k: dict(v) for k, v in estimator.alignment.last.items()}
        tips = kinematics.tips(q)
        hover = kinematics.midpoint(q)
        rows.append({"episode": episode["episode_index"], "frame": index, "joints_deg": np.degrees(q).round(1).tolist(),
                     "fk_jaw_midpoint_m": hover.round(4).tolist(), "estimate_xy_m": xy.round(4).tolist(),
                     "estimate_yaw_deg": round(float(np.degrees(yaw)), 1),
                     "estimate_minus_hover_mm": (1000 * (xy - hover[:2])).round(1).tolist(),
                     "from_plate_centre_mm": round(1000 * float(np.linalg.norm(xy - YELLOW_CENTER)), 1),
                     "alignment": alignment})
        jobs.append(("clip", {"measured_q": q, "xy": [float(v) for v in xy], "yaw": float(yaw),
                              "plate_offset": plate_offset}))
        panels.append((episode["episode_index"], top, side, alignment, xy, yaw, tips))
    plans = plan_many(jobs, args.workers) if args.plan else [None] * len(jobs)
    for row, plan, (number, top, side, alignment, xy, yaw, tips) in zip(rows, plans, panels, strict=True):
        ok = None if plan is None else bool(plan["ok"])
        if plan is not None:
            row.update(plan_ok=ok, plan_error=plan.get("error"), plan_wall_s=round(plan.get("wall_s", 0.0), 1))
        views = []
        for camera, frame, name in (("cam_high", top, "top"), ("cam_low", side, "side")):
            shift = alignment.get(camera, {}).get("shift_px")
            views.append(draw_estimate(frame, camera, shift, xy, yaw, tips, (0, 165, 255) if ok is False else (0, 255, 0)))
        cv2.imwrite(str(args.output / f"episode_{number:03d}.jpg"), np.concatenate(views, 1))
    report = {"dataset": str(args.dataset), "config": str(args.config), "plate_offset_m": plate_offset, "cases": rows}
    (args.output / "replay.json").write_text(json.dumps(report, indent=2))
    for row in rows:
        print(json.dumps({k: row[k] for k in row if k not in ("joints_deg", "alignment")}))
    print(f"overlays and replay.json in {args.output}")


if __name__ == "__main__":
    main()
