"""Replay the matched camera-guided and uncorrected pickup trials in mjlab.

Run from the Studio checkout with the Duplo examples and mjlab/src on PYTHONPATH.
The teacher checkpoint and reference bank configure the evaluation simulator.
Each controller uses the measured handoff pose, and the camera variant also
uses the calibrated RGB heightmap. No teacher command enters either controller.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from trajectory import Trial
from twocam_distill import RIG
from twocam_planner import GRASP_DEPTH, TwoCamTrial
from twocam_ppo import RecoveryEnv
from twocam_recovery import _image_hashes, spread_case_ids


def joint_waypoints(solver, xy, measured_q):
    # The wide handoff bank starts with upright 2x2 bricks on the yellow plate.
    # Solve for the midpoint of the closed jaws, then open for the descent.
    center = np.r_[xy, 0.0096 + 0.002 - GRASP_DEPTH]
    solver._ik_cache = measured_q[:5].copy()
    try:
        above, _ = solver.highest_ik(center, 0.075 + GRASP_DEPTH, solver.pinch)
        above[-1] = solver.opening
        down = solver.ik(center, solver.pinch)
        down[-1] = solver.opening
        closed = down.copy()
        closed[-1] = solver.pinch
        lift, _ = solver.highest_ik(center, 0.095 + GRASP_DEPTH, solver.pinch)
        return [measured_q, above, down, closed, closed, lift, lift], True
    except ValueError:
        return [measured_q] * 7, False


@torch.inference_mode()
def run(options):
    torch.set_num_threads(1)
    torch.manual_seed(options.seed)
    cfg = SimpleNamespace(
        device=options.device, scene=RIG / "plate_scene.xml", teacher_checkpoint=options.teacher_checkpoint,
        references=options.references, frame0_probability=1.0, steps=16, kickstart_updates=0,
        teacher_timing="state", teacher_lift_lead=True, teacher_max_seconds=120.0, reward_mode="milestone",
        objective_version=3, no_reference=True, progress_clock=True, camera_every=1, heightmap_source="rgb",
        progress_window=0, progress_prior=0.02, max_lag_frames=200,
    )
    env = RecoveryEnv(cfg, options.cases, "eval", profile="offset", evaluation=True, seed=options.seed)
    cases = torch.as_tensor(spread_case_ids(env.inner.refs.clip_count, options.cases, options.seed), device=env.device)
    localizer = torch.jit.load(str(Path(__file__).with_name("handoff_localizer.ts")), map_location=env.device).eval()
    # Only the rig's forward/inverse arm kinematics are needed for these waypoints.
    solver = TwoCamTrial.__new__(TwoCamTrial)
    Trial.__init__(solver, env.physics.sim.mj_model)
    solver.opening, solver.pinch = 0.56, 0.16
    solver.jaw_target, solver.jaw_signed = np.array([0.0, 1.0, 0.0]), False
    output = {"seed": options.seed, "case_ids": cases.tolist(), "conditions": {}}
    for condition in ("handoff_xy", "camera_xy"):
        env.reset_cases(cases, options.seed, camera_seed=options.seed)
        observations = env.get_observations()
        images = _image_hashes(observations, options.cases)
        xy = env.physics.tip_midpoint[:, :2].clone()
        if condition == "camera_xy":
            assert images == output["conditions"]["handoff_xy"]["initial_camera_sha256"]
            xy += localizer(observations["heightmap"], xy - env.inner.plate_center)
        measured = env.physics.qpos[:, :6].cpu().numpy()
        plans = [joint_waypoints(solver, target, q) for target, q in zip(xy.cpu().numpy(), measured, strict=True)]
        waypoints = torch.as_tensor(np.asarray([points for points, _ in plans]), device=env.device, dtype=torch.float32)
        wrong = torch.zeros(options.cases, device=env.device, dtype=torch.bool)
        pinch, lift = wrong.clone(), wrong.clone()
        # Each target passes through the 80 ms decision and the normal 16-servo-tick interpolation.
        for stage, ticks in enumerate((15, 15, 10, 5, 18, 5)):
            for step in range(1, ticks + 1):
                t = step / ticks
                blend = t**3 * (10 + t * (-15 + 6 * t))
                command = torch.lerp(waypoints[:, stage], waypoints[:, stage + 1], blend)
                _, _, _, extras = env._step((command - env.physics.qpos[:, :6]) / env.scale, None)
                metrics = extras["task_metrics"]
                wrong |= metrics["wrong_grip"]
                pinch |= metrics["milestone_first_pinch"]
                lift |= metrics["milestone_lifted"]
        clean = lift & ~wrong
        output["conditions"][condition] = {
            "pinches": int(pinch.sum()), "lifts": int(lift.sum()), "clean_lifts": int(clean.sum()),
            "wrong_grips": int(wrong.sum()), "reachable": sum(reachable for _, reachable in plans),
            "case_clean_lifts": clean.tolist(), "case_wrong_grips": wrong.tolist(), "initial_camera_sha256": images,
        }
        print(f"{condition}  {int(clean.sum())}/{options.cases} clean lifts, {int(wrong.sum())} wrong grips", flush=True)
    if options.output:
        options.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=RIG / "bank_wide/references.npz")
    parser.add_argument("--seed", type=int, default=619387)
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())
