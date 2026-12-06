# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Camera-guided acquisition and learned inspection goals for the SO-101 rig.

Fit uses only certified train demonstrations. Inference takes the calibrated
RGB-derived map and measured joint angles. Each grasp has two possible wrist
branches, whose view targets must not be averaged across the roll joint limit.
The mjlab benchmark scores the actual target contacts and camera visibility.
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from twocam_distill import RIG, sha256
from twocam_staged_policy import LATER_PHASES, StagedInspection, near_placement


VIEW_PREFIXES = ("view_g0_+", "view_g0_-")


def fit_view_goals(references, output):
    """Fit one pair of camera presentation goals for each physical wrist branch."""
    from twocam_ppo import write_json

    with np.load(references, allow_pickle=False) as bank:
        rows = np.flatnonzero((bank["split"] == "train") & bank["certified"])
        phase, controls, lengths = bank["phase"][rows], bank["controls"][rows], bank["lengths"][rows]
        clip_ids = bank["clip_ids"][rows].tolist()
    samples = {False: [], True: []}
    later = {False: [], True: []}
    for names, actions, length in zip(phase, controls, lengths, strict=True):
        names = names[:length]
        closed = np.flatnonzero(names == "settle_grasp_0")
        views = [np.flatnonzero(np.char.startswith(names, prefix)) for prefix in VIEW_PREFIXES]
        if len(closed) and all(len(idx) for idx in views):
            wrist_positive = bool(actions[closed[-1] - 1, -1, 4] >= 0)
            samples[wrist_positive].append([actions[idx[len(idx) // 2] - 1, -1] for idx in views])
            stages = [np.flatnonzero(np.char.startswith(names, prefix)) for prefix in LATER_PHASES]
            if all(len(idx) for idx in stages):
                later[wrist_positive].append([actions[idx[-1] - 1, -1] for idx in stages])
    if not all(samples.values()):
        raise ValueError("Both grasp wrist branches require certified train examples")
    targets = np.stack([np.median(samples[branch], axis=0) for branch in (False, True)]).astype(np.float32)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "view_goals.npy", targets, allow_pickle=False)
    followup = np.stack([np.median(later[branch], axis=0) for branch in (False, True)]).astype(np.float32)
    np.save(output / "placement_goals.npy", followup, allow_pickle=False)
    write_json(output / "fit.json", {"source_sha256": sha256(references), "split": "train",
               "certified_clips": clip_ids, "samples_by_negative_positive_wrist": [len(s) for s in samples.values()],
               "view_goal_sha256": sha256(output / "view_goals.npy"),
               "placement_goal_sha256": sha256(output / "placement_goals.npy"), "later_stages": list(LATER_PHASES)})


def simulation_config(args):
    return SimpleNamespace(
        device=args.device, scene=args.scene, teacher_checkpoint=args.teacher_checkpoint, references=args.references,
        frame0_probability=1.0, steps=16, kickstart_updates=0, teacher_timing="state", teacher_lift_lead=True,
        teacher_max_seconds=120.0, reward_mode="milestone", objective_version=3, no_reference=True,
        progress_clock=True, camera_every=1, heightmap_source="rgb", progress_window=0, progress_prior=0.02,
        max_lag_frames=200,
    )


def video_frame(writer, env, sensors, metrics, wrong, indices, labels, step, stage):
    import cv2

    fixed = [image[indices].cpu().numpy() for image in env.vision.fixed_rgb()]
    wrist = sensors["wrist"][indices].permute(0, 2, 3, 1).cpu().numpy()
    frame = np.zeros((192 * len(indices), 768, 3), np.uint8)
    for row, (world, clip) in enumerate(zip(indices, labels, strict=True)):
        panel = frame[192 * row:192 * (row + 1)]
        for col, image in enumerate((fixed[0][row], fixed[1][row], wrist[row])):
            panel[24:168, 256 * col:256 * (col + 1)] = cv2.resize(image, (256, 144), interpolation=cv2.INTER_NEAREST)
        sides = int(metrics["milestone_face_mask"][world, 1:].sum())
        header = f"Clip {clip}    {step * .08:.2f} s    {stage.replace('_', ' ')}"
        outcome = (f"Top / side / wrist RGB       sides {sides}/4     set-down "
                   f"{int(metrics['milestone_setdown'][world])}     handoff {int(metrics['milestone_handoff'][world])}"
                   f"     wrong grip {int(wrong[world])}")
        for text, y in ((header, 17), (outcome, 185)):
            cv2.putText(panel, text, (5, y), cv2.FONT_HERSHEY_SIMPLEX, .46, (245, 245, 245), 1, cv2.LINE_AA)
    writer.send(frame)


@torch.inference_mode()
def benchmark(args, video=None):
    from twocam_ppo import RecoveryEnv, load_baseline, write_json
    from twocam_milestones import LIFT_CLEARANCE_M
    from twocam_recovery import _image_hashes, spread_case_ids
    from twocam_support_gate import support_features

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cfg = simulation_config(args)
    env = RecoveryEnv(cfg, args.cases, args.split, profile="offset", evaluation=True, seed=args.seed)
    yaw_model = torch.jit.load(str(args.yaw_model), map_location=args.device).eval() if args.yaw_model else None
    residual = torch.jit.load(str(args.grasp_residual), map_location=args.device).eval() if args.grasp_residual else None
    policy = StagedInspection(env.physics.sim.mj_model, torch.jit.load(str(args.localizer), map_location=args.device),
                              args.view_goals, yaw_model, residual)
    if args.case_indices:
        indices = json.loads(args.case_indices.read_text())
        if (not isinstance(indices, list) or len(indices) != args.cases
                or any(type(i) is not int or not 0 <= i < env.inner.refs.clip_count for i in indices)
                or len(set(indices)) != args.cases):
            raise ValueError("Supply one distinct valid split index per world")
    else:
        indices = spread_case_ids(env.inner.refs.clip_count, args.cases, args.seed)
    cases = torch.as_tensor(indices, device=env.device)
    env.reset_cases(cases, args.seed, camera_seed=args.seed)
    obs = env.get_observations()
    camera_hashes = _image_hashes(obs, args.cases)
    report = {"seed": args.seed, "case_ids": cases.tolist(), "clip_ids": [str(env.inner.refs.clip_ids[i]) for i in cases.tolist()],
              "split": args.split, "cases": args.cases, "initial_camera_sha256": camera_hashes,
              "initial_offset_mm": (env.inner.start_achieved_offset * 1000).tolist(),
              "localizer_sha256": sha256(args.localizer), "view_goals_sha256": sha256(args.view_goals),
              "yaw_model_sha256": sha256(args.yaw_model) if args.yaw_model else None,
              "grasp_residual_sha256": sha256(args.grasp_residual) if args.grasp_residual else None,
              "post_pickup": args.post_pickup, "milestone_objective": 3,
              "centered_release": args.centered_release if args.post_pickup == "full" else None,
              "stages": {}}
    if video is not None:
        video_indices = [report["clip_ids"].index(clip) for clip in args.video_clips]
        report["video"] = {"path": args.video.name, "clips": args.video_clips, "frames_per_second": 12.5}
    actor = None
    if args.post_pickup == "student":
        checkpoint = torch.load(args.student_checkpoint, map_location="cpu", weights_only=True)
        actor, _ = load_baseline(cfg, obs, checkpoint)
        actor.reset()
        report["student_sha256"] = sha256(args.student_checkpoint)
    wrong = torch.zeros(args.cases, dtype=torch.bool, device=env.device)
    dropped = torch.zeros_like(wrong)
    gate = torch.jit.load(str(args.support_gate), map_location=env.device).eval() if args.support_gate else None
    public_keys = ("proprio", "heightmap", "wrist")
    sensors = {key: obs[key] for key in public_keys}
    stream = policy.commands(sensors, through="hold" if actor is not None else args.post_pickup,
                             placement_goals=args.placement_goals, support_gate=gate, depths_mm=args.support_depths_mm,
                             centered_release=args.centered_release)
    decision = next(stream)
    report["reachable"] = policy.reachable
    if args.placement_goals is not None:
        report["placement_goals_sha256"] = sha256(args.placement_goals)
        report["support_descent_mm"] = args.support_depths_mm
    captured, supported, proximity, release_checks = [], [], [], []
    last_support = None
    steps = 0

    def score_stage():
        side = metrics["milestone_face_mask"][:, 1:].sum(-1)
        pinch = metrics["milestone_first_pinch"]
        lifted = metrics["milestone_lifted"]
        held = (env.inner.contacts[:, :2].all(-1) & ~env.inner.contacts[:, 2]
                & (metrics["milestone_bottom_clearance_m"] >= LIFT_CLEARANCE_M))
        row = {"seconds": round(steps * .08, 2), "clean_target_lifts": int((lifted & ~wrong).sum()),
               "correct_airborne_now": int((held & lifted & ~wrong).sum()),
               "one_side_or_more": int(((side >= 1) & ~wrong).sum()),
               "two_sides": int(((side >= 2) & ~wrong).sum()), "wrong_grips": int(wrong.sum()),
               "target_pinches": int(pinch.sum()), "drops": int(dropped.sum()),
               "complete": int(metrics["milestone_handoff"].sum()),
               "setdowns": int((metrics["milestone_setdown"] & ~wrong).sum()),
               "second_grasps": int((metrics["milestone_reacquired"] & ~wrong).sum()),
               "completed_clean_by_case": (metrics["milestone_handoff"] & ~wrong).tolist(),
               "setdown_by_case": (metrics["milestone_setdown"] & ~wrong).tolist(),
               "second_grasp_by_case": (metrics["milestone_reacquired"] & ~wrong).tolist(),
               "clean_airborne_by_case": (held & lifted & ~wrong).tolist(),
               "clean_lift_by_case": (lifted & ~wrong).tolist(), "target_face_mask": metrics["milestone_face_mask"].tolist(),
               "wrong_grip_by_case": wrong.tolist(), "drop_by_case": dropped.tolist()}
        if decision.stage.startswith("support"):
            row["physically_ready_to_open"] = last_support.tolist()
            row["table_clearance_mm"] = (metrics["milestone_table_clearance_m"] * 1000).tolist()
        report["stages"][decision.stage] = row

    while True:
        if decision.stage == "release" and "release_gate" not in report:
            ready = policy.release_requested
            report["release_gate"] = {"sha256": sha256(args.support_gate), "opened": ready.tolist(),
                                      "physically_supported_when_commanded": last_support.tolist(),
                                      "false_open": int((ready & ~last_support).sum())}
        action = (decision.target - obs["proprio"][:, :6]) / env.scale
        if actor is not None:
            # Warm the old student's recurrent state throughout the same camera-guided pickup.
            student_action = actor({**sensors, "clock": obs["clock"]})
            if decision.stage in ("side_1", "side_2", "hold"):
                action = student_action
        obs, _, _, extras = env._step(action, None)
        metrics = extras["task_metrics"]
        sensors = {key: obs[key] for key in public_keys}
        wrong |= metrics["wrong_grip"]
        dropped |= metrics["milestone_event_drop"]
        steps += 1
        if video is not None:
            video_frame(video, env, sensors, metrics, wrong, video_indices, args.video_clips, steps, decision.stage)
        if decision.placement_goal is not None:
            # Simulator-only target for fitting and auditing the camera detector.
            last_support = (env.milestones._support_armed & env.inner.contacts[:, :2].all(-1)
                            & (metrics["milestone_table_clearance_m"] <= .003) & ~wrong)
            if args.capture_support:
                captured.append(support_features(sensors).cpu())
                supported.append(last_support.cpu())
                proximity.append(near_placement(sensors, decision.placement_goal).cpu())
                if decision.last_in_stage and decision.stage.startswith("support"):
                    release_checks.append(len(captured) - 1)
        if decision.last_in_stage:
            score_stage()
        try:
            decision = stream.send(sensors)
        except StopIteration:
            break
    if args.capture_support:
        args.capture_support.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"x": torch.stack(captured), "supported": torch.stack(supported),
                    "near": torch.stack(proximity), "release_checks": release_checks,
                    "clip_ids": report["clip_ids"], "split": args.split, "seed": args.seed}, args.capture_support)
    last = report["stages"][decision.stage]
    write_json(args.output, report)
    print(f"{args.post_pickup} on {args.cases} starts: {last['clean_target_lifts']} clean lifts, "
          f"{last['correct_airborne_now']} still held, {last['two_sides']} two-side inspections, "
          f"{last['complete']} handoffs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("fit")
    fit.add_argument("--references", type=Path, default=RIG / "bank_wide/references.npz")
    fit.add_argument("--output", type=Path, required=True)
    run = modes.add_parser("eval")
    run.add_argument("--references", type=Path, default=RIG / "bank_wide/references.npz")
    run.add_argument("--scene", type=Path, default=RIG / "plate_scene.xml")
    run.add_argument("--teacher-checkpoint", type=Path, required=True)
    run.add_argument("--student-checkpoint", type=Path)
    run.add_argument("--view-goals", type=Path, required=True)
    run.add_argument("--placement-goals", type=Path)
    run.add_argument("--support-gate", type=Path)
    run.add_argument("--capture-support", type=Path)
    run.add_argument("--support-depths-mm", type=float, nargs="+", default=[0., 3., 6.])
    run.add_argument("--centered-release", action=argparse.BooleanOptionalAction, default=True,
                     help="Move the arm to keep the fingertip midpoint fixed while opening")
    run.add_argument("--localizer", type=Path, default=RIG / "visual_pickup_probe_dec06/handoff_localizer.ts")
    run.add_argument("--yaw-model", type=Path, help="RGB estimate of the upright brick's fourfold grasp orientation")
    run.add_argument("--grasp-residual", type=Path, help="Optional validated PPO correction to the visual grasp")
    run.add_argument("--cases", type=int, default=32)
    run.add_argument("--case-indices", type=Path, help="JSON list of distinct indices into the chosen bank split")
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--split", choices=("train", "eval"), default="eval")
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--post-pickup", choices=("student", "hold", "views", "support", "full"), default="views")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--video", type=Path, help="Write native top, side and wrist observations for selected clips")
    run.add_argument("--video-clips", nargs="+", help="Original bank clip identifiers in the chosen evaluation batch")
    args = parser.parse_args()
    if args.mode == "fit":
        fit_view_goals(args.references, args.output)
    else:
        if args.cases < 1 or (args.post_pickup == "student" and args.student_checkpoint is None):
            parser.error("A positive case count and a checkpoint for student control are required")
        if args.post_pickup in ("support", "full") and args.placement_goals is None:
            parser.error("Placement requires --placement-goals from the fit command")
        if args.post_pickup == "full" and args.support_gate is None:
            parser.error("Release requires a fitted --support-gate")
        if args.capture_support and (args.split != "train" or args.post_pickup != "support"):
            parser.error("Gate training captures require --split train --post-pickup support")
        if (args.support_depths_mm[0] != 0 or sorted(set(args.support_depths_mm)) != args.support_depths_mm
                or not all(np.isfinite(args.support_depths_mm)) or max(args.support_depths_mm) > 10):
            parser.error("Use increasing support depths starting at zero, up to 10 mm on this rig")
        if bool(args.video) != bool(args.video_clips):
            parser.error("Recording requires both --video and --video-clips")
        if args.video:
            import imageio_ffmpeg
            args.video.parent.mkdir(parents=True, exist_ok=True)
            with closing(imageio_ffmpeg.write_frames(str(args.video), (768, 192 * len(args.video_clips)),
                                                     fps=12.5, codec="libx264", pix_fmt_out="yuv420p")) as writer:
                writer.send(None)
                benchmark(args, video=writer)
        else:
            benchmark(args)


if __name__ == "__main__":
    main()
