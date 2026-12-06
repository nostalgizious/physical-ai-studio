# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Replay paired nominal and delayed teacher decisions in the real mjlab environment."""

import argparse
import json
from pathlib import Path

import torch

from twocam_distill import DEFAULT_TEACHER, RIG, VisionDistillEnv, sha256


@torch.inference_mode()
def check(args):
    physical = getattr(args, "ppo_milestones", False)
    cases = [0, 0, 1, 1]
    if physical:
        from twocam_ppo import RecoveryEnv

        cases.append(0)  # Stationary control observes the same initial top face.
        env = RecoveryEnv(args, len(cases), "eval", profile="offset", evaluation=True, seed=args.seed)
        env.label_steps = env.max_episode_length + 1
    else:
        env = VisionDistillEnv(args, len(cases), "eval", evaluation=True, seed=args.seed)
    device = env.device
    env.reset_cases(torch.tensor(cases, device=device), args.seed)
    obs = env.get_observations()
    assert not obs["plan"].any()
    public_clock = getattr(env, "progress_clock", None)
    if public_clock is None:
        assert not obs["clock"].any()
    else:
        torch.testing.assert_close(obs["clock"], public_clock.features())
    offsets = (env.inner.start_achieved_offset * 1000).tolist()
    delayed = torch.tensor([i in (1, 3) for i in range(len(cases))], device=device)
    idle_target = env.last_target[-1].clone()
    label = obs["teacher"].clone()
    env.inner.elapsed_s[delayed] += 2
    env.inner.episode_length_buf[delayed] += 25
    if public_clock is not None:
        public_clock.elapsed_s[delayed] += 2
    env._label()
    clock_delta = float((env._label_delta - label).abs().max())
    env.inner.elapsed_s[delayed] -= 2
    env.inner.episode_length_buf[delayed] -= 25
    if public_clock is not None:
        public_clock.elapsed_s[delayed] -= 2
    assert clock_delta == 0, "Changing only the elapsed time changed a teacher label"

    start = None
    delay_decisions = 18
    first_grip = torch.full((len(cases),), -1, device=device, dtype=torch.long)
    end_decision = torch.full_like(first_grip, -1)
    completed = torch.zeros_like(delayed)
    failures, truncated = completed.clone(), completed.clone()
    finished_views = torch.zeros_like(first_grip)
    returns = torch.zeros(len(cases), device=device)
    idle_return_after_settling = None
    for step in range(env.max_episode_length + 1):
        frame = env.inner.frame
        phase_id = env.inner.refs.phase[env.inner.clip[1], frame[1]]
        if start is None and frame[1] >= 70 and env.inner.refs.phase_names[phase_id] == "approach_0":
            start = step
            held_target = env.last_target.clone()
            frames_before_hold = frame.tolist()
        execute_teacher = torch.ones_like(delayed)
        action = env._label_delta.clone()
        if start is not None and start <= step < start + delay_decisions:
            execute_teacher[delayed] = False
            action[delayed] = (held_target[delayed] - env.physics.qpos[delayed, :6]) / env.scale
        if physical:
            execute_teacher[-1] = False
            action[-1] = (idle_target - env.physics.qpos[-1, :6]) / env.scale
        _, reward, done, extras = env._step(action, execute_teacher)
        returns += reward
        if physical and step == 124:
            idle_return_after_settling = float(returns[-1])
        if start is not None and step + 1 == start + delay_decisions:
            frames_after_hold = env.inner.frame.tolist()
        metrics = extras["task_metrics"]
        first_grip = torch.where((first_grip < 0) & metrics["held"], step + 1, first_grip)
        end_decision = torch.where((end_decision < 0) & done, step + 1, end_decision)
        completed |= metrics["complete"]
        failures |= metrics["failure"]
        truncated |= metrics["truncated"]
        faces = metrics["milestone_face_mask"] if physical else extras["views_held"]
        finished_views = torch.maximum(finished_views, faces.sum(-1))
        if env.inner.finished.all():
            break
    assert start is not None and end_decision.min() > start + delay_decisions
    result = {
        "clock_shift_s": 2.0, "max_teacher_action_change": clock_delta, "seed": args.seed,
        "progress_clock": public_clock is not None, "teacher_sha256": sha256(args.teacher_checkpoint),
        "bank_sha256": sha256(args.references), "objective_version": getattr(args, "objective_version", 1),
        "hold_start_decision": start, "hold_duration_s": delay_decisions * 0.08,
        "frames_before_hold": frames_before_hold, "frames_after_hold": frames_after_hold,
        "cases": [
            {"case": case, "delayed": bool(delayed[i]), "start_offset_mm": offsets[i],
             "first_airborne_grasp_s": float(first_grip[i]) * 0.08 if first_grip[i] >= 0 else None,
             "end_s": float(end_decision[i]) * 0.08, "views_held": int(finished_views[i]),
             **({"stationary": i == len(cases) - 1, "physical_return": float(returns[i]),
                 "inspected_faces": faces[i].tolist()} if physical else {}),
             "completed": bool(completed[i]), "failure": bool(failures[i]), "truncated": bool(truncated[i])}
            for i, case in enumerate(cases)
        ],
    }
    if physical:
        result["stationary_return_after_10s"] = idle_return_after_settling
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if physical:
        if (not completed[:-1].all() or not (finished_views[:-1] == 5).all() or failures.any()
                or truncated[:-1].any() or not truncated[-1] or completed[-1] or finished_views[-1] > 1
                or abs(float(returns[-1]) - idle_return_after_settling) > 0.005):
            raise RuntimeError("Milestone timing or stationary control check failed")
    elif not completed.all() or failures.any() or truncated.any() or not (finished_views == len(env.view_phases)).all():
        raise RuntimeError("At least one paired roll-out missed an inspection view or the handoff")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=5123)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ppo-milestones", action="store_true",
                        help="Verify physical PPO returns on two offset starts, delayed repeats and an idle control")
    parser.add_argument("--teacher-checkpoint", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--references", type=Path, default=RIG / "bank/references.npz")
    parser.add_argument("--progress-clock", action="store_true")
    parser.add_argument("--objective-version", type=int, choices=(1, 2, 3), default=1)
    parser.set_defaults(scene=RIG / "plate_scene.xml", frame0_probability=0.8, offset_starts=True,
                        camera_every=1, progress_window=0, progress_prior=0.0, max_lag_frames=0,
                        no_reference=True, heightmap_source="rgb", teacher_timing="state", teacher_max_seconds=120.0)
    parser.set_defaults(reward_mode="milestone", kickstart_updates=1, steps=16)
    args = parser.parse_args()
    if args.output is None:
        filename = "ppo_milestone_delay_check.json" if args.ppo_milestones else "teacher_delay_check.json"
        args.output = RIG / "rgb_height_replay" / filename
    check(args)
