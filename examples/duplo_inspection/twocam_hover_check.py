# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare the sensor actor, a stationary gripper and teacher commands on matching starts."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

from twocam_recovery import _image_hashes, _isolated_policy, spread_case_ids

DRIVERS = ("park", "teacher_chunk", "teacher_endpoint", "student", "student_clock_zero")


@torch.no_grad()
def measure_acquisition(env, actor=None, *, driver="student", seed, decisions, case_offset=0, case_ids=None):
    """Measure physical pickup and episodic return over a specified decision budget."""
    if not env.inner.evaluation or decisions < 1 or driver not in DRIVERS:
        raise ValueError("Expected an evaluation environment, a known controller and a positive decision budget")
    student_driver = driver in ("student", "student_clock_zero")
    if student_driver and actor is None:
        raise ValueError("The student controller requires a policy")
    if driver == "student_clock_zero" and not getattr(actor, "progress_clock", False):
        raise ValueError("Clock ablation requires a checkpoint trained with a public progress clock")
    device, n = torch.device(env.device), env.num_envs
    gpu = device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else None)
    old_label_steps = env.label_steps
    cases = (torch.arange(n, device=device) + case_offset if case_ids is None
             else torch.as_tensor(case_ids, device=device, dtype=torch.long))
    try:
        with torch.random.fork_rng(devices=[gpu] if gpu is not None else []), (
            _isolated_policy(actor) if student_driver else nullcontext()
        ):
            torch.random.default_generator.manual_seed(seed)
            if gpu is not None:
                torch.cuda.default_generators[gpu].manual_seed(seed)
            env.label_steps = env.common_step_counter + decisions + 1 if driver.startswith("teacher_") else 0
            env.reset_cases(cases, seed, camera_seed=seed)
            obs = env.get_observations()
            initial_images = _image_hashes(obs, n)
            initial_offsets = (env.inner.start_achieved_offset * 1000).tolist()
            hold = env.last_target.clone()
            start = env.physics.tip_midpoint.clone()
            zeros = torch.zeros(n, device=device)
            returns, descent = zeros.clone(), zeros.clone()
            components = {}
            initial_action = None
            first_pinch = torch.full_like(cases, -1)
            first_lift = torch.full_like(cases, -1)
            complete, wrong, truncated = (zeros.bool() for _ in range(3))
            teacher_mask = torch.ones(n, device=device, dtype=torch.bool) if driver == "teacher_chunk" else None
            for step in range(1, min(decisions, env.max_episode_length) + 1):
                live = ~env.inner.finished.clone()
                if student_driver:
                    actor_obs = obs
                    if driver == "student_clock_zero":
                        actor_obs = {key: obs[key] for key in ("proprio", "heightmap", "wrist")}
                        actor_obs["clock"] = torch.zeros_like(obs["clock"])
                    action = actor(actor_obs, stochastic_output=False)
                    if step == 1:
                        initial_action = action.tolist()
                elif driver == "park":
                    action = (hold - env.physics.qpos[:, :6]) / env.scale
                else:
                    action = obs["teacher"]
                obs, reward, _, extras = env._step(action, teacher_mask)
                m = extras["task_metrics"]
                returns += reward * live
                for name, values in m.items():
                    if name.startswith("milestone_event_") or name in (
                        "milestone_shaping", "milestone_action_cost", "milestone_harm_cost", "milestone_drop_cost",
                        "milestone_terminal_rollback_cost",
                    ):
                        if name not in components:
                            components[name] = zeros.clone()
                        components[name] += values.float().reshape(n, -1).sum(-1) * live
                descent = torch.maximum(descent, (start[:, 2] - env.physics.tip_midpoint[:, 2]) * live)
                first_pinch = torch.where(live & m["milestone_first_pinch"] & (first_pinch < 0), step, first_pinch)
                first_lift = torch.where(live & m["milestone_lifted"] & (first_lift < 0), step, first_lift)
                complete |= live & m["complete"]
                wrong |= live & m["wrong_grip_seen"]
                truncated |= live & m["truncated"]
                if bool(env.inner.finished.all()):
                    break
            lifted = first_lift >= 0
            return {
                "driver": driver, "cases": n, "seed": seed, "decision_budget": decisions, "executed_decisions": step,
                "case_ids": cases.tolist(), "initial_camera_sha256": initial_images, "initial_offsets_mm": initial_offsets,
                "initial_student_action": initial_action,
                "pinches": int((first_pinch >= 0).sum()), "lifts": int(lifted.sum()),
                "clean_lifts": int((lifted & ~wrong).sum()), "completed": int(complete.sum()),
                "wrong_grips": int(wrong.sum()), "timeouts": int(truncated.sum()), "mean_return": float(returns.mean()),
                "mean_episode_components": {key: float(value.mean()) for key, value in components.items()},
                "per_case_return": returns.tolist(), "first_pinch_decision": first_pinch.tolist(),
                "first_lift_decision": first_lift.tolist(), "max_tip_descent_mm": (1000 * descent).tolist(),
            }
    finally:
        env.label_steps = old_label_steps


def main():
    from twocam_distill import DEFAULT_TEACHER, RIG, checkpoint_observation_config
    from twocam_milestones import CURRENT_OBJECTIVE_VERSION
    from twocam_ppo import RecoveryEnv, load_baseline, sha256, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--scene", type=Path, default=RIG / "plate_scene.xml")
    parser.add_argument("--references", type=Path, default=RIG / "bank/references.npz")
    parser.add_argument("--seed", type=int, default=5123)
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--spread-cases", action="store_true", help="Cover the full evaluation bank with a small case set")
    parser.add_argument("--decisions", type=int, default=1500)
    parser.add_argument("--drivers", nargs="+", choices=DRIVERS,
                        default=("park", "teacher_chunk", "teacher_endpoint", "student"))
    parser.add_argument("--objective-version", type=int, choices=(1, 2, 3), default=CURRENT_OBJECTIVE_VERSION)
    parser.add_argument("--teacher-lift-lead", action="store_true",
                        help="Also use the grounded-pinch lift command with the legacy reward")
    parser.add_argument("--device", default="cuda:0")
    parser.set_defaults(frame0_probability=1., steps=16, kickstart_updates=1, teacher_timing="state",
                        teacher_max_seconds=120., reward_mode="milestone", progress_window=0,
                        progress_prior=.02, max_lag_frames=200)
    args = parser.parse_args()
    if args.cases < 1 or args.decisions < 1:
        parser.error("Use positive case and decision counts")
    saved = torch.load(args.student_checkpoint, map_location="cpu", weights_only=True)
    if "student_state_dict" not in saved and "actor_state_dict" in saved:
        saved = {"infos": saved["infos"]["rig"], "student_state_dict":
                 {k: v for k, v in saved["actor_state_dict"].items() if not k.startswith("distribution.")}}
    contract = checkpoint_observation_config(saved)
    if not contract["no_reference"]:
        parser.error("Use a reference-free student checkpoint")
    args.no_reference, args.heightmap_source = True, contract["heightmap_source"]
    args.camera_every = contract["camera_every"]
    args.progress_clock = contract["progress_clock"]
    env = RecoveryEnv(args, args.cases, "eval", profile="offset", evaluation=True, seed=args.seed)
    actor, _ = load_baseline(args, env.get_observations(), saved)
    reports = {}
    cases = spread_case_ids(env.inner.refs.clip_count, args.cases, args.seed) if args.spread_cases else None
    drivers = list(dict.fromkeys(args.drivers))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"student_sha256": sha256(args.student_checkpoint), "teacher_sha256": sha256(args.teacher_checkpoint),
                "bank_sha256": sha256(args.references), "objective_version": args.objective_version,
                "teacher_lift_lead": env.teacher_lift_lead, "progress_clock": args.progress_clock}
    for driver in drivers:
        row = measure_acquisition(env, actor, driver=driver, seed=args.seed, decisions=args.decisions, case_ids=cases)
        if reports and row["initial_camera_sha256"] != next(iter(reports.values()))["initial_camera_sha256"]:
            raise RuntimeError("Controllers received different camera observations at reset")
        reports[driver] = row
        write_json(args.output, {**metadata, "complete": len(reports) == len(drivers), "controllers": reports})
        print(f"{driver}: {row['pinches']} pinches, {row['lifts']} lifts, {row['completed']} handoffs "
              f"on {row['cases']} starts; mean return {row['mean_return']:.3f}", flush=True)


if __name__ == "__main__":
    main()
