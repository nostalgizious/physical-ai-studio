# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Score camera-estimated IK plans on held-out rig layouts in mjlab.

Every case starts at the displaced handoff hover over one of six bricks. The
planner sees only the RGB height map and the joint encoders at handoff
(``ikplan_scene``), plans the whole inspection in an imagined single-brick scene
(``ikplan_planner``), and a tracker executes it in the six-brick physics. Success
is the physical milestone objective (``twocam_milestones``, version 3): pinch,
lift, side faces seen by the fixed cameras, controlled set-down, regrasp on the
other face pair and a studs-up handoff. No tracker here reads simulator state.

Stage ``controller`` runs the deployable ``ikplan_controller.IkPlanController``
(the class the hardware loop uses) in every world: estimate, plan, play, and by
default look again before the regrasp. ``--no-relook`` plays one plan open loop.

Stage ``plan`` writes the estimates and plans of a batch of cases, and stage
``track`` executes them with a tracker that needs its own simulator rig:

* ``student``: a plan-conditioned camera student tracks the camera-made plan
  (it receives exactly the plan features and cue it was distilled with).
* ``teacher``: the privileged residual tracker on the bank's privileged plan, as
  the reference point on the same starts and score.
* ``open_loop``: the planned joint targets, one endpoint per 80 ms decision.

    PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl <mjlab python> \\
      examples/duplo_inspection/ikplan_eval.py controller --cases 48 --seed 5101 --output /tmp/ikplan/controller.json
    ... ikplan_eval.py plan --cases 48 --seed 5101 --output /tmp/ikplan/plans.npz
    ... ikplan_eval.py track --plans /tmp/ikplan/plans.npz --tracker student --student-checkpoint PATH \\
          --output /tmp/ikplan/student.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ikplan_controller import IkPlanController, make_pool, usable
from ikplan_limits import JointLimits
from ikplan_planner import CLIP_KEYS, decision_targets, plan_many
from ikplan_scene import SceneEstimator, yaw_error_deg
from twocam_deploy_contract import ACTION_CLIP, JOINT_NAMES
from twocam_distill import RIG, sha256

WIDE = {"references": RIG / "bank_wide/references.npz",
        "teacher_checkpoint": RIG / "teacher_wide_plate_v1/plate_checkpoint_001000.pt"}
MILESTONES = ("top_seen", "first_pinch", "lifted", "setdown", "reacquired", "handoff")


def make_env(args, *, heightmap_source: str, with_plan: bool, timing: str = "clock"):
    from twocam_ppo import RecoveryEnv

    cfg = SimpleNamespace(
        device=args.device, scene=RIG / "plate_scene.xml", teacher_checkpoint=args.teacher_checkpoint,
        references=args.references, frame0_probability=1.0, steps=16, kickstart_updates=0,
        teacher_timing=timing, teacher_lift_lead=timing == "state", teacher_max_seconds=120.0,
        reward_mode="milestone", objective_version=3, no_reference=not with_plan,
        progress_clock=not with_plan, camera_every=1, heightmap_source=heightmap_source, progress_window=0,
        progress_prior=0.02, max_lag_frames=200,
    )
    env = RecoveryEnv(cfg, args.cases, args.split, profile=args.profile, evaluation=True, seed=args.seed)
    if not hasattr(env.inner, "physical_time_limit_decisions"):
        # Reference-clock rigs set no physical cap; the milestone objective needs one (120 s,
        # or longer when the rig's speed limits stretch the episode).
        env.inner.physical_time_limit_decisions = max(1500, getattr(args, "max_decisions", 0) + 50)
    return env


def rig_limits(args) -> JointLimits | None:
    """The physical rig's joint ranges and speeds, when the run should respect them."""
    if args.rig is None:
        return None
    limits = JointLimits.from_rig(args.rig)
    lower, upper, velocity = np.degrees(limits.lower), np.degrees(limits.upper), np.degrees(limits.max_velocity)
    names = list(JOINT_NAMES)
    for item in args.limit_override or []:
        name, _, interval = item.partition("=")
        low, _, high = interval.partition(":")
        lower[names.index(name)], upper[names.index(name)] = float(low), float(high)
    if args.max_speed_deg_s is not None:
        velocity[:] = args.max_speed_deg_s
    return JointLimits.from_degrees(lower, upper, velocity)


def case_ids(env, args) -> torch.Tensor:
    from twocam_recovery import spread_case_ids

    return torch.as_tensor(spread_case_ids(env.inner.refs.clip_count, args.cases, args.seed), device=env.device)


def true_target(env) -> tuple[np.ndarray, np.ndarray]:
    """Diagnostics only: the simulator's target XY and yaw."""
    pose = env.physics.object_poses[:, 0].cpu().numpy()
    w, x, y, z = pose[:, 3:].T
    return pose[:, :2], np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Scoreboard:
    """Physical milestone evidence accumulated over one batch of episodes."""

    def __init__(self, n: int, device):
        self.wrong = torch.zeros(n, dtype=torch.bool, device=device)
        self.drops = torch.zeros(n, dtype=torch.long, device=device)
        self.metrics = None
        self.steps = 0

    def update(self, metrics: dict) -> None:
        self.metrics = metrics
        self.wrong |= metrics["wrong_grip"]
        self.drops += metrics["milestone_event_drop"].long()
        self.steps += 1

    def report(self) -> dict:
        m = self.metrics
        faces = m["milestone_face_mask"]
        rows = {name: m[f"milestone_{name}"] for name in MILESTONES}
        clean = {name: value & ~self.wrong for name, value in rows.items()}
        return {
            "cases": len(self.wrong), "seconds": round(self.steps * 0.08, 2),
            **{name: int(value.sum()) for name, value in rows.items()},
            "side_faces_2": int((faces[:, 1:].sum(-1) >= 2).sum()), "side_faces_4": int((faces[:, 1:].sum(-1) == 4).sum()),
            "wrong_grips": int(self.wrong.sum()), "drops": int((self.drops > 0).sum()),
            "clean_handoff": int(clean["handoff"].sum()),
            "by_case": {**{name: value.tolist() for name, value in rows.items()},
                        "side_faces": faces[:, 1:].sum(-1).tolist(), "wrong_grip": self.wrong.tolist(),
                        "stage": m["milestone_stage"].tolist()},
        }


def step_targets(env, board: Scoreboard, targets: torch.Tensor, limits: JointLimits | None = None):
    """One 80 ms decision toward absolute joint targets (the deployed command path).

    With ``limits`` the command first passes the follower's range clip and speed
    bound, as it does on the arm.
    """
    if limits is not None:
        targets = limits.servo(targets, env.last_target)
    q = env.physics.qpos[:, :6]
    obs, _, _, extras = env._step((targets - q) / env.scale, None)
    board.update(extras["task_metrics"])
    return obs


def padded_targets(plans: list[dict], hold: np.ndarray, start: list[int] | None = None) -> np.ndarray:
    """Per-world decision targets [N,D,6]; unplanned or finished worlds hold still."""
    rows = []
    for i, plan in enumerate(plans):
        row = decision_targets(plan["controls"]) if plan.get("usable") else hold[i][None]
        rows.append(row[start[i]:] if start is not None and len(row) > start[i] else row[-1:] if start is not None else row)
    horizon = max(len(row) for row in rows)
    return np.stack([np.concatenate((row, np.repeat(row[-1:], horizon - len(row), 0))) for row in rows])


# --------------------------------------------------------------------------------------------- plan
@torch.inference_mode()
def stage_plan(args) -> None:
    env = make_env(args, heightmap_source="rgb", with_plan=False)
    cases = case_ids(env, args)
    env.reset_cases(cases, args.seed, camera_seed=args.seed)
    obs = env.get_observations()
    estimator = SceneEstimator(env.physics.sim.mj_model, device=args.device)
    joints = obs["proprio"][:, :6].cpu().numpy().astype(float)
    xy, yaw = estimator.estimate(obs["heightmap"], joints)
    true_xy, true_yaw = true_target(env)
    if args.oracle:
        xy, yaw = true_xy.astype(float), true_yaw.astype(float)
    limits = rig_limits(args)
    limits = None if limits is None else limits.to_payload()
    started = time.time()
    plans = plan_many([("clip", {"measured_q": joints[i], "xy": xy[i], "yaw": float(yaw[i]), "seed": int(cases[i]),
                                 "setdown": args.setdown, "limits": limits}) for i in range(args.cases)], args.workers)
    error = np.linalg.norm(xy - true_xy, axis=1) * 1000
    yaw_error = yaw_error_deg(yaw, true_yaw)
    print(f"estimate: xy error median {np.median(error):.1f} mm, p90 {np.percentile(error, 90):.1f} mm; "
          f"yaw median {np.median(yaw_error):.1f} deg, p90 {np.percentile(yaw_error, 90):.1f} deg", flush=True)
    print(f"planned {sum(p['ok'] for p in plans)}/{args.cases} imagined successes, "
          f"{sum(usable(p) for p in plans)} usable, {time.time() - started:.0f} s wall, "
          f"median {np.median([p['wall_s'] for p in plans]):.1f} s per plan", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cases": cases.cpu().numpy(), "seed": args.seed, "joints": joints, "xy": xy, "yaw": yaw,
               "true_xy": true_xy, "true_yaw": true_yaw, "ok": np.array([p["ok"] for p in plans]),
               "usable": np.array([usable(p) for p in plans]), "wall_s": np.array([p["wall_s"] for p in plans]),
               "oracle": args.oracle, "profile": args.profile, "split": args.split,
               "bank_sha256": sha256(args.references),
               "setdown_decisions": np.array([(p.get("setdown") or {}).get("decisions", -1) for p in plans]),
               "first_axis_world": np.array([(p.get("setdown") or {}).get("first_axis_world", [0, 0, 0]) for p in plans])}
    for i, plan in enumerate(plans):
        if usable(plan):
            for key in CLIP_KEYS:
                payload[f"{key}_{i}"] = plan[key]
    np.savez_compressed(args.output, **payload)
    print(f"wrote {args.output}", flush=True)


class WorldEstimator:
    """One world's view of the shared estimator, with diagnostic-only error logging."""

    def __init__(self, estimator, env, world: int, oracle: bool):
        self.estimator, self.env, self.world, self.oracle = estimator, env, world, oracle
        self.errors: list[dict] = []

    def from_rgb(self, top_rgb, side_rgb, joints):
        xy, yaw = self.estimator.from_rgb(top_rgb, side_rgb, joints)
        pose = self.env.physics.object_poses[self.world, 0].cpu().numpy()
        w, x, y, z = pose[3:]
        true_yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        self.errors.append({"xy_mm": float(np.linalg.norm(xy - pose[:2]) * 1000),
                            "yaw_deg": float(yaw_error_deg(yaw, true_yaw)), "upright": float(1 - 2 * (x * x + y * y))})
        return (pose[:2].astype(float), true_yaw) if self.oracle else (xy, yaw)


@torch.inference_mode()
def stage_controller(args) -> None:
    env = make_env(args, heightmap_source="rgb", with_plan=False)
    cases = case_ids(env, args)
    env.reset_cases(cases, args.seed, camera_seed=args.seed)
    shared = SceneEstimator(env.physics.sim.mj_model, device=args.device)
    estimators = [WorldEstimator(shared, env, i, args.oracle) for i in range(args.cases)]
    board = Scoreboard(args.cases, env.device)
    limits = rig_limits(args)
    started = time.time()
    with make_pool(args.workers) as pool:
        controllers = [IkPlanController(estimators[i], pool, relook=not args.no_relook, look_dwell=args.look_dwell,
                                        look_frames=1, seed=int(cases[i]), setdown=args.setdown, limits=limits,
                                        plan_timeout_s=3600.0, retries=args.retries,
                                        squeeze=args.squeeze) for i in range(args.cases)]
        start = env.physics.qpos[:, :6].cpu().numpy().astype(float)
        for controller, q in zip(controllers, start, strict=True):
            controller.reset(q)
        settle = 0
        for _ in range(args.max_decisions):
            top, side = env.vision.fixed_rgb()
            joints = env.physics.qpos[:, :6].cpu().numpy().astype(float)
            targets = np.stack([c.step(top[i], side[i], None, joints[i], None) for i, c in enumerate(controllers)])
            for controller in controllers:  # a planning pause costs no simulated time
                controller.wait()
            step_targets(env, board, torch.as_tensor(targets, device=env.device, dtype=torch.float32), limits)
            applied = env.last_target.cpu().numpy().astype(float)
            for controller, row in zip(controllers, applied, strict=True):
                controller.set_applied(row)
            settle = settle + 1 if all(c.done for c in controllers) else 0
            if settle >= args.settle:
                break
    first = [e.errors[0] for e in estimators]
    second = [e.errors[i] for e, c in zip(estimators, controllers, strict=True)
              for i, look in enumerate(c.estimates) if look["regrasp"] and look["attempt"] == 0 and i < len(e.errors)]
    logs = [c.log for c in controllers]
    plans = [[entry for entry in log if "imagined_ok" in entry] for log in logs]
    checks = [entry for log in logs for entry in log if "grasp_check" in entry]
    walls = [entry["wall_s"] for log in plans for entry in log if entry.get("wall_s") is not None]

    def errors(rows):
        if not rows:
            return None
        xy, yaw = np.array([r["xy_mm"] for r in rows]), np.array([r["yaw_deg"] for r in rows])
        return {"count": len(rows), "xy_mm_median": float(np.median(xy)), "xy_mm_p90": float(np.percentile(xy, 90)),
                "yaw_deg_median": float(np.median(yaw)), "yaw_deg_p90": float(np.percentile(yaw, 90)),
                "upright": int(sum(r["upright"] > 0.94 for r in rows))}

    failures = [c.failure for c in controllers]
    report = {"tracker": "controller", "relook": not args.no_relook, "setdown": args.setdown, "oracle_estimate": args.oracle,
              "rig_limits": None if limits is None else limits.describe(),
              "controller_failed": sum(f is not None for f in failures), "controller_failures": failures,
              "seed": args.seed, "split": args.split, "profile": args.profile, "case_ids": cases.tolist(),
              "bank_sha256": sha256(args.references), "first_estimate": errors(first), "second_estimate": errors(second),
              "first_plan_imagined_ok": sum(log[0]["imagined_ok"] for log in plans if log),
              "first_plan_usable": sum(log[0]["usable"] for log in plans if log),
              "regrasp_plans": sum(entry["stage"] == "regrasp" for log in plans for entry in log),
              "regrasp_plan_fallback": sum("fallback" in entry for log in plans for entry in log),
              "grasp_checks_held": sum(c["grasp_check"] == "held" for c in checks),
              "grasp_checks_empty": sum(c["grasp_check"] == "empty" for c in checks),
              "retried_worlds": sum(any(a > 0 for a in c.attempts) for c in controllers),
              "alternate_yaw_used": sum(any(look.get("alternate_yaw") for look in c.estimates) for c in controllers),
              "plan_wall_s_median": float(np.median(walls)) if walls else None,
              "wall_s": round(time.time() - started, 1), **board.report(),
              "controller_logs": logs, "controller_estimates": [c.estimates for c in controllers],
              "estimate_errors": [e.errors for e in estimators]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print("controller", {k: v for k, v in report.items() if k in (
        *MILESTONES, "cases", "side_faces_2", "side_faces_4", "wrong_grips", "drops", "clean_handoff", "seconds",
        "first_estimate", "second_estimate", "first_plan_imagined_ok", "grasp_checks_held", "grasp_checks_empty",
        "retried_worlds", "alternate_yaw_used", "plan_wall_s_median", "controller_failed")}, flush=True)


def load_plans(path: Path) -> tuple[dict, list[dict]]:
    with np.load(path, allow_pickle=False) as data:
        meta = {key: data[key] for key in data.files if not any(key.startswith(k + "_") for k in CLIP_KEYS)}
        plans = []
        for i in range(len(meta["cases"])):
            plan = {"usable": bool(meta["usable"][i]), "ok": bool(meta["ok"][i])}
            if plan["usable"]:
                plan.update({key: data[f"{key}_{i}"] for key in CLIP_KEYS})
            plans.append(plan)
    return meta, plans


def check_same_starts(env, meta: dict) -> None:
    """The tracking process must face the physical starts the plans were made for."""
    xy, _ = true_target(env)
    joints = env.physics.qpos[:, :6].cpu().numpy()
    if np.abs(xy - meta["true_xy"]).max() > 1e-4 or np.abs(joints - meta["joints"]).max() > 1e-4:
        raise RuntimeError("Physical starts differ from the planned batch (bank, seed, cases or start profile)")


# -------------------------------------------------------------------------------------------- track
def track_open_loop(env, board, plans, meta, args) -> dict:
    targets = torch.as_tensor(padded_targets(plans, meta["joints"]), device=env.device, dtype=torch.float32)
    for step in range(targets.shape[1] + args.settle):
        step_targets(env, board, targets[:, min(step, targets.shape[1] - 1)], rig_limits(args))
    return {}


def install_plans(env, plans: list[dict]) -> None:
    """Replace the privileged bank references of this batch's clips with the camera plans.

    The plan-conditioned student then receives exactly the plan features and cue it
    was distilled with, computed from the estimated scene. Scoring stays physical.
    """
    refs, clips = env.inner.refs, env.inner.clip
    if len(set(clips.tolist())) != len(clips):
        raise ValueError("Each evaluated world needs its own clip to carry its own plan")
    longest = max([refs.state_count] + [len(p["qpos"]) for p in plans if p["usable"]])
    if longest > refs.state_count:
        grow = longest - refs.state_count
        for name in ("qpos", "qvel", "tip_midpoint", "contacts", "phase"):
            value = getattr(refs, name)
            setattr(refs, name, torch.cat((value, value[:, -1:].expand(-1, grow, *value.shape[2:])), 1))
        refs.controls = torch.cat((refs.controls, refs.controls[:, -1:].expand(-1, grow, -1, -1)), 1)
        refs.state_count = longest
    names = list(refs.phase_names)
    features = refs.phase_features.tolist()

    def phase_id(name: str) -> int:
        if name in names:
            return names.index(name)
        wanted = [name.startswith(prefix) for prefix in ("view_", "release_", "handoff")]
        return features.index(wanted)

    for world, plan in enumerate(plans):
        clip = int(clips[world])
        if not plan["usable"]:
            # No plan: the student is told to stay at its measured start.
            hold = env.physics.qpos[world, :6]
            refs.qpos[clip, :, :6] = hold
            refs.controls[clip] = hold
            continue
        n = len(plan["qpos"])
        for name in ("qpos", "qvel", "tip_midpoint", "contacts"):
            value = torch.as_tensor(plan[name], device=env.device, dtype=getattr(refs, name).dtype)
            getattr(refs, name)[clip, :n] = value
            getattr(refs, name)[clip, n:] = value[-1]
        controls = torch.as_tensor(plan["controls"], device=env.device, dtype=torch.float32)
        refs.controls[clip, : n - 1] = controls[: n - 1]
        refs.controls[clip, n - 1:] = controls[n - 2]
        ids = torch.as_tensor([phase_id(str(name)) for name in plan["phase"]], device=env.device)
        refs.phase[clip, :n] = ids
        refs.phase[clip, n:] = ids[-1]
        refs.lengths[clip] = n
        refs.terminal[clip] = n - 1
    env._cameras()  # the plan cue in the height map now shows the estimated brick


def track_student(env, board, plans, meta, args) -> dict:
    from twocam_distill import VisionStudent

    if not args.bank_plan:
        install_plans(env, plans)
    obs = env.get_observations()
    saved = torch.load(args.student_checkpoint, map_location=args.device, weights_only=True)
    student = VisionStudent(obs, no_reference=False, heightmap_source=env.heightmap_source).to(args.device)
    student.load_weights(saved["student_state_dict"])
    student.eval().reset()
    horizon = int(env.inner.refs.terminal[env.inner.clip].max()) // 4 + 1
    limits = rig_limits(args)
    clipped = torch.zeros(args.cases, 6, device=env.device)
    for _ in range(horizon + args.settle):
        # The student's command, as the follower receives it: measured joints plus its bounded step.
        wanted = env.physics.qpos[:, :6] + student(obs).clamp(-ACTION_CLIP, ACTION_CLIP) * env.scale
        if limits is not None:
            sent = limits.servo(wanted, env.last_target)
            clipped += ((sent - wanted).abs() > 1e-3).float()
            wanted = sent
        obs = step_targets(env, board, wanted)
    return {"student_sha256": sha256(args.student_checkpoint), "plan_source": "bank" if args.bank_plan else "camera",
            "rig_limits": None if limits is None else limits.describe(),
            "decisions": horizon + args.settle,
            "decisions_changed_by_rig_limits_mean": dict(zip(JOINT_NAMES, clipped.mean(0).round().tolist(), strict=True))}


def track_teacher(env, board, plans, meta, args) -> dict:
    from twocam_distill import VisionDistillEnv

    for _ in range(int(env.inner.refs.terminal.max()) // 4 + args.settle):
        VisionDistillEnv._label(env)  # privileged label for the current state
        _, _, _, extras = env._step(env._label_delta, torch.ones(env.num_envs, dtype=torch.bool, device=env.device))
        board.update(extras["task_metrics"])
    return {}


@torch.inference_mode()
def stage_track(args) -> None:
    meta, plans = load_plans(args.plans)
    args.cases, args.seed = len(meta["cases"]), int(meta["seed"])
    args.profile, args.split = str(meta["profile"]), str(meta["split"])
    if sha256(args.references) != str(meta["bank_sha256"]):
        raise ValueError("--references is not the bank these plans were made on")
    student = args.tracker == "student"
    env = make_env(args, heightmap_source=args.heightmap_source if student else "rgb",
                   with_plan=student or args.tracker == "teacher")
    env.reset_cases(torch.as_tensor(meta["cases"], device=env.device), args.seed, camera_seed=args.seed)
    check_same_starts(env, meta)
    board = Scoreboard(args.cases, env.device)
    tracker = {"open_loop": track_open_loop, "student": track_student, "teacher": track_teacher}[args.tracker]
    extra = tracker(env, board, plans, meta, args)
    report = {"tracker": args.tracker, "plans": str(args.plans), "oracle_estimate": bool(meta["oracle"]),
              "seed": args.seed, "split": args.split, "profile": args.profile, "case_ids": meta["cases"].tolist(),
              "imagined_plan_ok": int(meta["ok"].sum()), "usable_plans": int(meta["usable"].sum()),
              "estimate_xy_error_mm": (np.linalg.norm(meta["xy"] - meta["true_xy"], axis=1) * 1000).round(2).tolist(),
              "estimate_yaw_error_deg": yaw_error_deg(meta["yaw"], meta["true_yaw"]).round(2).tolist(),
              **extra, **board.report()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(args.tracker, {k: v for k, v in report.items() if k in (*MILESTONES, "cases", "side_faces_2", "side_faces_4",
                                                                 "wrong_grips", "drops", "clean_handoff")}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("controller", "plan", "track"):
        p = stages.add_parser(name)
        p.add_argument("--references", type=Path, default=WIDE["references"])
        p.add_argument("--teacher-checkpoint", type=Path, default=WIDE["teacher_checkpoint"],
                       help="Configures the evaluation simulator (start ranges, clutter); drives only --tracker teacher")
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--rig", type=Path, help="Hardware config: plan inside, and simulate the follower's, joint "
                                               "ranges and speed limits")
        p.add_argument("--limit-override", nargs="+", metavar="JOINT=LOW:HIGH",
                       help="With --rig: replace a joint's range in degrees, e.g. shoulder_lift=-100:90")
        p.add_argument("--max-speed-deg-s", type=float, help="With --rig: replace every joint's speed limit")
    for name in ("controller", "plan"):
        p = stages.choices[name]
        p.add_argument("--cases", type=int, default=48)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--split", choices=("train", "eval"), default="eval")
        p.add_argument("--profile", choices=("nominal", "offset"), default="offset")
        p.add_argument("--oracle", action="store_true", help="Diagnostic: plan from the simulator's target pose")
        p.add_argument("--setdown", choices=("flat", "tip"), default="flat",
                       help="flat: put the brick back studs-up at its pick spot; tip: the bank's quarter-turn edge place")
    live = stages.choices["controller"]
    live.add_argument("--no-relook", action="store_true", help="Play one plan open loop; no second estimate")
    live.add_argument("--look-dwell", type=int, default=6, help="Still decisions before the second camera estimate")
    live.add_argument("--settle", type=int, default=12, help="Decisions held at the final pose before scoring ends")
    live.add_argument("--max-decisions", type=int, default=1400)
    live.add_argument("--retries", type=int, default=2, help="Re-look and re-plan this often after an empty lift")
    live.add_argument("--squeeze", type=float, default=0.0,
                      help="Encoder grasp check: closed-jaw command this much tighter than the brick (rad). "
                           "0 disables it; the simulated contact is too soft for it to work here")
    track = stages.choices["track"]
    track.add_argument("--plans", type=Path, required=True)
    track.add_argument("--tracker", choices=("open_loop", "student", "teacher"), required=True)
    track.add_argument("--student-checkpoint", type=Path)
    track.add_argument("--heightmap-source", choices=("depth", "rgb"), default="rgb",
                       help="The plan-conditioned student's fixed-camera input")
    track.add_argument("--bank-plan", action="store_true",
                       help="Student reference point: track the bank's privileged plan instead of the camera plan")
    track.add_argument("--settle", type=int, default=12, help="Decisions held at the last target before scoring ends")
    args = parser.parse_args()
    if args.stage == "controller":
        stage_controller(args)
    elif args.stage == "plan":
        stage_plan(args)
    else:
        if args.tracker == "student" and args.student_checkpoint is None:
            parser.error("--tracker student needs --student-checkpoint")
        stage_track(args)


if __name__ == "__main__":
    main()
