# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Distill actual privileged-teacher rollouts into a deployable sensor actor.

Run with ``PYTHONPATH=../mjlab/src:examples/duplo_inspection MUJOCO_GL=egl``.
``collect`` records deterministic teacher labels on physical teacher or DAgger
student trajectories; ``fit`` saves clean and reflection-augmented actors using
the same original-trial validation split; ``eval`` exports paired physical
rollouts in the multiview_run schema. Camera rendering alone receives full qpos.
The actor receives image-derived features and the explicit allowlisted robot
measurements/commands in :func:`robot_observation`.
"""

from __future__ import annotations

# The standalone CLI uses lazy simulation imports and mirrors a duck-typed
# physics environment; experiment constants and CLI output stay local here.
# ruff: file-ignore[implicit-namespace-package, any-type, import-outside-top-level, magic-value-comparison, too-many-locals, too-many-statements, undocumented-public-init, undocumented-public-method, undocumented-public-function, docstring-missing-returns, docstring-missing-exception, raise-vanilla-args, raw-string-in-exception, f-string-in-exception, print, suspicious-subprocess-import, subprocess-without-shell-equals-true, unnecessary-collection-call, complex-structure, too-many-branches]
import argparse
import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BANK = ROOT / "artifacts/duplo_inspection/multiview"
PROPRIO_DIM = 30


def write_json(path: Path, value: Any) -> None:
    """Write reproducible, finite metadata alongside every generated artifact."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    """Return the content identity of an input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CpuGraspPhysics:
    """Actual CPU MuJoCo counterpart of GraspPhysics for small smoke runs.

    All comparison controllers use this same backend when selected. Production
    collection/evaluation defaults to the teacher's MJWarp GraspPhysics backend.
    Models are separate because each physical trial randomizes brick inertia.
    """

    def __init__(self, scene: Path, num_envs: int) -> None:
        import mujoco

        self.mj = mujoco
        model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
        self.model = model
        if (model.nq, model.nv, model.nu) != (13, 12, 6):
            raise ValueError("Expected six measured robot joints and a free brick")
        if not np.isclose(model.opt.timestep, 0.005):
            raise ValueError("The teacher scene requires a 0.005 second physics timestep")
        self.models = [copy.copy(model) for _ in range(num_envs)]
        self.data = [mujoco.MjData(m) for m in self.models]
        self.num_envs, self.device = num_envs, "cpu"
        self.brick_body_id = model.body("duplo_brick").id
        self.fixed_tip_geom_id = model.geom("fixed_jaw_sph_tip1").id
        self.moving_tip_geom_id = model.geom("moving_jaw_sph_tip1").id
        self.table_geom_id = model.geom("table").id
        self.mass = float(model.body_mass[self.brick_body_id])
        self.inertia = model.body_inertia[self.brick_body_id].copy()
        moving = model.geom_bodyid[self.moving_tip_geom_id]
        self.fixed = {
            i for i in range(model.ngeom) if model.geom(i).name.startswith("fixed_jaw_") and model.geom_contype[i]
        }
        self.moving = {i for i in range(model.ngeom) if model.geom_bodyid[i] == moving and model.geom_contype[i]}
        self.brick = {
            i
            for i in range(model.ngeom)
            if model.geom_bodyid[i] == self.brick_body_id and (model.geom_contype[i] or model.geom_conaffinity[i])
        }

    @property
    def qpos(self) -> torch.Tensor:
        return torch.from_numpy(np.stack([d.qpos for d in self.data])).float()

    @property
    def qvel(self) -> torch.Tensor:
        return torch.from_numpy(np.stack([d.qvel for d in self.data])).float()

    @property
    def brick_xyz(self) -> torch.Tensor:
        return self.qpos[:, 6:9]

    @property
    def tip_midpoint(self) -> torch.Tensor:
        return torch.from_numpy(
            np.stack([
                (d.geom_xpos[self.fixed_tip_geom_id] + d.geom_xpos[self.moving_tip_geom_id]) / 2 for d in self.data
            ]),
        ).float()

    def reset(self, ids: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor, mass_scale: torch.Tensor) -> None:
        for j, i in enumerate(ids.cpu().tolist()):
            m, d = self.models[i], self.data[i]
            self.mj.mj_resetData(m, d)
            m.body_mass[self.brick_body_id] = self.mass * float(mass_scale[j])
            m.body_inertia[self.brick_body_id] = self.inertia * float(mass_scale[j])
            self.mj.mj_setConst(m, d)
            d.qpos[:] = qpos[j].cpu().numpy()
            d.qvel[:] = qvel[j].cpu().numpy()
            self.mj.mj_forward(m, d)

    def forward(self) -> None:
        for m, d in zip(self.models, self.data, strict=True):
            self.mj.mj_forward(m, d)

    def step(self, ctrl: torch.Tensor, force: torch.Tensor | None = None) -> None:
        for i, (m, d) in enumerate(zip(self.models, self.data, strict=True)):
            d.ctrl[:] = ctrl[i].cpu().numpy()
            d.xfrc_applied[self.brick_body_id] = 0
            if force is not None:
                d.xfrc_applied[self.brick_body_id, :3] = force[i].cpu().numpy()
            self.mj.mj_step(m, d)

    def brick_contacts(self) -> torch.Tensor:
        result = np.zeros((self.num_envs, 3), dtype=bool)
        for i, (m, d) in enumerate(zip(self.models, self.data, strict=True)):
            for contact_id, c in enumerate(d.contact):
                a, b = c.geom
                if c.dist > 0 or not (a in self.brick or b in self.brick):
                    continue
                other = b if a in self.brick else a
                wrench = np.zeros(6)
                self.mj.mj_contactForce(m, d, contact_id, wrench)
                result[i, 0] |= other in self.fixed and wrench[0] > 1e-5
                result[i, 1] |= other in self.moving and wrench[0] > 1e-5
                result[i, 2] |= other == self.table_geom_id
        return torch.from_numpy(result)


class SensorActor(nn.Module):
    """An MLP with no simulator, reference-bank, or object-state dependency."""

    def __init__(self, sensor_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.sensor_dim, self.hidden = sensor_dim, hidden
        self.register_buffer("mean", torch.zeros(sensor_dim + PROPRIO_DIM))
        self.register_buffer("scale", torch.ones(sensor_dim + PROPRIO_DIM))
        self.mlp = nn.Sequential(
            nn.Linear(sensor_dim + PROPRIO_DIM, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, 6),
            nn.Tanh(),
        )

    def forward(self, sensors: torch.Tensor, robot: torch.Tensor) -> torch.Tensor:
        """Predict normalized residuals from images and robot measurements only."""
        x = torch.cat((sensors, robot), -1)
        return self.mlp(((x - self.mean) / self.scale).clamp(-10, 10))


def build_robot_observation(
    measured_joints_rad: np.ndarray,
    measured_joint_velocities_rad_s: np.ndarray,
    previous_applied_residual: np.ndarray,
    current_nominal_target_rad: np.ndarray,
    commanded_phase: np.ndarray,
    commanded_fraction: np.ndarray,
    elapsed_s: np.ndarray,
    sensor_age_s: np.ndarray,
) -> np.ndarray:
    """Build the deployment input using only explicit measured/commanded values.

    Last dimensions are 6, 6, 6, 6, 3, 1, 1, 1 respectively. Phase bits mean
    commanded view, supported-release, and handoff. Previous residual is the
    normalized residual actually applied after slew limiting. All inputs have
    matching leading batch dimensions; elapsed time is measured in seconds.

    Returns:
        Finite float32 [...,30] robot input for SensorActor.
    """
    values = [
        np.asarray(v, dtype=np.float32)
        for v in (
            measured_joints_rad,
            measured_joint_velocities_rad_s,
            previous_applied_residual,
            current_nominal_target_rad,
            commanded_phase,
            commanded_fraction,
            np.asarray(elapsed_s) / 45,
            sensor_age_s,
        )
    ]
    if any(v.shape[-1] != width for v, width in zip(values, (6, 6, 6, 6, 3, 1, 1, 1), strict=True)):
        raise ValueError("Robot inputs must end in dimensions 6,6,6,6,3,1,1,1")
    result = np.concatenate(values, axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("Measured/commanded robot inputs must be finite")
    return result


@torch.inference_mode()
def infer_action(
    actor: SensorActor,
    sensor_encoding: np.ndarray,
    robot_measurements_and_commands: np.ndarray,
) -> np.ndarray:
    """Run deployment inference with image-only features and allowlisted robot input.

    Returns:
        Finite normalized [...,6] residual commands in [-1,1].
    """
    device = actor.mean.device
    pixels = torch.as_tensor(sensor_encoding, device=device, dtype=torch.float32)
    robot = torch.as_tensor(robot_measurements_and_commands, device=device, dtype=torch.float32)
    if pixels.shape[-1] != actor.sensor_dim or robot.shape[-1] != PROPRIO_DIM:
        raise ValueError("Expected camera encoding [...,272] and robot input [...,30]")
    if not torch.isfinite(pixels).all() or not torch.isfinite(robot).all():
        raise ValueError("Sensor encoding and measured/commanded robot inputs must be finite")
    return actor(pixels, robot).cpu().numpy()


def robot_observation(env: Any, sensor_age_s: float) -> np.ndarray:
    """Allowlist joints, velocities, prior residual, and current robot commands.

    Commanded phase/time is available to the controller. No actual brick pose,
    object velocity, contact flag, reference brick pose or future command enters
    this array. Slicing the measured robot joints happens before CPU transfer.
    """
    current = env.frame.clamp_max(env.refs.controls.shape[1] - 1)
    command = env.refs.controls[env.clip, current, 0]
    phase = env.refs.phase_features[env.refs.phase[env.clip, env.frame]].float()
    values = (
        env.physics.qpos[:, :6],
        env.physics.qvel[:, :6],
        env.applied,
        command,
        phase,
        (env.frame / env.refs.terminal[env.clip])[:, None],
        env.elapsed_s[:, None],
        torch.full((env.num_envs, 1), sensor_age_s, device=env.device),
    )
    return build_robot_observation(*(v.cpu().numpy() for v in values))


def reset_cases(env: Any, trial_ids: np.ndarray, seed: int) -> None:
    """Set full-start cases reproducibly, independently of batching/controllers."""
    env.reset_all(seed)
    device = env.device
    cfg = env.settings
    ids = env.ids
    clips = torch.as_tensor(trial_ids % env.refs.clip_count, device=device)
    nominal = torch.as_tensor(trial_ids < env.refs.clip_count, device=device)
    # A case's six physical random draws do not depend on batch size or order.
    draws = np.stack([np.random.default_rng(np.random.SeedSequence([seed, int(i)])).random(6) for i in trial_ids])
    rand = torch.as_tensor(draws, device=device, dtype=torch.float32)
    varied = (~nominal).float()
    env.clip[:] = clips
    env.nominal[:] = nominal
    expected = env.refs.contacts[clips, 0]
    loose = expected[:, 2] & ~expected[:, :2].any(-1)
    env.shift[:] = (2 * rand[:, :2] - 1) * rand.new_tensor([cfg.spawn_x_m, cfg.spawn_y_m]) * (varied * loose)[:, None]
    env.mass[:] = 1 + (2 * rand[:, 2] - 1) * cfg.mass_variation * varied
    angle = rand[:, 3] * (2 * torch.pi)
    force = varied * (cfg.push_min_n + rand[:, 4] * (cfg.push_max_n - cfg.push_min_n))
    env.impulse_force[:] = torch.stack((force * angle.cos(), force * angle.sin(), torch.zeros_like(force)), -1)
    remaining = (env.refs.terminal[clips] - cfg.push_frames).clamp_min(1)
    env.push_start[:] = (rand[:, 5] * remaining).long()
    qpos = env.refs.qpos[clips, 0].clone()
    qpos[:, 6:8] += env.shift
    env.physics.reset(ids, qpos, env.refs.qvel[clips, 0], env.mass)
    env.last_target[:] = env.refs.controls[clips, 0, 0]
    env.contacts = env.physics.brick_contacts()
    env.sampler.assign_worlds(ids, clips)


def load_actor(path: Path, device: str) -> tuple[SensorActor, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("task") != "duplo_sensor_distillation_v1":
        raise ValueError(f"Not a sensor student checkpoint: {path}")
    actor = SensorActor(saved["sensor_dim"], saved["hidden"])
    actor.load_state_dict(saved["state_dict"])
    return actor.to(device).eval(), saved


def make_env(args: argparse.Namespace, count: int, split: str) -> tuple[Any, Any, dict]:
    from mjlab.tasks.duplo_grasp.multiview import MultiViewCfg, MultiViewEnv, MultiViewReferences
    from mjlab.tasks.duplo_grasp.multiview_run import load_checkpoint, make_ppo

    saved = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True)
    cfg = MultiViewCfg(**saved["env_cfg"])
    saved = load_checkpoint(args.teacher_checkpoint, cfg, digest(args.references))
    device = "cpu" if args.physics == "cpu" else args.device
    refs = MultiViewReferences(args.references, split, device)
    if args.physics == "cpu":
        physics = CpuGraspPhysics(args.scene, count)
    else:
        from mjlab.tasks.duplo_grasp.physics import GraspPhysics

        physics = GraspPhysics(args.scene, count, device)
    env = MultiViewEnv(physics, refs, args.seed, evaluation=True, cfg=cfg)
    ppo = make_ppo(env, 1)
    ppo.actor.load_state_dict(saved["actor_state_dict"])
    ppo.eval_mode()
    return env, ppo, saved


def teacher_labels(ppo: Any, env: Any, obs: Any) -> torch.Tensor:
    """Use the teacher's public deterministic controller, including saved anchors."""
    from mjlab.tasks.duplo_grasp import multiview_run

    controller = getattr(multiview_run, "teacher_action", None)
    return (controller(ppo, env, obs) if controller else ppo.actor(obs)).clamp(-1, 1)


def prepare_sensors(args: argparse.Namespace) -> Any:
    from inspection_sensors import InspectionSensors, write_sensor_scene

    scene = write_sensor_scene(args.scene, args.output / "sensor_scene.xml", glossy=args.glossy_render)
    return InspectionSensors(scene)


def sensor_features(raw: dict, profile: str, seed: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    from inspection_sensors import augment, encode, quality

    if profile == "depth_only":
        raw = {"depth": raw["depth"], "wrist_rgb": np.zeros_like(raw["wrist_rgb"])}
    elif profile == "wrist_only":
        raw = {"depth": np.full_like(raw["depth"], np.nan), "wrist_rgb": raw["wrist_rgb"]}
    elif profile != "clean":
        raw = augment(raw, profile=profile, seed=seed, step=step)
    q = quality(raw)
    measurements = np.concatenate(
        (
            q["depth_valid_fraction"],
            q["wrist_confidence"][..., None],
            q["wrist_signal"][..., None],
            q["usable"][..., None],
        ),
        -1,
    ).astype(np.float32)
    return encode(raw).astype(np.float32), measurements


@torch.inference_mode()
def collect(args: argparse.Namespace) -> None:
    """Collect real full-start teacher/DAgger states, never reference-state labels."""
    sensors = prepare_sensors(args)
    rows: dict[str, list] = {
        k: []
        for k in (
            "sensor_clean",
            "sensor_reflection",
            "robot",
            "teacher_action",
            "executed_action",
            "quality_clean",
            "quality_reflection",
            "trial_id",
            "clip_id",
            "time_s",
            "reference_frame",
        )
    }
    started = time.monotonic()
    actor, student_saved = (
        (None, None) if args.student_checkpoint is None else load_actor(args.student_checkpoint, "cpu")
    )
    teacher_iteration = None
    if args.record_severe:
        rows["sensor_severe"] = []
    reference_count = None
    action_dt = None
    if args.case_offset < 0:
        raise ValueError("First case ID must be nonnegative")
    limit = args.case_offset + args.trials
    for start in range(args.case_offset, limit, args.batch_size):
        case_ids = np.arange(start, min(start + args.batch_size, limit))
        env, teacher, saved = make_env(args, len(case_ids), args.split)
        teacher_iteration = saved["iteration"]
        reference_count = env.refs.clip_count
        reset_cases(env, case_ids, args.seed)
        action_dt = env.settings.frames_per_action * 0.02
        if student_saved and student_saved["sensor_every"] != args.sensor_every:
            raise ValueError("DAgger sensor cadence must match the deployed student")
        count = (
            env.max_episode_length if args.max_decisions is None else min(args.max_decisions, env.max_episode_length)
        )
        raw = None
        for step in range(count):
            if step % args.sensor_every == 0:
                # Privileged qpos is confined to the synthetic camera renderer.
                raw = sensors.capture(env.physics.qpos.cpu().numpy())
                clean, clean_quality = sensor_features(raw, "clean", args.seed + start, step)
                reflected, reflected_quality = sensor_features(raw, "reflection", args.seed + start, step)
                if args.record_severe:
                    severe, _ = sensor_features(raw, "severe", args.seed + start, step // args.sensor_every)
                if actor is not None:
                    selected = clean if args.profile == "clean" else reflected
                    if args.profile not in {"clean", "reflection"}:
                        if args.profile == "severe" and args.record_severe:
                            selected = severe
                        else:
                            selected, _ = sensor_features(
                                raw, args.profile, args.seed + start, step // args.sensor_every
                            )
            age = (step % args.sensor_every) * action_dt
            robot = robot_observation(env, age)
            target = teacher_labels(teacher, env, env.get_observations()).cpu().numpy()
            action = target.copy()
            if actor is not None:
                action = infer_action(actor, selected, robot)
                mix = np.random.default_rng(np.random.SeedSequence([args.seed, start, step])).random(len(case_ids))
                action[mix < args.teacher_mix] = target[mix < args.teacher_mix]
            active = ~env.finished.cpu().numpy()
            values = dict(
                sensor_clean=clean,
                sensor_reflection=reflected,
                robot=robot,
                teacher_action=target,
                executed_action=action,
                quality_clean=clean_quality,
                quality_reflection=reflected_quality,
                trial_id=case_ids,
                clip_id=np.asarray(env.refs.clip_ids)[env.clip.cpu().numpy()],
                time_s=env.elapsed_s.cpu().numpy(),
                reference_frame=env.frame.cpu().numpy(),
            )
            for name, value in values.items():
                rows[name].append(np.asarray(value)[active].copy())
            if args.record_severe:
                rows["sensor_severe"].append(severe[active].copy())
            env.step(torch.as_tensor(action, device=env.device))
        print(
            f"Collected {case_ids[-1] + 1 - args.case_offset}/{args.trials} physical trials; {time.monotonic() - started:.1f}s",
            flush=True,
        )
        del env, teacher
    arrays = {k: np.concatenate(v) for k, v in rows.items()}
    metadata = dict(
        task="duplo_sensor_dataset_v1",
        seed=args.seed,
        split=args.split,
        trials=args.trials,
        case_offset=args.case_offset,
        nominal_trials=max(0, min(limit, reference_count) - args.case_offset),
        perturbed_trials=args.trials - max(0, min(limit, reference_count) - args.case_offset),
        teacher_checkpoint=str(args.teacher_checkpoint.resolve()),
        teacher_sha256=digest(args.teacher_checkpoint),
        teacher_iteration=teacher_iteration,
        bank_sha256=digest(args.references),
        scene_sha256=digest(args.scene),
        physics=args.physics,
        glossy_render=args.glossy_render,
        recorded_severe=args.record_severe,
        sensor_every=args.sensor_every,
        action_dt_s=action_dt,
        sensor_period_s=args.sensor_every * action_dt,
        batch_size=args.batch_size,
        samples=len(arrays["robot"]),
        full_trials=args.max_decisions is None,
        elapsed_s=time.monotonic() - started,
        sensor_encoder_sha256=digest(Path(__file__).with_name("inspection_sensors.py")),
        student_checkpoint=None if args.student_checkpoint is None else str(args.student_checkpoint.resolve()),
        teacher_mix=args.teacher_mix,
        student_profile=args.profile,
        observation_allowlist=[
            "two right-side metric-depth images",
            "wrist RGB contours",
            "robot joint position/velocity",
            "previous applied normalized residual",
            "current nominal robot joint command",
            "command phase/time",
            "image age",
        ],
    )
    np.savez_compressed(args.output / "dataset.npz", **arrays, metadata=np.asarray(json.dumps(metadata)))
    write_json(args.output / "collection.json", metadata)
    if hasattr(sensors, "close"):
        sensors.close()


def mixed_views(views: list[torch.Tensor], ids: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Mix recorded optical profiles and single-sensor failures with fresh draws per training epoch."""
    clean, reflected, severe = views
    u = torch.rand(len(ids), generator=generator, device=ids.device)
    features = reflected[ids].clone()
    features[u < 0.20] = clean[ids[u < 0.20]]
    heavy = (u >= 0.55) & (u < 0.85)
    # Both missing sensors trigger a hold in the live system. No corrective
    # action label is identifiable from that frame alone.
    heavy &= severe[ids].abs().sum(dim=1) > 0
    features[heavy] = severe[ids[heavy]]
    features[(u >= 0.85) & (u < 0.95), 256:] = 0
    features[u >= 0.95, :256] = 0
    return features


def fit(args: argparse.Namespace) -> None:
    """Fit paired actors with one saved split of complete original reference trials."""
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    banks = []
    metadata = []
    for path in args.datasets:
        with np.load(path, allow_pickle=False) as f:
            banks.append({
                k: f[k] for k in ("sensor_clean", "sensor_reflection", "robot", "teacher_action", "clip_id", "trial_id")
            })
            if "robust" in args.train_profiles:
                banks[-1]["sensor_severe"] = (
                    f["sensor_severe"] if "sensor_severe" in f else banks[-1]["sensor_reflection"]
                )
            metadata.append(json.loads(str(f["metadata"].item())))
    first = metadata[0]
    if "robust" in args.train_profiles and not any(m.get("recorded_severe") for m in metadata):
        raise ValueError("The robust student requires at least one dataset collected with --record-severe")
    teacher_path = args.teacher_checkpoint or Path(first["teacher_checkpoint"])
    if digest(teacher_path) != first["teacher_sha256"]:
        raise ValueError("Servo settings must come from the checkpoint used for labeling")
    teacher_cfg = torch.load(teacher_path, map_location="cpu", weights_only=True)["env_cfg"]
    for value in metadata:
        for name in ("teacher_sha256", "bank_sha256", "scene_sha256", "sensor_every", "action_dt_s"):
            if value[name] != first[name]:
                raise ValueError(f"Dataset identity/cadence differs: {name}")
        if value["split"] != "train":
            raise ValueError("Only original training trials may train a student")
    data = {k: np.concatenate([b[k] for b in banks]) for k in banks[0]}
    groups = np.unique(data["clip_id"])
    if len(groups) < 2:
        raise ValueError("Need at least two distinct original trials for a leak-free validation split")
    order = np.random.default_rng(args.seed).permutation(groups)
    nval = max(1, min(len(groups) - 1, round(len(groups) * args.validation_fraction)))
    validation_ids = order[:nval]
    validation = np.isin(data["clip_id"], validation_ids)
    training = ~validation
    split = dict(
        seed=args.seed,
        grouping="original reference clip_id; all perturbations/DAgger rounds stay together",
        training_clip_ids=sorted(groups[~np.isin(groups, validation_ids)].tolist()),
        validation_clip_ids=sorted(validation_ids.tolist()),
        training_samples=int(training.sum()),
        validation_samples=int(validation.sum()),
        dataset_sha256=[digest(p) for p in args.datasets],
    )
    write_json(args.output / "validation_split.json", split)
    device = args.device
    targets = torch.as_tensor(data["teacher_action"], device=device)
    robot = torch.as_tensor(data["robot"], device=device)
    ti = torch.as_tensor(np.flatnonzero(training), device=device)
    vi = torch.as_tensor(np.flatnonzero(validation), device=device)
    results = {}
    for profile in args.train_profiles:
        # Same initialization, permutation seed, targets and validation groups.
        torch.manual_seed(args.seed)
        generator = torch.Generator(device=device).manual_seed(args.seed)
        views = []
        if profile == "robust":
            views = [
                torch.as_tensor(data[f"sensor_{name}"], device=device) for name in ("clean", "reflection", "severe")
            ]
            features = mixed_views(views, torch.arange(len(targets), device=device), generator)
        else:
            features = torch.as_tensor(data[f"sensor_{profile}"], device=device)
        actor = SensorActor(features.shape[1], args.hidden).to(device)
        all_inputs = torch.cat((features[ti], robot[ti]), -1)
        actor.mean.copy_(all_inputs.mean(0))
        actor.scale.copy_(all_inputs.std(0).clamp_min(0.02))
        optimizer = torch.optim.Adam(actor.parameters(), lr=args.learning_rate)
        best, best_state = float("inf"), None
        log = []
        started = time.monotonic()
        for epoch in range(1, args.epochs + 1):
            actor.train()
            order = ti[torch.randperm(len(ti), generator=generator, device=device)]
            total = 0.0
            for ids in order.split(args.minibatch):
                inputs = mixed_views(views, ids, generator) if views else features[ids]
                prediction = actor(inputs, robot[ids])
                loss = nn.functional.mse_loss(prediction, targets[ids])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(ids)
            actor.eval()
            with torch.inference_mode():
                validation_mse = sum(
                    float(nn.functional.mse_loss(actor(features[ix], robot[ix]), targets[ix], reduction="sum"))
                    for ix in vi.split(args.minibatch)
                ) / (len(vi) * 6)
            row = dict(
                epoch=epoch,
                training_mse=total / len(ti),
                validation_mse=validation_mse,
                elapsed_s=time.monotonic() - started,
            )
            log.append(row)
            if validation_mse < best:
                best = validation_mse
                best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                print(json.dumps({"profile": profile, **row}), flush=True)
        checkpoint = dict(
            task="duplo_sensor_distillation_v1",
            profile=profile,
            state_dict=best_state,
            sensor_dim=features.shape[1],
            hidden=args.hidden,
            seed=args.seed,
            sensor_every=first["sensor_every"],
            action_dt_s=first["action_dt_s"],
            teacher_sha256=first["teacher_sha256"],
            teacher_iteration=first["teacher_iteration"],
            servo_config={k: teacher_cfg[k] for k in ("frames_per_action", "residual_limits_rad", "residual_slew")},
            bank_sha256=first["bank_sha256"],
            scene_sha256=first["scene_sha256"],
            sensor_encoder_sha256=first.get("sensor_encoder_sha256"),
            validation_split=split,
            best_validation_mse=best,
        )
        torch.save(checkpoint, args.output / f"student_{profile}.pt")
        write_json(args.output / f"training_{profile}.json", log)
        results[profile] = dict(
            best_validation_mse=best,
            elapsed_s=time.monotonic() - started,
            parameters=sum(p.numel() for p in actor.parameters()),
        )
    write_json(args.output / "training_summary.json", dict(controllers=results, split=split))


def save_trajectory(env: Any, history: dict, trial_ids: np.ndarray, args: argparse.Namespace, mode: str) -> dict:
    """Write the existing independent-scoring schema plus sensor diagnostics."""
    arrays = {k: np.stack(v, axis=1) for k, v in history.items()}
    f = arrays["reference_frame"]
    ci = env.clip.cpu().numpy()
    terminal = env.refs.terminal[env.clip].cpu().numpy()
    reached = f[:, -1] >= terminal
    terminal_index = np.where(reached, (f >= terminal[:, None]).argmax(1), -1)
    last_action = np.where(reached, terminal_index - 1, f.shape[1] - 2)
    arrays.update(
        schema_version=np.asarray(1, np.int32),
        mode=np.asarray(mode),
        seed=np.asarray(args.seed),
        bank_sha256=np.asarray(digest(args.references)),
        physics_timestep_s=np.asarray(0.005),
        reference_timestep_s=np.asarray(0.02),
        frames_per_action=np.asarray(env.settings.frames_per_action),
        trial_ids=trial_ids,
        clip_ids=np.asarray(env.refs.clip_ids)[ci],
        phase=env.refs.phase_text[ci[:, None], f],
        terminal_state_index=terminal_index,
        valid_state=np.concatenate((np.ones((len(ci), 1), bool), np.diff(f, axis=1) > 0), axis=1),
        mass_scale=env.mass.cpu().numpy(),
        shift_xy_m=env.shift.cpu().numpy(),
        push_force_n=env.impulse_force.cpu().numpy(),
        push_start_frame=env.push_start.cpu().numpy(),
        nominal=env.nominal.cpu().numpy(),
        sensor_handoff_ok=reached & arrays["sensor_quality"][np.arange(len(ci)), last_action, -1].astype(bool),
    )
    if not np.all(f[:, -1] == terminal) and args.max_decisions is None:
        raise RuntimeError("A physical evaluation failed to reach the complete timeline")
    return arrays


def record_evaluation_state(env: Any, history: dict) -> None:
    """Record simulator diagnostics separately from the student's input API."""
    for key, tensor in (
        ("qpos", env.physics.qpos),
        ("qvel", env.physics.qvel),
        ("contacts", env.contacts),
        ("reference_frame", env.frame),
        ("time_s", env.elapsed_s),
    ):
        history[key].append(tensor.cpu().numpy().copy())


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> None:
    """Compare deterministic teacher and students on exactly paired live worlds."""
    from mjlab.tasks.duplo_grasp.multiview_run import case_state

    actors = {}
    if args.student_names and len(args.student_names) != len(args.student_checkpoints):
        raise ValueError("Supply one controller name per student checkpoint")
    for i, path in enumerate(args.student_checkpoints):
        actor, saved = load_actor(path, "cpu")
        name = args.student_names[i] if args.student_names else f"student_{saved['profile']}"
        if name in actors or name == "teacher" or not name.replace("_", "").isalnum():
            raise ValueError("Each student needs a unique alphanumeric controller name")
        if saved["bank_sha256"] != digest(args.references):
            raise ValueError("Student and evaluation reference bank identities differ")
        actors[name] = actor, saved
    sensors = prepare_sensors(args)
    modes = ["teacher", *actors]
    outputs: dict[str, list] = {m: [] for m in modes}
    results: dict[str, list] = {m: [] for m in modes}
    timing = {m: dict(sensor_frontend_s=0.0, actor_inference_s=0.0, decision_samples=0, captures=0) for m in modes}
    started = time.monotonic()
    for start in range(0, args.trials, args.batch_size):
        case_ids = np.arange(start, min(start + args.batch_size, args.trials))
        env, teacher, teacher_saved = make_env(args, len(case_ids), "eval")
        expected_cases = None
        for mode in modes:
            reset_cases(env, case_ids, args.seed)
            cases = case_state(env)
            if expected_cases is None:
                expected_cases = cases
            elif not torch.equal(expected_cases, cases):
                raise RuntimeError("Paired controllers received different physical cases")
            actor, saved = (None, None) if mode == "teacher" else actors[mode]
            cadence = args.sensor_every if saved is None else saved["sensor_every"]
            dt = env.settings.frames_per_action * 0.02
            if saved and not np.isclose(saved["action_dt_s"], dt):
                raise ValueError("Student and teacher controller cadences differ")
            history = {
                k: []
                for k in (
                    "qpos",
                    "qvel",
                    "contacts",
                    "reference_frame",
                    "time_s",
                    "actuator_targets",
                    "joint_residual_rad",
                    "applied_force_n",
                    "sensor_quality",
                    "sensor_age_s",
                )
            }

            record_evaluation_state(env, history)
            succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            inference_s = 0.0
            render_s = 0.0
            count = (
                env.max_episode_length
                if args.max_decisions is None
                else min(args.max_decisions, env.max_episode_length)
            )
            for step in range(count):
                if step % cadence == 0:
                    tic = time.monotonic()
                    if args.profile == "blackout":
                        # A disconnected camera delivers no scene-dependent pixels.
                        raw = {
                            "depth": np.full((len(case_ids), 2, *sensors.depth_size), np.nan, dtype=np.float32),
                            "wrist_rgb": np.zeros((len(case_ids), *sensors.wrist_size, 3), dtype=np.uint8),
                        }
                    else:
                        raw = sensors.capture(env.physics.qpos.cpu().numpy())
                    features, quality = sensor_features(raw, args.profile, args.seed + start, step // cadence)
                    render_s += time.monotonic() - tic
                age = (step % cadence) * dt
                if mode == "teacher":
                    action = teacher_labels(teacher, env, env.get_observations())
                else:
                    tic = time.monotonic()
                    action = actor(torch.from_numpy(features), torch.from_numpy(robot_observation(env, age)))
                    inference_s += time.monotonic() - tic
                    action = action.to(env.device)
                intervals = env.frame[:, None] + torch.arange(env.settings.frames_per_action, device=env.device)
                pulse = (intervals >= env.push_start[:, None]) & (
                    intervals < env.push_start[:, None] + env.settings.push_frames
                )
                pulse &= (intervals < env.refs.terminal[env.clip, None]) & ~env.finished[:, None]
                history["applied_force_n"].append((env.impulse_force[:, None] * pulse[..., None]).cpu().numpy().copy())
                _, _, _, extras = env.step(action)
                succeeded |= extras["task_metrics"]["complete"]
                record_evaluation_state(env, history)
                history["actuator_targets"].append(env.last_target.cpu().numpy().copy())
                history["joint_residual_rad"].append((env.applied * env.limits).cpu().numpy().copy())
                history["sensor_quality"].append(quality.copy())
                history["sensor_age_s"].append(np.full(env.num_envs, age, np.float32))
            timing[mode]["sensor_frontend_s"] += render_s
            timing[mode]["actor_inference_s"] += inference_s
            timing[mode]["decision_samples"] += env.num_envs * count
            timing[mode]["captures"] += env.num_envs * ((count + cadence - 1) // cadence)
            timing[mode]["sensor_period_s"] = cadence * dt
            arrays = save_trajectory(env, history, case_ids, args, mode)
            outputs[mode].append(arrays)
            for i, case in enumerate(case_ids):
                end = int(arrays["terminal_state_index"][i])
                sample = end - 1 if end > 0 else -1
                usable = bool(arrays["sensor_handoff_ok"][i])
                results[mode].append(
                    dict(
                        trial_id=int(case),
                        clip_id=env.refs.clip_ids[int(env.clip[i])],
                        nominal=bool(env.nominal[i]),
                        endpoint_contact_pose_success=bool(succeeded[i]),
                        sensor_usable=usable,
                        sensor_age_s=float(arrays["sensor_age_s"][i, sample]),
                        # Independent six-face certification is required before handoff.
                        vla_status="awaiting_independent_face_certificate" if usable else "defer_sensor_blackout",
                        bin_decision=None,
                        bin_status="defer_to_vla",
                        measured_joints_rad=arrays["qpos"][i, end, :6].tolist(),
                        hold_joint_targets_rad=arrays["actuator_targets"][i, sample].tolist(),
                    ),
                )
            print(
                f"Evaluated {mode} cases {start}:{case_ids[-1] + 1}; "
                f"{time.monotonic() - started:.1f}s; render={render_s:.2f}s infer={inference_s:.3f}s",
                flush=True,
            )
        del env, teacher
    paths = []
    for mode in modes:
        first = outputs[mode][0]
        arrays = {}
        for key, value in first.items():
            arrays[key] = value if value.ndim == 0 else np.concatenate([o[key] for o in outputs[mode]], axis=0)
        path = args.output / f"{mode}_trajectories.npz"
        np.savez_compressed(path, **arrays)
        paths.append(path)
    report = dict(
        task="duplo_sensor_closed_loop_v1",
        seed=args.seed,
        physics=args.physics,
        sensor_profile=args.profile,
        glossy_render=args.glossy_render,
        trials=args.trials,
        full_trials=args.max_decisions is None,
        teacher_checkpoint=str(args.teacher_checkpoint.resolve()),
        teacher_sha256=digest(args.teacher_checkpoint),
        teacher_iteration=teacher_saved["iteration"],
        bank_sha256=digest(args.references),
        scene_sha256=digest(args.scene),
        environment=teacher_saved["env_cfg"],
        elapsed_s=time.monotonic() - started,
        metric_scope="Physical contact/pose diagnostics; independent six-face scorer required",
        motion_policy="Uninterrupted nominal servo commands plus controller residual; sensor quality gates VLA only",
        motion_only_blackout_diagnostic=args.profile == "blackout",
        timing=timing,
        sensor_quality_columns=[
            "depth_primary_valid_fraction",
            "depth_aux_valid_fraction",
            "wrist_contour_confidence",
            "wrist_signal",
            "either_modality_usable",
        ],
        case_randomization="Per-case SeedSequence([seed,trial_id]), invariant to batching and controller",
        controllers={
            m: dict(
                endpoint_contact_pose_successes=sum(r["endpoint_contact_pose_success"] for r in results[m]),
                sensor_usable=sum(r["sensor_usable"] for r in results[m]),
                trajectory_file=f"{m}_trajectories.npz",
                trials=results[m],
            )
            for m in modes
        },
    )
    write_json(args.output / "evaluation.json", report)
    if hasattr(sensors, "close"):
        sensors.close()
    if args.score:
        subprocess.run(
            [
                sys.executable,
                str(args.scorer),
                "--scene",
                str(args.scene),
                "--references",
                str(args.references),
                "--rollouts",
                *map(str, paths),
                "--output",
                str(args.output / "face_scores"),
                "--workers",
                str(args.score_workers),
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("collect", "eval"):
        p = sub.add_parser(mode)
        p.add_argument("--scene", type=Path, default=DEFAULT_BANK / "scene.xml")
        p.add_argument("--references", type=Path, default=DEFAULT_BANK / "references.npz")
        p.add_argument("--teacher-checkpoint", type=Path, default=DEFAULT_BANK / "ppo/multiview_checkpoint.pt")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--trials", type=int, default=160 if mode == "collect" else 40)
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--sensor-every", type=int, default=2)
        p.add_argument("--physics", choices=("mjwarp", "cpu"), default="mjwarp")
        p.add_argument(
            "--glossy-render",
            action="store_true",
            help="Add shiny plastic and two directional lights to the camera renderer",
        )
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--seed", type=int, default=731 if mode == "collect" else 90210)
        p.add_argument("--max-decisions", type=int, help="Smoke only: truncate physical rollouts and mark them partial")
        p.add_argument(
            "--profile",
            choices=("clean", "reflection", "severe", "blackout", "depth_only", "wrist_only"),
            default="clean",
        )
    c = sub.choices["collect"]
    c.add_argument(
        "--record-severe",
        action="store_true",
        help="Also encode severe glare and temporally correlated losses for robust training",
    )
    c.add_argument("--split", choices=("train", "eval"), default="train")
    c.add_argument(
        "--case-offset", type=int, default=0, help="First case ID. IDs beyond the clip count randomize physics"
    )
    c.add_argument("--student-checkpoint", type=Path, help="Run DAgger on student-visited physical states")
    c.add_argument("--teacher-mix", type=float, default=0.0)
    e = sub.choices["eval"]
    e.add_argument("--student-checkpoints", type=Path, nargs="+", required=True)
    e.add_argument("--student-names", nargs="+", help="Unique rollout names for side-by-side checkpoint ablations")
    e.add_argument("--score", action="store_true")
    e.add_argument("--scorer", type=Path, default=Path(__file__).with_name("multiview_evaluate.py"))
    e.add_argument("--score-workers", type=int, default=4)
    f = sub.add_parser("fit")
    f.add_argument("--datasets", type=Path, nargs="+", required=True)
    f.add_argument(
        "--train-profiles", nargs="+", choices=("clean", "reflection", "robust"), default=("clean", "reflection")
    )
    f.add_argument("--teacher-checkpoint", type=Path, help="Location of the original labeling checkpoint if moved")
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--epochs", type=int, default=80)
    f.add_argument("--minibatch", type=int, default=1024)
    f.add_argument("--hidden", type=int, default=128)
    f.add_argument("--learning-rate", type=float, default=0.001)
    f.add_argument("--validation-fraction", type=float, default=0.2)
    f.add_argument("--device", default="cpu")
    f.add_argument("--cpu-threads", type=int, default=4)
    f.add_argument("--seed", type=int, default=8128)
    args = parser.parse_args()
    if hasattr(args, "trials") and min(args.trials, args.batch_size, args.sensor_every) < 1:
        parser.error("trials, batch-size and sensor-every must be positive")
    if getattr(args, "max_decisions", 1) is not None and getattr(args, "max_decisions", 1) < 1:
        parser.error("max-decisions must be positive")
    if not 0 <= getattr(args, "teacher_mix", 0) <= 1:
        parser.error("teacher-mix must be in [0,1]")
    if args.mode == "fit" and (
        not 0 < args.validation_fraction < 1 or min(args.epochs, args.minibatch, args.hidden) < 1
    ):
        parser.error("Invalid training count or validation fraction")
    torch.set_num_threads(getattr(args, "cpu_threads", 4))
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    {"collect": collect, "fit": fit, "eval": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
