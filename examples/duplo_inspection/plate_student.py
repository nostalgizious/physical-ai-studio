# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Train and deploy a recurrent, reference-free six-brick camera student.

``collect`` records absolute teacher motor targets on real physical teacher or
DAgger trajectories. ``fit`` learns complete sequences with carried GRU memory.
``eval`` executes learned targets directly, independently of the teacher command
path. The deployment API accepts camera features and twelve measured encoders.
Target selection uses the initial measured gripper FK hover and camera color;
neither object truth nor a supplied target color enters deployment observations.

Oracle state, reference phase, contacts and layout identity exist only in the
collection/evaluation harness and saved audit files. They never enter the actor.
"""

from __future__ import annotations

# Standalone experiment entry point; simulation and tracking imports remain lazy.
# ruff: file-ignore[implicit-namespace-package, any-type, import-outside-top-level, magic-value-comparison, too-many-locals, too-many-statements, undocumented-public-init, undocumented-public-method, undocumented-public-function, docstring-missing-returns, docstring-missing-exception, raise-vanilla-args, raw-string-in-exception, f-string-in-exception, print, too-many-branches]
import argparse
import contextlib
import hashlib
import json
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
ROBOT_DIM = 12
TASK = "duplo_plate_camera_recurrent_v1"
DATA_TASK = "duplo_plate_absolute_sequences_v1"


def write_json(path: Path, value: Any) -> None:
    """Write strict JSON metadata."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    """Return the SHA256 content identity of an input."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoder_observation(joints: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    """Allowlist only six measured joint positions and six measured velocities."""
    q, v = np.asarray(joints, dtype=np.float32), np.asarray(velocities, dtype=np.float32)
    if q.shape != v.shape or q.shape[-1] != 6:
        raise ValueError("Expected matching [...,6] measured encoder arrays")
    result = np.concatenate((q, v), axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("Measured encoders must be finite")
    return result


class RecurrentCameraStudent(nn.Module):
    """Predict absolute executable servo chunks and completion from sensor history.

    The fixed servo bounds describe hardware limits. No reference trajectory,
    nominal joint target, phase, progress, elapsed time or object identity is an
    argument or buffer. The GRU state starts at zero once per physical episode.
    """

    def __init__(
        self,
        sensor_dim: int,
        servo_low: torch.Tensor,
        servo_high: torch.Tensor,
        *,
        hidden: int = 192,
        chunk_steps: int = 16,
        lookahead: int = 0,
    ) -> None:
        super().__init__()
        if servo_low.shape != (6,) or servo_high.shape != (6,) or not torch.all(servo_high > servo_low):
            raise ValueError("Six ordered finite hardware servo bounds are required")
        self.sensor_dim, self.hidden, self.chunk_steps = sensor_dim, hidden, chunk_steps
        self.register_buffer("mean", torch.zeros(sensor_dim + ROBOT_DIM))
        self.register_buffer("scale", torch.ones(sensor_dim + ROBOT_DIM))
        self.register_buffer("servo_center", (servo_high + servo_low).float() / 2)
        self.register_buffer("servo_half_range", (servo_high - servo_low).float() / 2)
        self.register_buffer("servo_delta_scale", torch.minimum(self.servo_half_range, torch.full((6,), 0.75)))
        self.encoder = nn.Sequential(nn.Linear(sensor_dim + ROBOT_DIM, hidden), nn.ELU())
        self.memory = nn.GRU(hidden, hidden, batch_first=True)
        self.commands = nn.Linear(hidden, chunk_steps * 6)
        self.lookahead = lookahead
        self.waypoint = nn.Linear(hidden, 6) if lookahead else None
        self.completion = nn.Linear(hidden, 1)
        # Initial deployment holds measured joints. Learning moves from the
        # actual robot pose; it never composes a nominal trajectory externally.
        nn.init.zeros_(self.commands.weight)
        nn.init.zeros_(self.commands.bias)

    def forward(
        self,
        camera: torch.Tensor,
        encoders: torch.Tensor,
        memory: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accept [batch,sequence,features], encoders and prior recurrent memory."""
        commands, completion, memory, _ = self.predict(camera, encoders, memory)
        return commands, completion, memory

    def predict(self, camera, encoders, memory):
        """A learned future pose can anchor feedback when the measured arm deviates."""
        if camera.ndim != 3 or encoders.shape != (*camera.shape[:2], ROBOT_DIM):
            raise ValueError("Expected camera [B,T,F] and measured encoders [B,T,12]")
        if camera.shape[-1] != self.sensor_dim:
            raise ValueError("Camera feature dimension differs from the trained encoder")
        x = torch.cat((camera, encoders), dim=-1)
        x = self.encoder(((x - self.mean) / self.scale).clamp(-12, 12))
        x, memory = self.memory(x, memory)
        delta = torch.tanh(self.commands(x)).reshape(*x.shape[:2], self.chunk_steps, 6)
        command = encoders[..., None, :6] + self.servo_delta_scale * delta
        waypoint = None
        if self.waypoint is not None:
            waypoint = self.servo_center + self.servo_half_range * self.waypoint(x).tanh()
            command = command + (waypoint - encoders[..., :6]).unsqueeze(-2) / self.lookahead
        upper, lower = self.servo_center + self.servo_half_range, self.servo_center - self.servo_half_range
        command = torch.maximum(
            torch.minimum(command, upper),
            lower,
        )
        return command, self.completion(x).squeeze(-1), memory, waypoint


@dataclass
class DeploymentState:
    """Memory local to one deployment, with no access to an environment or bank."""

    memory: torch.Tensor | None = None
    complete_streak: np.ndarray | None = None
    last_issued: np.ndarray | None = None
    stopped: np.ndarray | None = None


@torch.inference_mode()
def infer_action(
    actor: RecurrentCameraStudent,
    camera_features: np.ndarray,
    measured_joints: np.ndarray,
    measured_velocities: np.ndarray,
    state: DeploymentState,
    *,
    completion_threshold: float = 0.98,
    completion_streak: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Issue absolute commands using only camera features, encoders and memory.

    Completion holds the last command actually issued by this deployment. Its
    learned estimate is logged separately from independently certified success.
    This callable intentionally has no environment, trajectory or clock input.
    """
    camera = np.asarray(camera_features, dtype=np.float32)
    robot = encoder_observation(measured_joints, measured_velocities)
    if camera.ndim != 2 or camera.shape != (len(robot), actor.sensor_dim) or not np.isfinite(camera).all():
        raise ValueError("Expected finite camera features [batch,sensor_dim]")
    device = actor.mean.device
    command, logit, state.memory = actor(
        torch.as_tensor(camera[:, None], device=device),
        torch.as_tensor(robot[:, None], device=device),
        state.memory,
    )
    command = command[:, 0].cpu().numpy()
    probability = logit[:, 0].sigmoid().cpu().numpy()
    if state.complete_streak is None:
        state.complete_streak = np.zeros(len(camera), dtype=np.int32)
        state.stopped = np.zeros(len(camera), dtype=bool)
    state.complete_streak = np.where(probability >= completion_threshold, state.complete_streak + 1, 0)
    state.stopped |= state.complete_streak >= completion_streak
    if state.last_issued is not None:
        command[state.stopped] = state.last_issued[state.stopped, None]
    state.last_issued = command[:, -1].copy()
    return command, probability


def load_actor(path: Path, device: str = "cpu") -> tuple[RecurrentCameraStudent, dict]:
    """Load a deployment artifact containing network weights and servo limits."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("task") != TASK:
        raise ValueError(f"Not a reference-free recurrent camera checkpoint: {path}")
    actor = RecurrentCameraStudent(
        saved["sensor_dim"],
        torch.tensor(saved["servo_low"]),
        torch.tensor(saved["servo_high"]),
        hidden=saved["hidden"],
        chunk_steps=saved["chunk_steps"],
        lookahead=saved.get("lookahead", 0),
    )
    actor.load_state_dict(saved["state_dict"])
    return actor.to(device).eval(), saved


def make_env(args: argparse.Namespace, count: int, split: str) -> tuple[Any, Any, dict]:
    """Build a privileged teacher harness; deployment inference never calls it."""
    from mjlab.tasks.duplo_grasp.multiview import MultiViewReferences
    from mjlab.tasks.duplo_grasp.plate_env import PlateCfg, PlateEnv
    from mjlab.tasks.duplo_grasp.plate_physics import PlatePhysics
    from mjlab.tasks.duplo_grasp.plate_run import load_checkpoint, load_plate_actor, make_ppo, warm_start
    from plate_cpu import PlateCpuPhysics

    saved = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True)
    cfg = PlateCfg(**saved["env_cfg"])
    saved = load_checkpoint(args.teacher_checkpoint, cfg, digest(args.references))
    device = "cpu" if args.physics == "cpu" else args.device
    refs = MultiViewReferences(args.references, split, device)
    physics = PlateCpuPhysics(args.scene, count) if args.physics == "cpu" else PlatePhysics(args.scene, count, device)
    env_type = PlateEnv
    if getattr(args, "rig_v2", False):
        from twocam_rig_plate import make_rig_env

        env_type = make_rig_env()
    env = env_type(physics, refs, args.seed, evaluation=True, cfg=cfg)
    teacher = make_ppo(env, 1)
    load_plate_actor(teacher, saved)
    if getattr(args, "regrasp_feedback", False):
        teacher.use_regrasp_feedback = True
    if getattr(args, "tracking_teacher", None):
        tracking_actor = make_ppo(env, 1)
        warm_start(tracking_actor, args.tracking_teacher, env, saved["bank_sha256"])
        tracking_actor.eval_mode()
        teacher = (teacher, tracking_actor)
    return env, teacher, saved


@contextlib.contextmanager
def teacher_plate_layout(cameras: Any) -> Iterator[None]:
    """Use the same plate sampler as the two-camera teacher for this rollout."""
    if cameras.depth_cameras != ("cam_low", "cam_high"):
        yield
        return
    import plate_scene
    from mjlab.tasks.duplo_grasp import plate_env
    from twocam_rig_plate import patched_plate_scene

    names = ("PLATE_CENTER", "PLATE_RADIUS", "FLAT_RADIUS", "SAFE_RADIUS")
    original = {key: getattr(plate_scene, key) for key in names}
    env_center, env_radius = plate_env.PLATE_CENTER, plate_env.PLATE_RADIUS
    try:
        rig = patched_plate_scene()
        plate_env.PLATE_CENTER, plate_env.PLATE_RADIUS = rig.PLATE_CENTER, rig.PLATE_RADIUS
        yield
    finally:
        for key, value in original.items():
            setattr(plate_scene, key, value)
        plate_env.PLATE_CENTER, plate_env.PLATE_RADIUS = env_center, env_radius


@torch.inference_mode()
def teacher_action(teacher: Any, env: Any) -> torch.Tensor:
    """Query the privileged deterministic teacher only inside the data harness."""
    from mjlab.tasks.duplo_grasp.plate_run import teacher_action as action
    if isinstance(teacher, tuple):
        from mjlab.tasks.duplo_grasp.plate_run import acquisition_teacher
        return acquisition_teacher(*teacher, env, env.get_observations())
    return action(teacher, env, env.get_observations())


def tracking(output: Path, name: str, config: dict, stage: str, mode: str) -> Any:
    """Use the shared experiment tracker when it is installed."""
    try:
        from plate_wandb import track
    except ImportError:
        return contextlib.nullcontext(None)
    return track(output, name, config, stage=stage, mode=mode)


def _log(run: Any, values: dict, step: int) -> None:
    if run is not None:
        run.log(values, step=step)


def _model(env: Any) -> Any:
    return env.physics.sim.mj_model if hasattr(env.physics, "sim") else env.physics.model


def servo_bounds(env: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read actuator limits, with joint limits for unlimited position servos."""
    model = _model(env)
    result = np.asarray(model.actuator_ctrlrange[:6], dtype=np.float32).copy()
    for i in range(6):
        if not model.actuator_ctrllimited[i]:
            result[i] = model.jnt_range[model.actuator_trnid[i, 0]]
    if not np.isfinite(result).all() or np.any(result[:, 1] <= result[:, 0]):
        raise ValueError("Scene must define finite servo or joint limits")
    return result[:, 0], result[:, 1]


def _numpy(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy().copy() if isinstance(value, torch.Tensor) else np.asarray(value).copy()


def capture_packet(cameras: Any, env: Any, profile: str, seed: int, capture_index: int) -> dict:
    """Render actual state and perturb raw pixels with batching-independent noise."""
    from plate_vision import augment

    packet = cameras.capture(_numpy(env.physics.qpos), env.layout_colors)
    images = []
    for i, case in enumerate(_numpy(env.case_ids)):
        image = {name: np.asarray(value)[i].copy() for name, value in packet.items()}
        case_seed = int(np.random.default_rng(np.random.SeedSequence([seed, int(case)])).integers(0, 2**31 - 1))
        if cameras.recorded and profile != "recorded":
            image = augment(image, profile="recorded", seed=case_seed, step=capture_index)
        images.append(augment(image, profile=profile, seed=case_seed, step=capture_index))
    return {name: np.stack([image[name] for image in images]) for name in packet}


def features_from_packet(packet: dict, extractors: list[Any], robot_joints: np.ndarray) -> np.ndarray:
    """Extract deployment features from raw delivered pixels and encoders only."""
    values = []
    for i, extractor in enumerate(extractors):
        image = {name: np.asarray(value)[i].copy() for name, value in packet.items()}
        # Each extractor binds its initial cue from these measured encoders.
        cue_xy = extractor.cue_from_joints(robot_joints[i]) if not hasattr(extractor, "student_initial_cue") else None
        if cue_xy is not None:
            extractor.student_initial_cue = np.asarray(cue_xy).copy()
        value = extractor.features(image, None, extractor.student_initial_cue, robot_joints[i])
        values.append(value)
    return np.asarray(values, dtype=np.float32)


class RawCameraController:
    """Deploy from raw packets and encoders, retaining the last camera observation.

    Pass ``packet=None`` between fresh camera frames. Complete optical loss holds
    the last target actually issued, or holds measured joints before the first
    command. Lost images never advance actor memory or its completion streak.
    """

    def __init__(
        self,
        actor: RecurrentCameraStudent | None,
        extractors: list[Any],
        *,
        completion_threshold: float = 0.98,
        completion_streak: int = 8,
        visual_acquisition: bool = False,
    ) -> None:
        self.actor, self.extractors = actor, extractors
        self.completion_threshold, self.completion_streak = completion_threshold, completion_streak
        self.state = DeploymentState()
        self.features: np.ndarray | None = None
        self.sensor_available: np.ndarray | None = None
        self.acquired = np.zeros(len(extractors), dtype=bool)
        self.initial_hold: np.ndarray | None = None
        self.initial_hover: np.ndarray | None = None
        self.status = np.full(len(extractors), "reacquire_hover", dtype="U24")
        self.visual_acquisition = visual_acquisition
        self.pickup = []
        if visual_acquisition:
            from plate_acquire import CameraAcquisition

            self.pickup = [CameraAcquisition(extractor._model) for extractor in extractors]

    def reset_for_hover(self, measured_joints: np.ndarray | None = None) -> None:
        """Accept a new VLA hover by clearing visual identity and recurrent memory.

        The caller physically positions the gripper before this explicit reset.
        The next packet derives the new cue only from measured robot encoders.
        No old target color, target track, stop decision or action history survives.
        """
        for extractor in self.extractors:
            extractor.reset()
            if hasattr(extractor, "student_initial_cue"):
                del extractor.student_initial_cue
        self.state = DeploymentState()
        self.features, self.sensor_available = None, None
        self.acquired[:] = False
        self.initial_hold = None if measured_joints is None else np.asarray(measured_joints, dtype=np.float32).copy()
        self.initial_hover = None
        self.status[:] = "reacquire_hover"
        if self.visual_acquisition:
            from plate_acquire import CameraAcquisition

            self.pickup = [CameraAcquisition(extractor._model) for extractor in self.extractors]

    def _acquisition(self, index: int, extractor: Any) -> bool:
        target = getattr(extractor, "target", None)
        if target is None or self.initial_hover is None:
            return False
        hover = self.initial_hover[index]
        distance = np.linalg.norm(np.asarray(target.xyz)[:2] - hover[:2])
        if (
            target.confidence < 0.25
            or target.support < 8
            or distance > 0.022
            or not (0.005 < target.xyz[2] < hover[2] + 0.003)
        ):
            return False
        # The frontend compares measured color support directly under the hover;
        # generic red silhouette centers can merge or duplicate dense instances.
        return bool(getattr(extractor, "acquisition_ok", True)) and not bool(getattr(extractor, "ambiguous", False))

    def observe(self, packet: dict, joints: np.ndarray) -> np.ndarray:
        if self.initial_hold is None:
            self.initial_hold = np.asarray(joints, dtype=np.float32).copy()
        if self.initial_hover is None:
            self.initial_hover = np.stack([
                extractor.jaw_midpoint(joint) for extractor, joint in zip(self.extractors, joints, strict=True)
            ])
        frontend = self.extractors[0]
        if getattr(frontend, "recorded", False):
            from recorded_camera import student_camera_packet

            packet = student_camera_packet(packet, frontend.depth_size, frontend.wrist_size)
        self.features = features_from_packet(packet, self.extractors, joints)
        depth = np.asarray(packet["depth"])
        wrist = np.asarray(packet["wrist_rgb"])
        valid_depth = np.isfinite(depth) & (depth > 0.025) & (depth < 1.2)
        depth_available = valid_depth.reshape(len(joints), -1).sum(-1) >= 16
        wrist_gray = wrist.mean(axis=-1).reshape(len(joints), -1)
        wrist_available = (np.ptp(wrist_gray, axis=1) > 8) & (((wrist_gray > 5) & (wrist_gray < 249)).sum(-1) >= 16)
        self.sensor_available = depth_available | wrist_available
        for i, extractor in enumerate(self.extractors):
            if not self.acquired[i]:
                self.acquired[i] = self.sensor_available[i] and self._acquisition(i, extractor)
                if not self.acquired[i]:
                    extractor.reset()
        return self.features

    @torch.inference_mode()
    def act(
        self,
        packet: dict | None,
        measured_joints: np.ndarray,
        measured_velocities: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if packet is not None:
            self.observe(packet, measured_joints)
        if self.features is None or self.sensor_available is None or self.actor is None:
            raise ValueError("A deployed actor and initial raw camera packet are required")
        memory = None if self.state.memory is None else self.state.memory.clone()
        streak = None if self.state.complete_streak is None else self.state.complete_streak.copy()
        stopped = None if self.state.stopped is None else self.state.stopped.copy()
        previous = None if self.state.last_issued is None else self.state.last_issued.copy()
        commands, probability = infer_action(
            self.actor,
            self.features,
            measured_joints,
            measured_velocities,
            self.state,
            completion_threshold=self.completion_threshold,
            completion_streak=self.completion_streak,
        )
        lost = ~self.sensor_available
        blocked = lost | ~self.acquired
        if blocked.any():
            hold = measured_joints.copy() if previous is None else previous
            hold[~self.acquired] = self.initial_hold[~self.acquired]
            commands[blocked] = hold[blocked, None]
            self.state.last_issued = commands[:, -1].copy()
            probability[blocked] = 0
            self.state.memory[:, blocked] = 0 if memory is None else memory[:, blocked]
            self.state.complete_streak[blocked] = 0 if streak is None else streak[blocked]
            self.state.stopped[blocked] = False if stopped is None else stopped[blocked]
        self.status[:] = "active"
        self.status[self.state.stopped] = "completion_hold"
        self.status[lost] = "sensor_hold"
        self.status[~self.acquired] = "reacquire_hover"
        for i, pickup in enumerate(self.pickup):
            if blocked[i] or pickup.state == "inspect":
                continue
            commands[i] = pickup.command(
                measured_joints[i],
                measured_velocities[i],
                self.extractors[i],
                self.initial_hover[i],
                commands[i],
                fresh=packet is not None,
            )
            self.state.complete_streak[i] = 0
            self.state.stopped[i] = False
            self.state.last_issued[i] = commands[i, -1]
            self.status[i] = pickup.state
            probability[i] = 0
        return commands, probability


def camera_features(cameras: Any, extractors: list[Any], env: Any, profile: str) -> np.ndarray:
    """Compatibility helper for simple physical smoke probes."""
    packet = capture_packet(cameras, env, profile, 0, 0)
    return features_from_packet(packet, extractors, _numpy(env.physics.qpos[:, :6]))


def physical_handoff_labels(model: Any, times: np.ndarray, qpos: np.ndarray, qvel: np.ndarray,
                            contacts: np.ndarray, camera: str = "inspection") -> np.ndarray:
    """Label readiness from measured inspection history and a stable held hover."""
    from multiview_data import certify, measure_hover
    from plate_audit import sustained

    labels = np.zeros(len(times), dtype=np.float32)
    target = contacts[:, 0]
    audit = certify(model, times, qpos, qvel, None, target, camera=camera)
    if audit["missing_faces"] or not audit["views_across_grasps"] or len(audit["reacquired_at_s"]) < 2:
        return labels
    ready_after = max(max(audit["first_seen_time_s"].values()), audit["reacquired_at_s"][1] + 0.24)
    wrong = contacts[:, 1:, :2].all(-1) & ~contacts[:, 1:, 2] & (qpos[:, 13:].reshape(-1, 5, 7)[:, :, 2] > 0.055)
    wrong_at = min(
        (times[group[0]] + 0.16 for bystander in wrong.T for group in sustained(times, bystander, 0.16)),
        default=np.inf,
    )
    held = target[:, :2].all(-1) & ~target[:, 2] & (qpos[:, 8] > 0.055)
    for i in np.flatnonzero(held & (times >= ready_after - 1e-7) & (times < wrong_at - 1e-7)):
        window = slice(None, i + 1)
        _, labels[i] = measure_hover(times[window], qpos[window], qvel[window], None, held[window])
    return labels


def _handoff_state(env: Any) -> tuple[np.ndarray, ...]:
    """Keep privileged measurements in the collection process for stop labels."""
    return tuple(_numpy(value).copy() for value in (env.physics.qpos, env.physics.qvel, env.physics.all_brick_contacts()))


def _case_metadata(env: Any, case_ids: np.ndarray, seed: int) -> list[dict]:
    clips = _numpy(env.clip)
    return [
        {
            "case_id": int(case),
            "seed": seed,
            "layout_seed": int(_numpy(env.layout_seeds)[i]),
            "placement_id": str(env.refs.clip_ids[clips[i]]),
            "colors": list(env.layout_colors[i]),
            "start_tip_xyz": _numpy(env.start_tip_xyz)[i].tolist(),
            "start_achieved_offset": _numpy(env.start_achieved_offset)[i].tolist(),
        }
        for i, case in enumerate(case_ids)
    ]


@torch.inference_mode()
def collect(args: argparse.Namespace) -> None:
    """Stream one sequence per actual teacher or DAgger physical rollout."""
    from plate_vision import PlateCameras

    args.output.mkdir(parents=True, exist_ok=True)
    episodes_dir = args.output / "episodes"
    episodes_dir.mkdir(exist_ok=True)
    actor, actor_saved = (None, None) if args.student_checkpoint is None else load_actor(args.student_checkpoint)
    if args.profile is None:
        args.profile = "recorded" if actor_saved is None or actor_saved.get("recorded_frontend") else "clean"
    recorded_frontend = args.profile == "recorded" or bool(actor_saved and actor_saved.get("recorded_frontend"))
    started, manifest, sample_count = time.monotonic(), [], 0
    with (
        PlateCameras(args.scene, recorded=recorded_frontend) as cameras,
        teacher_plate_layout(cameras),
        tracking(
            args.output,
            args.name,
            vars_for_json(args),
            "collect",
            args.wandb_mode,
        ) as run,
    ):
        for start in range(args.case_offset, args.case_offset + args.trials, args.batch_size):
            case_ids = np.arange(start, min(start + args.batch_size, args.case_offset + args.trials))
            env, teacher, _ = make_env(args, len(case_ids), args.split)
            env.reset_cases(torch.as_tensor(case_ids, device=env.device), args.seed)
            meta = _case_metadata(env, case_ids, args.seed)
            extractors = [cameras.make_extractor() for _ in case_ids]
            controller = RawCameraController(actor, extractors, visual_acquisition=args.visual_acquisition)
            if actor_saved is not None and actor_saved.get("camera_every", 1) != args.camera_every:
                raise ValueError("DAgger camera cadence must match the deployed checkpoint")
            rows = {name: [] for name in ("camera", "encoders", "target_controls", "issued_controls")}
            handoff_states = [_handoff_state(env)]
            low, high = servo_bounds(env)
            decisions = env.max_episode_length if args.max_decisions is None else args.max_decisions
            online_complete = np.zeros(len(case_ids), dtype=bool)
            for decision in range(decisions):
                robot = encoder_observation(_numpy(env.physics.qpos[:, :6]), _numpy(env.physics.qvel[:, :6]))
                packet = None
                if decision % args.camera_every == 0:
                    packet = capture_packet(cameras, env, args.profile, args.seed, decision // args.camera_every)
                oracle_action = teacher_action(teacher, env)
                proposed = env.controls_for_actions(oracle_action)
                active = ~_numpy(env.finished)
                if actor is None:
                    if packet is not None:
                        controller.observe(packet, robot[:, :6])
                    _, _, _, extras = env.step(oracle_action)
                    online_complete |= _numpy(extras["task_metrics"]["complete"])
                    labels = _numpy(env.applied_controls)
                else:
                    if actor_saved["chunk_steps"] != proposed.shape[1]:
                        raise ValueError("DAgger checkpoint and teacher servo chunk sizes differ")
                    commands, _ = controller.act(packet, robot[:, :6], robot[:, 6:])
                    mask = np.array([
                        np.random.default_rng(np.random.SeedSequence([args.seed, int(case), decision])).random()
                        < args.teacher_mix
                        for case in case_ids
                    ])
                    labels = _numpy(proposed)
                    commands[mask] = labels[mask]
                    actual = torch.as_tensor(commands, device=env.device)
                    # Only the privileged labeler consumes its previous physical correction.
                    # Keep it aligned with the mixed action actually issued at this decision.
                    source = torch.minimum(env.frame + 3, env.refs.terminal[env.clip] - 1)
                    nominal_end = env.refs.controls[env.clip, source, -1]
                    correction = ((actual[:, -1] - nominal_end) / env.limits).clamp(-1, 1)
                    env.applied.copy_(torch.where(env.finished[:, None], env.applied, correction))
                    env.step_controls(actual)
                    # Teacher mixing changes the command actually issued; the
                    # sensor-loss hold must remember that real motor target.
                    controller.state.last_issued = _numpy(env.applied_controls[:, -1])
                for name, value in (
                    ("camera", controller.features),
                    ("encoders", robot),
                    ("target_controls", labels),
                    ("issued_controls", _numpy(env.applied_controls)),
                ):
                    rows[name].append(np.asarray(value).copy())
                handoff_states.append(_handoff_state(env))
                # Record valid input decisions; completed worlds keep simulating
                # while other worlds finish, but padded rows do not train.
                rows.setdefault("valid", []).append(active)
                if bool(env.finished.all()):
                    break
            arrays = {name: np.stack(value, axis=1) for name, value in rows.items()}
            handoff_qpos, handoff_qvel, handoff_contacts = (np.stack(values, axis=1) for values in zip(*handoff_states, strict=True))
            action_dt = float(env.physics.sim.mj_model.opt.timestep) * arrays["target_controls"].shape[-2]
            for i, case in enumerate(case_ids):
                valid = arrays["valid"][i]
                length = int(valid.sum())
                episode = {name: value[i, :length] for name, value in arrays.items() if name != "valid"}
                stops = physical_handoff_labels(
                    env.physics.sim.mj_model, np.arange(length + 1) * action_dt,
                    handoff_qpos[i, :length + 1], handoff_qvel[i, :length + 1], handoff_contacts[i, :length + 1],
                    camera=cameras.depth_cameras[0],
                )
                episode["completion"] = stops[:-1]
                meta[i].update(
                    teacher_online_complete=bool(online_complete[i]),
                    physical_handoff_at_end=bool(stops[-1]),
                    wrong_grip_seen=bool(env.wrong_grip_seen[i]),
                )
                path = episodes_dir / f"case_{case:07d}.npz"
                np.savez_compressed(path, **episode, metadata=np.asarray(json.dumps(meta[i])))
                manifest.append(dict(path=str(path.relative_to(args.output)), steps=length, **meta[i]))
                sample_count += length
            _log(run, {"collection/episodes": len(manifest), "collection/samples": sample_count}, len(manifest))
            write_json(
                args.output / "collection.progress.json",
                {
                    "task": DATA_TASK,
                    "complete": False,
                    "episodes": manifest,
                    "samples": sample_count,
                    "requested_trials": args.trials,
                },
            )
            print(f"Collected {len(manifest)}/{args.trials} physical sequences ({sample_count} decisions)", flush=True)
            del env, teacher
    metadata = {
        "task": DATA_TASK,
        "complete": True,
        "episodes": manifest,
        "sensor_dim": int(arrays["camera"].shape[-1]),
        "chunk_steps": int(arrays["target_controls"].shape[-2]),
        "servo_low": low.tolist(),
        "servo_high": high.tolist(),
        "control_dt_s": 0.005,
        "action_dt_s": int(arrays["target_controls"].shape[-2]) * 0.005,
        "teacher_sha256": digest(args.teacher_checkpoint),
        "scene_sha256": digest(args.scene),
        "bank_sha256": digest(args.references),
        "source_split": args.split,
        "labels": "actually issued absolute teacher servo chunks"
        if actor is None
        else "teacher absolute servo proposals on DAgger physical states",
        "student_checkpoint": None if args.student_checkpoint is None else str(args.student_checkpoint),
        "teacher_mix": args.teacher_mix,
        "profile": args.profile,
        "recorded_frontend": recorded_frontend,
        "camera_every": args.camera_every,
        "full_episodes": args.max_decisions is None,
        "observation_allowlist": [
            "camera-derived features and retained visual hover cue",
            "six measured joint positions",
            "six measured joint velocities",
            "GRU memory",
        ],
        "elapsed_s": time.monotonic() - started,
    }
    write_json(args.output / "collection.json", metadata)


def split_episodes(episodes: list[dict], fraction: float, seed: int) -> tuple[list[int], list[int], dict]:
    """Split connected placement/layout groups so neither identity crosses sides."""
    parents = list(range(len(episodes)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen: dict[tuple[str, str], int] = {}
    for i, episode in enumerate(episodes):
        for kind, value in (("placement", episode["placement_id"]), ("layout", str(episode["layout_seed"]))):
            key = kind, str(value)
            if key in seen:
                parents[find(i)] = find(seen[key])
            else:
                seen[key] = i
    components: dict[int, list[int]] = {}
    for i in range(len(episodes)):
        components.setdefault(find(i), []).append(i)
    groups = list(components.values())
    if len(groups) < 2:
        raise ValueError("Training requires at least two independent placement/layout components")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    count = max(1, min(len(groups) - 1, round(len(groups) * fraction)))
    validation = sorted(i for group in groups[:count] for i in group)
    training = sorted(i for group in groups[count:] for i in group)
    metadata = {
        "train_placements": sorted({episodes[i]["placement_id"] for i in training}),
        "validation_placements": sorted({episodes[i]["placement_id"] for i in validation}),
        "train_layouts": sorted({episodes[i]["layout_seed"] for i in training}),
        "validation_layouts": sorted({episodes[i]["layout_seed"] for i in validation}),
        "connected_components": len(groups),
    }
    return training, validation, metadata


def _episode_batches(
    episodes: list[dict],
    ids: list[int],
    minibatch: int,
    device: str,
) -> Any:
    for start in range(0, len(ids), minibatch):
        batch = [episodes[i] for i in ids[start : start + minibatch]]
        length = max(len(row["camera"]) for row in batch)
        values = {}
        for name in ("camera", "encoders", "target_controls", "completion"):
            sample = batch[0][name]
            data = np.zeros((len(batch), length, *sample.shape[1:]), dtype=np.float32)
            for i, row in enumerate(batch):
                data[i, : len(row[name])] = row[name]
            values[name] = torch.as_tensor(data, device=device)
        valid = np.arange(length)[None] < np.array([len(row["camera"]) for row in batch])[:, None]
        values["valid"] = torch.as_tensor(valid, device=device)
        yield values


def _sequence_loss(
    actor: RecurrentCameraStudent,
    batch: dict,
    start: int,
    end: int,
    memory: torch.Tensor | None,
    completion_weight: float,
    motor_scale: torch.Tensor,
    encoder_noise_rad: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    measured = batch["encoders"][:, start:end]
    if encoder_noise_rad:
        # Denoising supervision gives the feedback controller practice returning
        # to the teacher command from a small measured tracking discrepancy.
        measured = measured.clone()
        bias = torch.randn_like(measured[:, :1, :6]) * encoder_noise_rad
        measured[:, :, :6] += bias + torch.randn_like(measured[:, :, :6]) * (encoder_noise_rad * 0.3)
    if encoder_noise_rad and actor.lookahead:
        keep_velocity = torch.rand_like(measured[:, :1, :1]) > 0.35
        measured[:, :, 6:] *= keep_velocity
    commands, logits, memory, waypoint = actor.predict(batch["camera"][:, start:end], measured, memory)
    valid = batch["valid"][:, start:end]
    normalized = (commands - batch["target_controls"][:, start:end]) / motor_scale
    command_loss = normalized.square().mean((-1, -2))
    if waypoint is not None:
        times = torch.arange(start, start + waypoint.shape[1], device=waypoint.device)
        last = batch["valid"].sum(1, keepdim=True) - 1
        future = torch.minimum(times[None, :] + actor.lookahead, last)
        labels_ahead = batch["target_controls"][:, :, -1].gather(1, future[..., None].expand(-1, -1, 6))
        command_loss += 0.20 * ((waypoint - labels_ahead) / (motor_scale * actor.lookahead + 0.06)).square().mean(-1)
    labels = batch["completion"][:, start:end]
    # Rare completion positives otherwise disappear behind long manipulation.
    binary = nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
        pos_weight=logits.new_tensor(12.0),
    )
    loss = ((command_loss + completion_weight * binary) * valid).sum() / valid.sum().clamp_min(1)
    errors = {
        "squared_rad": float(
            ((commands - batch["target_controls"][:, start:end]).square().mean((-1, -2)) * valid).sum().detach(),
        ),
        "samples": int(valid.sum()),
    }
    return loss, memory, errors


def fit(args: argparse.Namespace) -> None:
    """Train truncated BPTT in episode order, carrying memory between segments."""
    started = time.monotonic()
    if args.lookahead < 0 or args.encoder_noise_rad < 0:
        raise ValueError("Lookahead and encoder noise must be nonnegative")
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    episodes, metadata, records = [], [], []
    for source in args.datasets:
        manifest_path = source if source.is_file() else source / "collection.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("task") != DATA_TASK or manifest["source_split"] != "train":
            raise ValueError("Only training-split absolute command sequences can train a student")
        manifest.setdefault("recorded_frontend", manifest.get("profile") == "recorded")
        metadata.append(manifest)
        for row in manifest["episodes"]:
            with np.load(manifest_path.parent / row["path"], allow_pickle=False) as saved:
                episodes.append({
                    name: saved[name].astype(np.float32)
                    for name in ("camera", "encoders", "target_controls", "completion")
                })
            records.append(row)
    first = metadata[0]
    for manifest in metadata[1:]:
        for name in (
            "sensor_dim", "chunk_steps", "servo_low", "servo_high", "action_dt_s", "camera_every", "recorded_frontend",
        ):
            if manifest[name] != first[name]:
                raise ValueError(f"Dataset {name} differs")
    train_ids, val_ids, split = split_episodes(records, args.validation_fraction, args.seed)
    write_json(args.output / "split.json", split)
    actor = RecurrentCameraStudent(
        first["sensor_dim"],
        torch.tensor(first["servo_low"]),
        torch.tensor(first["servo_high"]),
        hidden=args.hidden,
        chunk_steps=first["chunk_steps"],
        lookahead=args.lookahead,
    ).to(args.device)
    observations = np.concatenate([
        np.concatenate((episodes[i]["camera"], episodes[i]["encoders"]), -1) for i in train_ids
    ])
    actor.mean.copy_(torch.as_tensor(observations.mean(0), device=args.device))
    actor.scale.copy_(torch.as_tensor(observations.std(0).clip(0.03), device=args.device))
    # Pan corrections are small in radians and determine which brick is picked.
    # Give each joint comparable weight from training-split servo variation.
    changes = np.concatenate([
        episodes[i]["target_controls"][:, -1] - episodes[i]["encoders"][:, :6] for i in train_ids
    ])
    motor_scale = torch.as_tensor(changes.std(0).clip(0.012, 0.25), device=args.device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    rng, best, history = np.random.default_rng(args.seed), math.inf, []
    with tracking(args.output, args.name, vars_for_json(args), "fit", args.wandb_mode) as run:
        for epoch in range(args.epochs):
            actor.train()
            order = list(np.asarray(train_ids)[rng.permutation(len(train_ids))])
            for batch in _episode_batches(episodes, order, args.minibatch, args.device):
                memory = None
                for start in range(0, batch["camera"].shape[1], args.sequence_length):
                    optimizer.zero_grad(set_to_none=True)
                    loss, memory, _ = _sequence_loss(
                        actor,
                        batch,
                        start,
                        start + args.sequence_length,
                        memory,
                        args.completion_weight,
                        motor_scale,
                        args.encoder_noise_rad,
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                    optimizer.step()
                    memory = memory.detach()
            actor.eval()
            squared, count, total = 0.0, 0, 0.0
            with torch.inference_mode():
                for batch in _episode_batches(episodes, val_ids, args.minibatch, args.device):
                    memory = None
                    for start in range(0, batch["camera"].shape[1], args.sequence_length):
                        loss, memory, error = _sequence_loss(
                            actor,
                            batch,
                            start,
                            start + args.sequence_length,
                            memory,
                            args.completion_weight,
                            motor_scale,
                        )
                        squared += error["squared_rad"]
                        count += error["samples"]
                        total += float(loss) * error["samples"]
            row = {
                "epoch": epoch + 1,
                "validation_loss": total / count,
                "validation_command_rmse_rad": math.sqrt(squared / count),
            }
            history.append(row)
            _log(run, {f"fit/{name}": value for name, value in row.items()}, epoch + 1)
            if row["validation_loss"] < best:
                best = row["validation_loss"]
                torch.save(
                    {
                        "task": TASK,
                        "state_dict": {name: value.cpu() for name, value in actor.state_dict().items()},
                        "sensor_dim": actor.sensor_dim,
                        "lookahead": actor.lookahead,
                        "hidden": actor.hidden,
                        "chunk_steps": actor.chunk_steps,
                        "servo_low": first["servo_low"],
                        "servo_high": first["servo_high"],
                        "action_dt_s": first["action_dt_s"],
                        "camera_every": first["camera_every"],
                        "recorded_frontend": first["recorded_frontend"],
                        "target_cue": (
                            "initial measured gripper FK hover; color inferred and retained by camera frontend"
                        ),
                        "epoch": epoch + 1,
                        "validation": row,
                        "observation_allowlist": first["observation_allowlist"],
                    },
                    args.output / "student.pt",
                )
            if (epoch + 1) % args.log_every == 0 or epoch == 0:
                print(json.dumps(row), flush=True)
    write_json(
        args.output / "training.json",
        {"history": history, "split": split, "datasets": [str(path) for path in args.datasets],
         "elapsed_s": time.monotonic() - started, "episodes": len(records),
         "training_episodes": len(train_ids), "validation_episodes": len(val_ids)},
    )


def _audit_state(env: Any, history: dict, elapsed_s: float) -> None:
    """Record raw physics and oracle phase only after leaving inference."""
    qpos, qvel = _numpy(env.physics.qpos), _numpy(env.physics.qvel)
    frame = _numpy(env.frame).clip(0, env.refs.phase_text.shape[1] - 1)
    values = {
        "raw_qpos": qpos,
        "raw_qvel": qvel,
        "qpos": qpos,
        "qvel": qvel,
        "target_qpos": qpos[:, :13],
        "target_qvel": qvel[:, :12],
        "distractor_qpos": qpos[:, 13:].reshape(len(qpos), 5, 7),
        "distractor_qvel": qvel[:, 12:].reshape(len(qpos), 5, 6),
        "contacts": _numpy(env.physics.brick_contacts()),
        "all_contacts": _numpy(env.physics.all_brick_contacts()),
        "phase": env.refs.phase_text[_numpy(env.clip), frame],
        "time_s": np.full(len(qpos), elapsed_s, dtype=np.float64),
        "reference_frame": frame,
    }
    for name, value in values.items():
        history.setdefault(name, []).append(value)


def _wrong_lifts(arrays: dict) -> tuple[list[int], float]:
    displacement = arrays["distractor_qpos"][..., 2] - arrays["distractor_qpos"][:, :1, :, 2]
    jaw_contact = arrays["all_contacts"][:, :, 1:, :2].any(-1)
    lift = ((displacement > 0.025) & jaw_contact).any(axis=1)
    return [int(value) for value in lift.sum(1)], float(displacement.max(initial=0))


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> None:
    """Run direct camera feedback for a fixed external evaluation budget."""
    from plate_vision import PlateCameras

    args.output.mkdir(parents=True, exist_ok=True)
    actor, saved = load_actor(args.student_checkpoint, args.inference_device)
    if args.profile is None:
        args.profile = "recorded" if saved.get("recorded_frontend") else "clean"
    recorded_frontend = args.profile == "recorded" or bool(saved.get("recorded_frontend"))
    if saved.get("camera_every", 1) != args.camera_every:
        raise ValueError("Evaluation camera cadence must match the deployed checkpoint")
    outputs, cases, timings = [], [], {"camera_s": 0.0, "inference_s": 0.0}
    dt = saved["action_dt_s"]
    count = math.ceil(args.duration / dt) if args.max_decisions is None else args.max_decisions
    with (
        PlateCameras(args.scene, recorded=recorded_frontend) as cameras,
        teacher_plate_layout(cameras),
        tracking(args.output, args.name, vars_for_json(args), "eval", args.wandb_mode) as run,
    ):
        for start in range(args.case_offset, args.case_offset + args.trials, args.batch_size):
            case_ids = np.arange(start, min(start + args.batch_size, args.case_offset + args.trials))
            env, _, _ = make_env(args, len(case_ids), "eval")
            env.reset_cases(torch.as_tensor(case_ids, device=env.device), args.seed)
            metadata = _case_metadata(env, case_ids, args.seed)
            history = {}
            extractors = [cameras.make_extractor() for _ in case_ids]
            controller = RawCameraController(
                actor,
                extractors,
                completion_threshold=args.completion_threshold,
                completion_streak=args.completion_streak,
                visual_acquisition=args.visual_acquisition,
            )
            _audit_state(env, history, 0.0)
            for decision in range(count):
                tic = time.monotonic()
                packet = None
                if decision % args.camera_every == 0:
                    packet = capture_packet(cameras, env, args.profile, args.seed, decision // args.camera_every)
                timings["camera_s"] += time.monotonic() - tic
                # Slice encoders before the inference call. The callable cannot
                # inspect env, reference storage, elapsed time or physical truth.
                joints, velocities = _numpy(env.physics.qpos[:, :6]), _numpy(env.physics.qvel[:, :6])
                tic = time.monotonic()
                commands, probability = controller.act(packet, joints, velocities)
                timings["inference_s"] += time.monotonic() - tic
                env.step_controls(torch.as_tensor(commands, device=env.device))
                history.setdefault("actuator_targets", []).append(_numpy(env.applied_controls))
                history.setdefault("completion_probability", []).append(probability.copy())
                history.setdefault("student_stopped", []).append(controller.state.stopped.copy())
                history.setdefault("camera_features", []).append(controller.features.copy())
                history.setdefault("sensor_available", []).append(controller.sensor_available.copy())
                history.setdefault("controller_status", []).append(controller.status.copy())
                history.setdefault("target_acquired", []).append(controller.acquired.copy())
                _audit_state(env, history, (decision + 1) * dt)
            arrays = {name: np.stack(value, axis=1) for name, value in history.items()}
            wrong, max_lift = _wrong_lifts(arrays)
            for i, item in enumerate(metadata):
                item.update(
                    wrong_object_lifts=wrong[i],
                    final_completion_probability=float(arrays["completion_probability"][i, -1]),
                    student_stopped=bool(controller.state.stopped[i]),
                    height_group="low"
                    if item["start_achieved_offset"][2] < -0.004
                    else "high"
                    if item["start_achieved_offset"][2] > 0.004
                    else "middle",
                )
                cases.append(item)
            arrays["trial_ids"] = case_ids
            arrays["clip_ids"] = np.asarray([row["placement_id"] for row in metadata])
            arrays["layout_seed"] = np.asarray([row["layout_seed"] for row in metadata])
            arrays["colors"] = np.asarray([row["colors"] for row in metadata])
            arrays["start_dz_m"] = np.asarray([row["start_achieved_offset"][2] for row in metadata])
            stopped_steps = arrays["student_stopped"]
            arrays["predicted_stop_time_s"] = np.where(stopped_steps.any(1), (stopped_steps.argmax(1) + 1) * dt, -1.0)
            outputs.append(arrays)
            _log(
                run,
                {
                    "evaluation/episodes": len(cases),
                    "evaluation/wrong_object_lifts": sum(row["wrong_object_lifts"] for row in cases),
                    "evaluation/max_distractor_lift_m": max_lift,
                },
                len(cases),
            )
            print(f"Evaluated {len(cases)}/{args.trials} full camera feedback episodes", flush=True)
            del env
    combined = {name: np.concatenate([row[name] for row in outputs], axis=0) for name in outputs[0]}
    np.savez_compressed(
        args.output / "rollouts.npz",
        **combined,
        schema_version=np.asarray(1),
        mode=np.asarray("reference_free_camera_student"),
        physics_timestep_s=np.asarray(0.005),
        reference_timestep_s=np.asarray(0.02),
        frames_per_action=np.asarray(saved["chunk_steps"] // 4),
        valid_state=np.ones(combined["time_s"].shape, dtype=bool),
        terminal_state_index=np.full(args.trials, count),
        sensor_handoff_ok=np.zeros(args.trials, dtype=bool),
    )
    groups = {
        group: {
            "trials": sum(row["height_group"] == group for row in cases),
            "wrong_object_lifts": sum(row["wrong_object_lifts"] for row in cases if row["height_group"] == group),
        }
        for group in ("low", "middle", "high")
    }
    write_json(
        args.output / "evaluation.json",
        {
            "task": TASK,
            "student_checkpoint": str(args.student_checkpoint),
            "duration_s": count * dt,
            "visual_acquisition": args.visual_acquisition,
            "profile": args.profile,
            "recorded_frontend": recorded_frontend,
            "cases": cases,
            "height_groups": groups,
            "timing": timings,
            "wrong_object_lifts": sum(row["wrong_object_lifts"] for row in cases),
            "six_face_success": "requires separate offline physical/camera certification",
            "vla_ready": False,
            "readiness_reason": "learned completion alone never authorizes VLA handoff",
        },
    )


def vars_for_json(args: argparse.Namespace) -> dict:
    """Normalize CLI settings for tracking."""
    return {
        name: str(value)
        if isinstance(value, Path)
        else [str(item) for item in value]
        if isinstance(value, list)
        else value
        for name, value in vars(args).items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("collect", "eval"):
        command = sub.add_parser(mode)
        command.add_argument("--scene", type=Path, required=True)
        command.add_argument("--references", type=Path, required=True)
        command.add_argument("--teacher-checkpoint", type=Path, required=True)
        command.add_argument("--student-checkpoint", type=Path, required=mode == "eval")
        command.add_argument("--trials", type=int, default=64 if mode == "collect" else 20)
        command.add_argument("--batch-size", type=int, default=8)
        command.add_argument("--case-offset", type=int, default=0)
        command.add_argument("--seed", type=int, default=731 if mode == "collect" else 90210)
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--physics", choices=("mjwarp", "cpu"), default="mjwarp")
        command.add_argument(
            "--profile", choices=("recorded", "clean", "reflection", "severe", "blackout"),
            help="New collections use recorded optics. Checkpoint runs use their saved frontend by default.",
        )
        command.add_argument("--rig-v2", action="store_true", help="Load a two-camera teacher trained with --rig-v2")
        command.add_argument("--camera-every", type=int, default=2, help="Decisions per fresh raw camera packet")
        command.add_argument(
            "--max-decisions",
            type=int,
            help="Explicit short smoke budget; omit for complete episodes",
        )
    collect_parser = sub.choices["collect"]
    collect_parser.add_argument("--regrasp-feedback", action="store_true", help="Use measured regrasp XY feedback in privileged teacher labels")
    collect_parser.add_argument("--tracking-teacher", type=Path, help="Original teacher for tracking after learned clearance")
    collect_parser.add_argument("--visual-acquisition", action="store_true",
                                help="Collect DAgger examples using camera-guided pickup and a recurrent inspector")
    collect_parser.add_argument("--split", choices=("train", "eval"), default="train")
    collect_parser.add_argument(
        "--teacher-mix",
        type=float,
        default=0.0,
        help="DAgger probability of executing the teacher proposal",
    )
    eval_parser = sub.choices["eval"]
    eval_parser.add_argument("--duration", type=float, default=60.0)
    eval_parser.add_argument("--inference-device", default="cpu")
    eval_parser.add_argument("--completion-threshold", type=float, default=0.98)
    eval_parser.add_argument("--completion-streak", type=int, default=8)
    eval_parser.add_argument(
        "--visual-acquisition",
        action="store_true",
        help="Compare camera/IK-guided initial pickup followed by the same learned inspector",
    )
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--datasets", type=Path, nargs="+", required=True)
    fit_parser.add_argument("--epochs", type=int, default=150)
    fit_parser.add_argument("--minibatch", type=int, default=8, help="Number of complete episode sequences")
    fit_parser.add_argument("--sequence-length", type=int, default=64)
    fit_parser.add_argument("--hidden", type=int, default=192)
    fit_parser.add_argument("--lookahead", type=int, default=0,
                            help="Learn a camera- and encoder-conditioned future joint pose this many decisions ahead")
    fit_parser.add_argument("--learning-rate", type=float, default=3e-4)
    fit_parser.add_argument("--completion-weight", type=float, default=0.02)
    fit_parser.add_argument(
        "--encoder-noise-rad", type=float, default=0.012, help="Position mismatch for action denoising during training"
    )
    fit_parser.add_argument("--validation-fraction", type=float, default=0.20)
    fit_parser.add_argument("--log-every", type=int, default=10)
    fit_parser.add_argument("--seed", type=int, default=773)
    fit_parser.add_argument("--device", default="cpu")
    for command in sub.choices.values():
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--name", default="plate-camera-student")
        command.add_argument("--wandb-mode", choices=("auto", "online", "offline", "disabled"), default="auto")
    args = parser.parse_args()
    if args.mode in {"collect", "eval"} and (
        min(args.trials, args.batch_size, args.camera_every) < 1
        or args.case_offset < 0
        or (args.max_decisions is not None and args.max_decisions < 1)
    ):
        parser.error("Trials, batch size and smoke budget must be positive; case offset must be nonnegative")
    if args.mode == "collect" and not 0 <= args.teacher_mix <= 1:
        parser.error("Teacher mix must be in [0,1]")
    if args.mode == "fit" and (
        not 0 < args.validation_fraction < 1
        or min(args.epochs, args.minibatch, args.hidden, args.sequence_length, args.log_every) < 1
    ):
        parser.error("Invalid training count or validation fraction")
    {"collect": collect, "fit": fit, "eval": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
