# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Camera student for the two-camera rig, distilled online in mjlab (stages 1 and 2).

Teacher: the rig-v2 residual PPO policy (``twocam_rig_plate.py``) acting on
privileged state. Its residual is turned into an *absolute* joint-target label in
the env (``controls_for_actions``, end of the 80 ms chunk) and handed to the
algorithm through an identity "teacher" model.

Student: absolute actions. Action = joint-target step from the measured joints,
divided by ``DELTA_SCALE`` (teacher steps stay within 1). Inputs:

* ``proprio``: measured joints and velocities, last commanded target
* ``plan`` (stage 1 only; stage 2 masks it): reference joints now and ahead,
  stage one-hot, progress, planned contacts and the planned brick pose
* ``heightmap`` and ``wrist``: ``twocam_vision.RigVision`` with the December 6
  Studio camera calibration

Training runs on mjlab's ``MjlabDistillationRunner`` (rsl_rl learn loop and
logger, W&B by default: fsandco/so101-duplo-inspection, run name = output dir)
with ``MixedPolicyDistillation`` (vendored from mjlab ``dev/vis-distil``):
teacher-executed envs decay from 100% to 0% by ``--ramp`` of the updates,
resampled per episode. Held-out student evals (and the teacher once) run
inside the process every ``--eval-every`` updates and log into the same run. Teacher-executed envs run the teacher's exact 16-tick
chunk. Student-executed envs interpolate linearly to their target, and the
env's residual state follows the command actually sent, so the next teacher
label starts from it.

Stage 2 (no plan at deployment): ``--init-student`` loads the stage-1 weights,
and ``--plan-drop-start/--plan-drop-end`` ramp the share of episodes run without
the plan from 0 to 1 (the plan vector and plan blob are zeroed, a keep flag says
so). ``--progress-window 4`` makes the reference progress-indexed: after every
decision the frame moves to the nearby reference state the robot is actually at
(0-2x the reference speed), so the teacher's labels and the env's object-tracking
and hold checks follow the student's own pace, not the planner's clock. Held-out
evals then score the student without a plan and count the inspection views
actually held (``Eval/student_views_held_mean``, of 6).

``--no-reference`` is the sensor-only contract for training and deployment. It
disables the plan, reference-seeded hover cue and reference clock from the first
observation, every reset and held-out evaluation. Their input slots stay constant
for pretrained weight compatibility. ``--heightmap-source rgb`` selects the RGB
stereo map (height, seen, confidence, provisional foreground, top/side luma);
the default depth source supplies four depth channels and two zero padding slots.
The reference bank remains private to teacher labels, start sampling and scoring.
``--progress-clock`` (with ``--no-reference``) puts a robot-computable clock in the
clock slot instead: decisions the arm has been still, completed holds and seconds
since the start (``twocam_progress_clock``). Without it a sensor-only student sees
identical inputs through an inspection hold and cannot learn when the hold is over.
``--teacher-timing state`` aligns those private references to measured physical
progress before scoring or reset. Stable contact/inspection milestones gate
progress, with no clock-offset cost or catch-up budget. ``clock`` preserves
legacy timing. ``--teacher-max-seconds`` explicitly truncates stalled episodes.

    cd physical-ai-studio
    PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl <mjlab python> \\
      examples/duplo_inspection/twocam_distill.py train --output artifacts/duplo_inspection/twocam/vision_student_s1
    # stage 2
    ... twocam_distill.py train --init-student artifacts/.../vision_student_h100b/model_200.pt \\
      --plan-drop-end 0.4 --progress-window 4 --p-start 0.5 --ramp 0.6 --output artifacts/.../vision_student_s2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn
from rsl_rl.env import VecEnv
from rsl_rl.modules.normalization import EmpiricalNormalization
from rsl_rl.modules.rnn import RNN
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils.wandb_log_writer import WandbLogWriter
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter
from twocam_deploy_contract import ACTION_CLIP, CAMERA_PROFILE, DELTA_SCALE
from vis_distil import MixedPolicyCollectionCfg, MixedPolicyDistillation

ROOT = Path(__file__).resolve().parents[2]
RIG = ROOT / "artifacts/duplo_inspection/twocam"
DEFAULT_TEACHER = RIG / "bank_teacher_v2_long/plate_checkpoint_000775.pt"
# Retain the pretrained actor's input sizes even when privileged inputs are disabled.
PLAN_DIM = 33


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_observation_config(saved: dict, fallback: dict | None = None) -> dict:
    """Recover the actor's sensor contract from a checkpoint, including older runs."""
    infos = saved.get("infos") or {}
    config = {**(fallback or {}), **(infos.get("rig") or {})}
    config.update({k: v for k, v in infos.items()
                   if k in ("no_reference", "heightmap_source", "camera_profile", "camera_every", "progress_clock")})
    flag = config.get("no_reference", False)
    clock = config.get("progress_clock", False)
    source = config.get("heightmap_source", "depth")
    if source not in ("depth", "rgb"):
        raise ValueError(f"Unsupported checkpoint heightmap source: {source!r}")
    return {"no_reference": flag if isinstance(flag, bool) else str(flag).lower() == "true",
            "progress_clock": clock if isinstance(clock, bool) else str(clock).lower() == "true",
            "heightmap_source": source,
            "camera_profile": config.get("camera_profile", CAMERA_PROFILE),
            "camera_every": int(config.get("camera_every", 1))}


def checkpoint_teacher_config(saved: dict, fallback: dict | None = None) -> dict:
    """Teacher-private timing provenance; legacy checkpoints retain clock mode."""
    infos = saved.get("infos") or {}
    config = {**(fallback or {}), **(infos.get("rig") or {})}
    config.update({k: v for k, v in infos.items()
                   if k in ("teacher_timing", "teacher_max_seconds", "teacher_lift_lead")})
    timing = config.get("teacher_timing") or "clock"
    if timing not in ("clock", "state"):
        raise ValueError(f"Unsupported teacher timing: {timing!r}")
    result = {"teacher_timing": timing, "teacher_max_seconds": float(config.get("teacher_max_seconds", 120.0))}
    if config.get("teacher_lift_lead") is not None:
        result["teacher_lift_lead"] = str(config["teacher_lift_lead"]).lower() == "true"
    return result


class VisionDistillEnv(VecEnv):
    """Rig plate env with camera observations, absolute actions and teacher labels."""

    def __init__(self, args, num_envs: int, split: str, *, evaluation: bool, seed: int, configure_starts=None):
        import twocam_rig_plate
        from twocam_vision import RigVision, write_vision_scene

        team = twocam_rig_plate.patched_plate_scene()
        from mjlab.tasks.duplo_grasp import plate_env
        from mjlab.tasks.duplo_grasp.multiview import MultiViewReferences
        from mjlab.tasks.duplo_grasp.plate_env import PlateCfg
        from mjlab.tasks.duplo_grasp.plate_physics import PlatePhysics
        from mjlab.tasks.duplo_grasp.plate_run import load_checkpoint, load_plate_actor, make_ppo

        plate_env.PLATE_CENTER, plate_env.PLATE_RADIUS = team.PLATE_CENTER, team.PLATE_RADIUS
        saved = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True)
        cfg = PlateCfg(**saved["env_cfg"])
        saved = load_checkpoint(args.teacher_checkpoint, cfg, sha256(args.references))
        if args.frame0_probability is not None:
            cfg = replace(cfg, frame0_probability=args.frame0_probability)
        self.offset_starts = bool(getattr(args, "offset_starts", False))
        if self.offset_starts:
            from twocam_recovery import configure_starts as configure_recovery_starts

            cfg = configure_recovery_starts(cfg, "train")
        if configure_starts is not None:
            cfg = configure_starts(cfg)
        self.no_reference = bool(getattr(args, "no_reference", False))
        self.heightmap_source = getattr(args, "heightmap_source", "depth")
        suffix = "_vision_rgb" if self.heightmap_source == "rgb" else "_vision"
        scene = write_vision_scene(args.scene, args.scene.with_stem(args.scene.stem + suffix),
                                   native_fixed_rgb=self.heightmap_source == "rgb")
        self.device = args.device
        refs = MultiViewReferences(args.references, split, self.device)
        self.physics = PlatePhysics(scene, num_envs, self.device)
        self.inner = twocam_rig_plate.make_rig_env()(self.physics, refs, seed, evaluation=evaluation, cfg=cfg)
        self.teacher = make_ppo(self.inner, 1)
        load_plate_actor(self.teacher, saved)
        self.num_envs, self.num_actions, self.cfg = num_envs, 6, cfg
        self.max_episode_length = self.inner.max_episode_length
        self.scale = torch.tensor(DELTA_SCALE, device=self.device)
        self.vision = RigVision(self.physics.sim, num_envs, team.PLATE_CENTER[:2], self.device, seed=seed,
                                heightmap_source=self.heightmap_source)
        self.camera_every = args.camera_every
        self.steps = 0
        self.common_step_counter = 0  # persisted by MjlabOnPolicyRunner checkpoints
        self.num_steps_per_env = 0  # set by the runner
        self.images = {"heightmap": torch.zeros(num_envs, 6, 64, 64, dtype=torch.uint8, device=self.device),
                       "wrist": torch.zeros(num_envs, 3, 48, 64, dtype=torch.uint8, device=self.device)}
        self.last_target = self.physics.qpos[:, :6].clone()
        self.hover_xy = torch.zeros(num_envs, 2, device=self.device)
        self.plan_keep = torch.ones(num_envs, device=self.device)
        self.task_time = torch.zeros(num_envs, device=self.device)
        # Robot-computable clock (twocam_progress_clock) in the sensor-only student's clock slot.
        self.progress_clock = None
        if getattr(args, "progress_clock", False):
            if not self.no_reference:
                raise ValueError("--progress-clock replaces the reference clock: use it with --no-reference")
            from twocam_progress_clock import ProgressClock

            self.progress_clock = ProgressClock(num_envs, self.device)
        # Stage 2: probability that a new episode runs without the plan (set by the schedule).
        self.plan_drop = 0.0
        self.updates = getattr(args, "updates", 0)
        self.drop_ramp = (getattr(args, "plan_drop_start", 0.0), getattr(args, "plan_drop_end", None))
        # Progress-indexed reference (0 = the teacher's clock, 4 frames per decision).
        self.window = args.progress_window
        self.prior = args.progress_prior
        self.max_lag = args.max_lag_frames
        self.teacher_timing = getattr(args, "teacher_timing", None) or "clock"
        self.teacher_lift_lead = bool(getattr(args, "teacher_lift_lead", False) or
                                      (getattr(args, "objective_version", None) or 1) >= 2)
        self.teacher_max_seconds = float(getattr(args, "teacher_max_seconds", 120.0))
        self.progress = None
        if self.teacher_timing == "state":
            from twocam_teacher_progress import StateTeacherProgress

            if self.teacher_max_seconds <= 0:
                raise ValueError("--teacher-max-seconds must be positive")
            self.progress = StateTeacherProgress(self.inner, dwell_decisions=cfg.hold_dwell_decisions)
            self.inner.reference_progress = self.progress
            if self.teacher_lift_lead:
                self.inner.reference_control_start = self.progress.pickup_control_start
            self.inner.physical_time_limit_decisions = max(1, int(self.teacher_max_seconds / 0.08))
            self.max_episode_length = self.inner.physical_time_limit_decisions
            self.inner.max_episode_length = self.max_episode_length
        self.lag = torch.zeros(num_envs, device=self.device)
        self.advance = torch.full((num_envs,), 4.0, device=self.device)
        phase_names = list(self.inner.refs.phase_names)
        self.view_phases = torch.tensor([i for i, n in enumerate(phase_names) if n.startswith("view_")],
                                        device=self.device)
        self.view_run = torch.zeros(num_envs, len(self.view_phases), device=self.device)
        self.view_held = torch.zeros(num_envs, len(self.view_phases), dtype=torch.bool, device=self.device)
        self._new_episodes(torch.arange(num_envs, device=self.device))
        self._cameras()
        self._label()

    def reset_cases(self, cases: torch.Tensor, seed: int, *, camera_seed: int | None = None) -> None:
        """Deterministic held-out starts, identical for every controller (plate_run eval)."""
        self.inner.reset_cases(cases, seed)
        self.vision.gen.manual_seed(seed if camera_seed is None else camera_seed)
        self.steps = 0
        self._new_episodes(torch.arange(self.num_envs, device=self.device))
        self._cameras()
        self._label()

    @property
    def unwrapped(self):
        return self

    @property
    def episode_length_buf(self):
        return self.inner.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.inner.episode_length_buf = value

    # ------------------------------------------------------------ observations
    def _new_episodes(self, ids: torch.Tensor) -> None:
        if len(ids) == 0:
            return
        env = self.inner
        self.vision.resample(ids)
        if self.heightmap_source == "rgb":
            self.vision.set_layout_colors(ids, [env.layout_colors[i] for i in ids.tolist()])
        self.last_target[ids] = self.physics.qpos[ids, :6]
        if self.no_reference:
            # No reference-derived handoff position, start frame, phase or elapsed
            # reference time enters the student, including on the very first reset.
            self.plan_drop = 1.0
            self.plan_keep[ids] = 0
            self.task_time[ids] = 0
            self.hover_xy[ids] = 0
            if self.progress_clock is not None:
                # The robot starts timing when control is handed to the policy.
                # This also holds when a training episode resets to a later pose.
                self.progress_clock.reset(ids)
        elif self.drop_ramp[1] is not None and not env.evaluation:
            start, end = self.drop_ramp
            progress = self.common_step_counter / max(1, self.num_steps_per_env) / max(1, self.updates)
            self.plan_drop = min(1.0, max(0.0, (progress - start) / max(end - start, 1e-6)))
        if not self.no_reference:
            drop = self.vision._rand(len(ids)) < self.plan_drop
            self.plan_keep[ids] = (~drop).float()
            # Legacy task clock includes the reference's mid-clip starting offset.
            self.task_time[ids] = env.start_frame[ids].float() * 0.02
            noise = 0.002 * self.vision._randn(len(ids), 2)
            self.hover_xy[ids] = env.refs.tip_midpoint[env.clip[ids], 0, :2] + noise
        self.lag[ids] = 0
        self.advance[ids] = 4
        if getattr(self, "progress", None) is not None:
            self.progress.reset(env, ids)
        self.view_run[ids] = 0
        self.view_held[ids] = False
        self.images["heightmap"][ids] = 0  # no frame yet: all cells unobserved
        self.images["wrist"][ids] = 0

    def _cameras(self) -> None:
        self.vision.render()
        heights = self.vision.observe_map()
        if self.no_reference:
            self.images["heightmap"] = (heights if self.heightmap_source == "rgb" else torch.cat((
                heights, heights.new_zeros(self.num_envs, 2, *heights.shape[-2:])), 1))
        else:
            env = self.inner
            plan_xy = env.refs.qpos[env.clip, env.frame, 6:8]
            self.images["heightmap"] = torch.cat((
                heights[:, :4],
                self.vision.blob(self.hover_xy)[:, None],
                self.vision.blob(plan_xy, self.plan_keep)[:, None],
            ), 1)
        self.images["wrist"] = self.vision.wrist()

    def _label(self) -> None:
        """Teacher's absolute target for the current state (and its exact chunk)."""
        from mjlab.tasks.duplo_grasp.plate_run import teacher_action

        env = self.inner
        with torch.inference_mode():
            residual = teacher_action(self.teacher, env, env.get_observations())
            chunk = env.controls_for_actions(residual)
            anchored = env._anchor(residual).clamp(-1, 1)
            slew = env.settings.residual_slew
            applied = env.applied + (anchored - env.applied).clamp(-slew, slew) * ~env.finished[:, None]
        q = self.physics.qpos[:, :6]
        self._label_chunk = chunk.clone()
        self._label_applied = applied.clone()
        self._label_delta = ((chunk[:, -1] - q) / self.scale).clamp(-ACTION_CLIP, ACTION_CLIP)

    def plan_features(self) -> torch.Tensor:
        if self.no_reference:
            return self.scale.new_zeros(self.num_envs, PLAN_DIM)
        env = self.inner
        refs, clip, frame = env.refs, env.clip, env.frame
        terminal = refs.terminal[clip]
        ref = refs.qpos[clip, frame]
        ahead = refs.qpos[clip, torch.minimum(frame + 4, terminal), :6]
        future = refs.qpos[clip, torch.minimum(frame + 12, terminal), :6]
        q = self.physics.qpos[:, :6]
        plate = torch.as_tensor(env.plate_center, device=self.device, dtype=torch.float32)
        features = torch.cat((
            ref[:, :6],
            (ahead - q) / self.scale,
            (future - ref[:, :6]) * 3,
            refs.phase_features[refs.phase[clip, frame]].float(),
            (frame / terminal)[:, None],
            refs.contacts[clip, frame].float(),
            (ref[:, 6:9] - torch.cat((plate[:2], plate.new_zeros(1)))) * 10,
            ref[:, 9:13],
        ), -1)
        return torch.cat((features * self.plan_keep[:, None], self.plan_keep[:, None]), -1)

    CLOCK_CENTERS_S = torch.arange(0.0, 32.01, 0.5)
    CLOCK_SIGMA_S = 0.3

    def clock_features(self) -> torch.Tensor:
        """Task clock (no planner needed): Gaussian bumps every 0.5 s over 0-32 s, plus t / 30.

        The teacher's reference runs on this clock and every clip has the same phase
        durations (hover 0.42 s, top view 0.50 s, approach 1.2 s, ...), so a policy
        without a plan needs it to know when a hold is over; while it stands still
        nothing else in its inputs changes.
        """
        if self.progress_clock is not None:
            return self.progress_clock.features()
        if self.no_reference:
            return self.scale.new_zeros(self.num_envs, len(self.CLOCK_CENTERS_S) + 1)
        t = self.task_time[:, None]
        centers = self.CLOCK_CENTERS_S.to(self.device)[None]
        return torch.cat((torch.exp(-0.5 * ((t - centers) / self.CLOCK_SIGMA_S).square()), t / 30), -1)

    def get_observations(self) -> TensorDict:
        q, qd = self.physics.qpos[:, :6], self.physics.qvel[:, :6]
        proprio = torch.cat((q, qd * 0.3, (self.last_target - q) / self.scale), -1)
        return TensorDict({
            "proprio": proprio,
            "clock": self.clock_features(),
            "plan": self.plan_features(),
            "heightmap": self.images["heightmap"].clone(),
            "wrist": self.images["wrist"].clone(),
            "teacher": self._label_delta.clone(),
        }, batch_size=[self.num_envs])

    # ------------------------------------------------------------------ step
    def step(self, actions: torch.Tensor):
        actions = actions.to(self.device)
        return self._step(actions, (actions == self._label_delta).all(-1))

    def _step(self, actions: torch.Tensor, teacher_exec: torch.Tensor | None):
        env = self.inner
        q = self.physics.qpos[:, :6]
        target = q + actions.clamp(-ACTION_CLIP, ACTION_CLIP) * self.scale
        alpha = torch.arange(1, 17, device=self.device, dtype=torch.float32)[None, :, None] / 16
        student = self.last_target[:, None] + alpha * (target - self.last_target)[:, None]
        command = student if teacher_exec is None else torch.where(teacher_exec[:, None, None], self._label_chunk, student)
        chunk = self.physics.bound_controls(command)
        # Keep the teacher's residual memory equal to the command actually sent.
        terminal = env.refs.terminal[env.clip]
        nominal_end = env.refs.controls[env.clip, torch.minimum(env.frame + 3, terminal - 1), -1]
        if self.progress is not None:
            command_start = getattr(env, "reference_control_start", None)
            start = env.frame if command_start is None else command_start(env)
            source = torch.minimum(start + 3, self.progress.control_limit(env))
            nominal_end = env.refs.controls[env.clip, torch.minimum(source, terminal - 1), -1]
        implied = ((chunk[:, -1] - nominal_end) / env.limits).clamp(-1, 1)
        implied = torch.where(env.finished[:, None], env.applied, implied)
        residual = implied if teacher_exec is None else torch.where(teacher_exec[:, None], self._label_applied, implied)
        if teacher_exec is None:
            teacher_exec = torch.zeros_like(env.finished)
        live = ~env.finished
        _, reward, done, extras = env.step_controls(chunk, applied_residual=residual)
        self.last_target = chunk[:, -1].clone()
        self.task_time += 0.08
        if self.progress_clock is not None:
            self.progress_clock.update(self.physics.qvel)  # ended episodes are reset just below
        # Train mode resets done worlds inside the step: their frame and state are the next episode's.
        self._track_views(extras["task_metrics"], live if env.evaluation else live & ~done)
        extras["views_held"] = self.view_held.clone()
        kept = self.plan_keep > 0.5  # this step's episodes, before resets resample the mask
        ended = done.nonzero().flatten() if not env.evaluation else done.new_zeros(0, dtype=torch.long)
        self._new_episodes(ended)
        if self.progress is not None:
            self.advance.copy_(self.progress.advance)
        elif self.window:
            self._reanchor(~done & ~env.finished)
        self.steps += 1
        self.common_step_counter += 1
        if self.steps % self.camera_every == 0:
            self._cameras()
        self._label()
        extras["teacher_executed"] = teacher_exec
        extras["log"] = self._episode_log(extras["task_metrics"], done, teacher_exec, kept)
        extras["log"]["Rig/plan_kept_envs"] = self.plan_keep.mean()
        extras["log"]["Rig/plan_drop_probability"] = torch.tensor(self.plan_drop)
        if self.progress is not None:
            extras["log"]["Rig/frames_per_decision"] = self.advance.float().mean()
            extras["log"]["Rig/truncated_envs"] = extras["task_metrics"]["truncated"].float().mean()
        elif self.window:
            extras["log"]["Rig/frames_per_decision"] = self.advance.mean()
            extras["log"]["Rig/lag_frames"] = self.lag.mean()
        # Distillation ignores this reward. PPO uses the physical rig reward.
        return self.get_observations(), reward, done, extras

    def _track_views(self, metrics: dict, live: torch.Tensor) -> None:
        """Inspection views actually achieved: >= 3 decisions (0.24 s) still at the view pose.

        ``PlateEnv``'s hold check (brick within 2.5 cm / 0.4 rad of the reference
        pose, < 4 cm/s, < 0.5 rad/s, gripped as the reference expects: bilateral in
        the held views, not gripped in ``view_top_prepick``) plus a still arm
        (every joint but the jaw < 0.5 rad/s), while the reference is in that
        ``view_*`` hold. With a progress-indexed reference this is what stops a run
        from completing by skipping views.
        """
        env = self.inner
        phase = env.refs.phase[env.clip, env.frame]
        velocity = self.physics.qvel[:, 6:12]
        # PlateEnv's expected_held is true in every view_* phase; the reference contacts are not.
        expected = env.refs.contacts[env.clip, env.frame]
        grip_ok = torch.where(expected[:, :2].all(-1) & ~expected[:, 2], metrics["held"], ~metrics["held"])
        still = self.physics.qvel[:, :5].abs().amax(-1) < 0.5
        good = (grip_ok & still & (metrics["position_error_m"] < 0.025) & (metrics["rotation_error_rad"] < 0.40)
                & (velocity[:, :3].norm(dim=-1) < 0.04) & (velocity[:, 3:].norm(dim=-1) < 0.5) & live)
        here = phase[:, None] == self.view_phases[None]
        self.view_run = torch.where(here & good[:, None], self.view_run + 1, torch.zeros_like(self.view_run))
        self.view_held |= self.view_run >= 3

    def _reanchor(self, rows: torch.Tensor) -> None:
        """Progress-indexed reference: move the frame to the nearby reference state the robot is at.

        Candidates are the clock's next frame +- ``window`` (so 0..2x the reference
        speed per decision), scored by the measured joints' squared distance to the
        reference joints in action units plus ``prior * |offset| / 4``. The linear
        prior is a deadband: the teacher's sub-frame tracking lag (a quadratic prior
        slowed its clock to 3.55 frames/decision) does not move the frame, while lags
        of >= 2 frames at the reference's median speed do. In holds the reference
        does not move, so the clock runs at its normal rate and hold durations stay.
        Lagging stops after ``max_lag`` frames per episode, then the clock runs on.
        """
        env = self.inner
        frame, terminal = env.frame, env.refs.terminal[env.clip]
        offsets = torch.arange(-self.window, self.window + 1, device=self.device)
        candidates = torch.minimum((frame[:, None] + offsets).clamp_min(0), terminal[:, None])
        candidates = torch.maximum(candidates, env.start_frame[:, None])
        reference = env.refs.qpos[env.clip[:, None], candidates, :6]
        cost = ((self.physics.qpos[:, None, :6] - reference) / self.scale).square().sum(-1)
        cost = cost + self.prior * offsets.float().abs() / 4
        exhausted = (self.lag >= self.max_lag)[:, None] & (offsets < 0)[None]
        cost = cost.masked_fill(exhausted, float("inf"))
        chosen = candidates.gather(1, cost.argmin(-1, keepdim=True)).squeeze(1)
        chosen = torch.where(rows, chosen, frame)
        shift = (chosen - frame).float()
        self.lag = self.lag - shift * rows
        self.advance = torch.where(rows, 4 + shift, self.advance)
        env.frame.copy_(chosen)

    @staticmethod
    def _episode_log(metrics: dict, done: torch.Tensor, teacher_exec: torch.Tensor, kept: torch.Tensor) -> dict:
        """Per-step values for rsl_rl's Logger, which averages each key over the rollout.

        Episode outcomes are only listed for episodes that ended this step, so a
        key's mean is the rate over the update's ended episodes of that driver.
        ``kept``: the plan mask of this step's episodes (before resets).
        """
        log = {}
        for name, mask in (("teacher_exec", teacher_exec), ("student_exec", ~teacher_exec)):
            ended = done & mask
            if bool(ended.any()):
                log[f"Rig/complete_rate_{name}"] = metrics["complete"][ended].float()
                log[f"Rig/failure_rate_{name}"] = metrics["failure"][ended].float()
            if bool(mask.any()):
                log[f"Rig/position_error_m_{name}"] = metrics["position_error_m"][mask].float()
                log[f"Rig/wrong_grip_{name}"] = metrics["wrong_grip"][mask].float()
        no_plan = ~teacher_exec & ~kept
        if bool((done & no_plan).any()):
            log["Rig/complete_rate_student_exec_noplan"] = metrics["complete"][done & no_plan].float()
        if bool(no_plan.any()):
            log["Rig/position_error_m_student_exec_noplan"] = metrics["position_error_m"][no_plan].float()
        log["Rig/student_exec_envs"] = (~teacher_exec).float().mean()
        return log


class LabelTeacher(nn.Module):
    """Identity teacher: the env already computed the teacher's absolute label."""

    is_recurrent = False

    def forward(self, obs, *args, **kwargs):
        return obs["teacher"]

    def reset(self, dones=None, hidden_state=None):
        pass

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones=None):
        pass


class VisionStudent(nn.Module):
    """Heightmap CNN + wrist CNN + proprio/plan MLP -> GRU -> joint-target step.

    Built on rsl_rl's ``RNN`` so the same network can later be the PPO actor
    (batched trajectories with masks); stage 3 adds a Gaussian head.
    """

    is_recurrent = True

    def __init__(self, obs: TensorDict, hidden: int = 256, *, no_reference: bool = False,
                 heightmap_source: str = "depth", progress_clock: bool = False):
        super().__init__()
        self.no_reference, self.heightmap_source = no_reference, heightmap_source
        # Sensor-only students read the clock slot only when it holds the robot-computable clock.
        self.progress_clock = progress_clock
        self.proprio_dim = obs["proprio"].shape[-1]
        self.plan_dim = obs["plan"].shape[-1]
        self.vec_dim = self.proprio_dim + self.plan_dim
        self.clock_dim = obs["clock"].shape[-1] if "clock" in obs.keys() else 0
        self.normalizer = EmpiricalNormalization(self.vec_dim)
        grid = obs["heightmap"].shape[-1]
        lin = torch.linspace(-1, 1, grid)
        self.register_buffer("coords", torch.stack(torch.meshgrid(lin, lin, indexing="ij"))[None])
        channels = obs["heightmap"].shape[1] + 2
        self.height_cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 5, 2, 2), nn.ELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ELU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ELU(),
            nn.Flatten(), nn.Linear(64 * (grid // 8) ** 2, 256), nn.ELU())
        wh, ww = obs["wrist"].shape[-2:]
        self.wrist_cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2), nn.ELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ELU(), nn.Flatten(), nn.Linear(32 * (wh // 8) * (ww // 8), 128), nn.ELU())
        # Clock features enter raw (already in [0, 1]), after the normalized vector.
        self.vec_mlp = nn.Sequential(nn.Linear(self.vec_dim + self.clock_dim, 128), nn.ELU())
        self.rnn = RNN(256 + 128 + 128, hidden, 1, "gru")
        self.head = nn.Sequential(nn.Linear(hidden, 256), nn.ELU(), nn.Linear(256, 6))
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1].weight.data.mul_(0.1)

    def _vector(self, obs):
        proprio = obs["proprio"]
        plan = (proprio.new_zeros(*proprio.shape[:-1], self.plan_dim) if self.no_reference else obs["plan"])
        return torch.cat((proprio, plan), -1)

    def encode(self, obs) -> torch.Tensor:
        heightmap, wrist, vector = obs["heightmap"], obs["wrist"], self._vector(obs)
        lead = vector.shape[:-1]
        hm = heightmap.reshape(-1, *heightmap.shape[-3:]).float() / 255
        if self.no_reference and self.heightmap_source == "depth":
            hm = torch.cat((hm[:, :4], hm.new_zeros(len(hm), hm.shape[1] - 4, *hm.shape[-2:])), 1)
        hm = torch.cat((hm, self.coords.expand(len(hm), -1, -1, -1)), 1)
        wr = wrist.reshape(-1, *wrist.shape[-3:]).float() / 255
        vector = vector.reshape(-1, self.vec_dim)
        # Mask the plan after normalization: a dropped plan is exactly 0 (its running
        # mean), and the keep flag enters as keep - 1, which is what stage 1 (always
        # kept, flag variance 0) fed this column, so kept-plan outputs are unchanged.
        keep = vector[:, -1:]
        vec = self.normalizer(vector)
        vec = torch.cat((vec[:, :self.proprio_dim], vec[:, self.proprio_dim:-1] * keep, keep - 1), -1)
        if self.clock_dim:
            clock = (vec.new_zeros(len(vec), self.clock_dim) if self.no_reference and not self.progress_clock
                     else obs["clock"].reshape(-1, self.clock_dim))
            vec = torch.cat((vec, clock), -1)
        x = torch.cat((self.height_cnn(hm), self.wrist_cnn(wr), self.vec_mlp(vec)), -1)
        return x.reshape(*lead, -1)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        out = self.rnn(self.encode(obs), masks, hidden_state)
        if masks is None:
            out = out.squeeze(0)
        return self.head(out)

    def reset(self, dones=None, hidden_state=None):
        self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self):
        return self.rnn.hidden_state

    def detach_hidden_state(self, dones=None):
        self.rnn.detach_hidden_state(dones)

    def update_normalization(self, obs):
        if self.training:
            vector = self._vector(obs)
            if self.no_reference:
                self.normalizer.update(vector)
                return
            kept = vector[:, -1] > 0.5  # dropped plans (zeros) would skew the plan statistics
            if bool(kept.any()):
                self.normalizer.update(vector[kept])

    @property
    def output_std(self):
        return torch.zeros(6)

    def load_weights(self, state: dict, *, strict: bool = True):
        """Load a checkpoint; inputs it lacks (a stage-1 net has no clock) get zero weights."""
        key = "vec_mlp.0.weight"
        own = self.state_dict()[key]
        if key in state and state[key].shape[1] < own.shape[1]:
            state = dict(state)
            weights = state[key]
            state[key] = torch.cat((weights, weights.new_zeros(own.shape[0], own.shape[1] - weights.shape[1])), 1)
        return self.load_state_dict(state, strict=strict)


class RigMixedPolicyDistillation(MixedPolicyDistillation):
    """``MixedPolicyDistillation`` built by rsl_rl's runner for the rig student.

    ``construct_algorithm`` pre-allocates the ``execute_teacher_mask`` storage key
    (as the vis-distil ``DistillationRunner`` does). The schedule's iteration
    advances in ``update`` because ``MjlabDistillationRunner.learn`` does not set it.
    """

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> RigMixedPolicyDistillation:
        alg_cfg = {k: v for k, v in cfg["algorithm"].items() if k not in ("class_name", "rnd_cfg", "symmetry_cfg")}
        mixed = MixedPolicyCollectionCfg(**alg_cfg.pop("mixed_policy_collection"))
        max_iterations = alg_cfg.pop("max_iterations")
        student = VisionStudent(obs, **cfg["student"]).to(device)
        print(f"Student Model: {student}")
        storage_obs = obs.clone()
        storage_obs["execute_teacher_mask"] = torch.zeros(env.num_envs, 1, device=device)
        storage = RolloutStorage("distillation", env.num_envs, cfg["num_steps_per_env"], storage_obs,
                                 [env.num_actions], device)
        alg = RigMixedPolicyDistillation(student, LabelTeacher(), storage, num_envs=env.num_envs,
                                         mixed_policy_collection=mixed, device=device,
                                         multi_gpu_cfg=cfg.get("multi_gpu"), **alg_cfg)
        alg.max_iterations = max_iterations
        alg.teacher_loaded = True  # the teacher is the frozen PPO actor inside the env
        return alg

    def update(self) -> dict[str, float]:
        losses = super().update()
        self.current_iteration += 1
        return losses


class RigWandbLogWriter(WandbLogWriter):
    """rsl_rl's W&B writer with the team's entity and group; refuses projects outside that entity."""

    def __init__(self, log_dir: str, project_name: str, entity: str, group: str | None = None) -> None:
        import wandb

        query = "query($e:String!,$p:String!){project(entityName:$e,name:$p){entityName}}"
        remote = wandb.Api(timeout=12)._service_api.execute_graphql(query, {"e": entity, "p": project_name})
        if (remote.get("project") or {}).get("entityName") != entity:
            raise RuntimeError(f"W&B logging requires the existing {entity}/{project_name} project")
        # WandbLogWriter.__init__ passes Settings(start_method=...), which wandb>=0.2x
        # rejects; set up its SummaryWriter base and the run here instead.
        SummaryWriter.__init__(self, log_dir, flush_secs=10)
        wandb.init(project=project_name, entity=entity, group=group, job_type="vision_student",
                   name=os.path.basename(os.path.normpath(log_dir)), dir=log_dir, config={"log_dir": log_dir})
        self.logged_videos: set[str] = set()
        (Path(log_dir) / "wandb_run.json").write_text(json.dumps(
            {"entity": entity, "project": project_name, "group": group, "run_id": wandb.run.id, "url": wandb.run.url},
            indent=1))
        print(f"W&B run: {wandb.run.url}", flush=True)

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False) -> None:
        # rsl_rl's Logger skips its seconds-indexed "Train/*/time" scalars only for a
        # writer named exactly "WandbLogWriter". Sent to W&B, their step (elapsed
        # seconds) runs ahead of the iteration and W&B drops every later scalar.
        if tag.endswith("/time"):
            SummaryWriter.add_scalar(self, tag, scalar_value, global_step=global_step, walltime=walltime,
                                     new_style=new_style)
            return
        super().add_scalar(tag, scalar_value, global_step, walltime, new_style)


def rollout(env: VisionDistillEnv, student: VisionStudent | None, seed: int, keep_plan: bool = True) -> dict:
    """One held-out episode per env from paired deterministic starts (plate_run eval).

    ``keep_plan=False`` is the deployment condition: no plan input (stage 2).
    ``views_held``: inspection holds actually achieved (``_track_views``), of the 6.
    """
    env.plan_drop = 1.0 if env.no_reference or not keep_plan else 0.0
    env.reset_cases(torch.arange(env.num_envs, device=env.device), seed)
    obs = env.get_observations()
    if student is not None:
        student.reset()
    success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    truncations = torch.zeros_like(success)
    error = torch.zeros(env.num_envs, device=env.device)
    steps = torch.zeros(env.num_envs, device=env.device)
    views = torch.zeros(env.num_envs, len(env.view_phases), dtype=torch.bool, device=env.device)
    decisions = 0
    for _ in range(int(env.max_episode_length) + 2 + (env.max_lag // 4 if env.window and env.progress is None else 0)):
        actions = obs["teacher"] if student is None else student(obs)
        live = ~env.inner.finished
        obs, _, _, extras = env.step(actions)
        metrics = extras["task_metrics"]
        success |= metrics["complete"]
        truncations |= metrics.get("truncated", torch.zeros_like(success))
        views |= extras["views_held"]
        error += metrics["position_error_m"] * live
        steps += live
        decisions += 1
        if bool(env.inner.finished.all()):
            break
    blocked = env.inner.initially_blocked
    all_views = views.all(-1)
    return {"cases": env.num_envs, "endpoints": int(success.sum()), "rate": float(success.float().mean()),
            "blocked_rate": float(success[blocked].float().mean()) if bool(blocked.any()) else None,
            "mean_position_error_m": float((error / steps.clamp_min(1)).mean()),
            "views_held_mean": float(views.float().sum(-1).mean()),
            "all_views_rate": float(all_views.float().mean()),
            "complete_and_all_views_rate": float((success & all_views).float().mean()),
            "mean_episode_s": float(steps.mean() * 0.08), "decisions": decisions,
            "truncations": int(truncations.sum()),
            "per_case": success.int().tolist(), "per_case_views": views.sum(-1).int().tolist()}


class HeldOutEval:
    """Student (and once the teacher) on held-out clips, inside the training process."""

    def __init__(self, args, num_envs: int, output: Path):
        self.args, self.num_envs, self.output = args, num_envs, output
        self.env: VisionDistillEnv | None = None

    @torch.inference_mode()
    def __call__(self, policy: nn.Module, it: int, include_teacher: bool) -> dict[str, float]:
        if self.env is None:
            self.env = VisionDistillEnv(self.args, self.num_envs, "eval", evaluation=True, seed=self.args.seed)
        started = time.time()
        results = {}
        if include_teacher:
            results["teacher"] = rollout(self.env, None, self.args.seed)
        student = VisionStudent(self.env.get_observations(), hidden=self.args.hidden,
                                no_reference=self.env.no_reference,
                                heightmap_source=self.env.heightmap_source,
                                progress_clock=self.env.progress_clock is not None).to(self.args.device)
        student.load_state_dict(policy.state_dict())
        student.eval()
        stage2 = self.args.plan_drop_end is not None and not self.env.no_reference
        # Stage 2 scores the student without a plan ("student"); the with-plan
        # student is the stage-1 reference, evaluated with the teacher at the start.
        if not stage2 or include_teacher:
            results["student_plan" if stage2 else "student"] = rollout(self.env, student, self.args.seed)
        if stage2:
            results["student"] = rollout(self.env, student, self.args.seed, keep_plan=False)
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / f"eval_{it:05d}.json").write_text(json.dumps(results, indent=1))
        scalars = {"Eval/seconds": time.time() - started}
        for name, result in results.items():
            scalars[f"Eval/{name}_endpoint_rate"] = result["rate"]
            scalars[f"Eval/{name}_mean_position_error_m"] = result["mean_position_error_m"]
            scalars[f"Eval/{name}_views_held_mean"] = result["views_held_mean"]
            scalars[f"Eval/{name}_complete_and_all_views_rate"] = result["complete_and_all_views_rate"]
            scalars[f"Eval/{name}_episode_s"] = result["mean_episode_s"]
            if result["blocked_rate"] is not None:
                scalars[f"Eval/{name}_blocked_endpoint_rate"] = result["blocked_rate"]
        print(f"held-out eval @ {it}: " + ", ".join(f"{k}={v:.4f}" for k, v in scalars.items()), flush=True)
        return scalars


def make_runner(env: VisionDistillEnv, train_cfg: dict, log_dir: Path, device: str, held_out: HeldOutEval | None,
                eval_every: int):
    from mjlab.rl.distillation_runner import MjlabDistillationRunner

    class RigDistillationRunner(MjlabDistillationRunner):
        """mjlab's distillation runner plus held-out evals logged into the same run."""

        def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
            self.final_it = self.current_learning_iteration + num_learning_iterations - 1
            self.evaluated: set[int] = set()
            super().learn(num_learning_iterations, init_at_random_ep_len)

        def save(self, path: str, infos=None) -> None:
            super().save(path, {**(infos or {}), "camera_profile": CAMERA_PROFILE, "camera_every": env.camera_every,
                                "heightmap_source": env.heightmap_source, "no_reference": env.no_reference,
                                "teacher_timing": env.teacher_timing, "offset_starts": env.offset_starts,
                                "teacher_max_seconds": env.teacher_max_seconds, "teacher_lift_lead": env.teacher_lift_lead,
                                "progress_clock": env.progress_clock is not None})
            it = self.current_learning_iteration
            if held_out is None or self.logger.writer is None or it in self.evaluated:
                return
            if it % eval_every and it != self.final_it:
                return
            self.evaluated.add(it)
            for key, value in held_out(self.alg.get_policy(), it, include_teacher=it == 0).items():
                self.logger.writer.add_scalar(key, value, it)

    return RigDistillationRunner(env, train_cfg, str(log_dir), device)


def train(args) -> None:
    state_student = args.no_reference and args.teacher_timing == "state"
    if args.teacher_lift_lead is None:
        args.teacher_lift_lead = state_student
    if args.p_end is None:
        # Long stalled student episodes can otherwise displace every expert rollout.
        args.p_end = min(args.p_start, 0.2) if state_student else 0.0
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    env = VisionDistillEnv(args, args.num_envs, "train", evaluation=False, seed=args.seed)
    if args.logger == "wandb":
        logger = {"class_name": "twocam_distill:RigWandbLogWriter", "project_name": args.wandb_project,
                  "entity": args.wandb_entity, "group": args.wandb_group}
    else:
        logger = "tensorboard"
    train_cfg = {
        "num_steps_per_env": args.steps,
        "save_interval": args.save_every,
        "check_for_nan": True,
        "upload_model": args.upload_model,
        "logger": logger,
        "run_name": args.output.name,
        "experiment_name": "twocam_vision_student",
        "obs_groups": {"student": ["proprio", "clock", "plan", "heightmap", "wrist"], "teacher": ["teacher"]},
        "algorithm": {
            "class_name": "twocam_distill:RigMixedPolicyDistillation",
            "max_iterations": args.updates,
            "mixed_policy_collection": {"enabled": True, "p_start": args.p_start, "p_end": args.p_end,
                                        "progress_end": args.ramp, "resample_mode": "episode"},
            "loss_type": "mse",
            "num_learning_epochs": args.epochs,
            "gradient_length": args.gradient_length,
            "learning_rate": args.lr,
            "max_grad_norm": 1.0,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
        "student": {"hidden": args.hidden, "no_reference": env.no_reference,
                    "heightmap_source": env.heightmap_source, "progress_clock": env.progress_clock is not None},
        "teacher": {},
        "rig": {**{k: str(v) for k, v in vars(args).items()}, "camera_profile": CAMERA_PROFILE,
                "heightmap_source": env.heightmap_source, "no_reference": env.no_reference,
                "teacher_timing": env.teacher_timing, "teacher_max_seconds": env.teacher_max_seconds},
        "delta_scale": list(DELTA_SCALE),
    }
    held_out = HeldOutEval(args, args.eval_envs, args.output / "eval") if args.eval_envs else None
    runner = make_runner(env, train_cfg, args.output, args.device, held_out, args.eval_every)
    if args.init_student is not None:
        # Weights only (stage 1 -> 2): fresh optimizer, schedules and iteration count.
        saved = torch.load(args.init_student, map_location=args.device, weights_only=False)
        policy = runner.alg.get_policy()
        policy.load_weights(saved["student_state_dict"])
        if env.progress_clock is not None and not checkpoint_observation_config(saved)["progress_clock"]:
            # Those clock weights belong to another clock (or saw only zeros): start the new inputs at 0.
            with torch.no_grad():
                policy.vec_mlp[0].weight[:, policy.vec_dim:].zero_()
            print("progress clock: clock input weights zeroed", flush=True)
        print(f"student initialised from {args.init_student}", flush=True)
    runner.learn(args.updates)


def evaluate(args) -> None:
    """Paired held-out evaluation of a saved student (model_*.pt) and/or the teacher."""
    args.output.mkdir(parents=True, exist_ok=True)
    saved = None
    if "student" in args.controllers:
        saved = torch.load(args.student_checkpoint, map_location=args.device, weights_only=False)
        contract = checkpoint_observation_config(saved, vars(args))
        args.no_reference = args.no_reference or contract["no_reference"]
        args.heightmap_source = contract["heightmap_source"]
        args.progress_clock = args.progress_clock or contract["progress_clock"]
        args.camera_every = contract["camera_every"]
        timing = checkpoint_teacher_config(saved, vars(args))
        args.teacher_timing = timing["teacher_timing"]
        args.teacher_max_seconds = timing["teacher_max_seconds"]
        args.teacher_lift_lead = timing.get("teacher_lift_lead", False)
        if args.offset_starts is None:
            args.offset_starts = bool((saved.get("infos") or {}).get("offset_starts", False))
    env = VisionDistillEnv(args, args.num_envs, "eval", evaluation=True, seed=args.seed)
    results = {}
    with torch.inference_mode():
        for controller in args.controllers:
            student = None
            name = controller
            if controller == "student":
                student = VisionStudent(env.get_observations(), hidden=args.hidden, no_reference=env.no_reference,
                                        heightmap_source=env.heightmap_source,
                                        progress_clock=env.progress_clock is not None).to(args.device)
                student.load_weights(saved["student_state_dict"])
                student.eval()
                name = "student_no_reference" if env.no_reference else "student" if args.keep_plan else "student_noplan"
            results[name] = rollout(env, student, args.seed, keep_plan=args.keep_plan or student is None)
            print(name, {k: v for k, v in results[name].items() if not k.startswith("per_case")}, flush=True)
    (args.output / "evaluation.json").write_text(json.dumps(results, indent=1))


def main() -> None:
    # Let rsl_rl resolve "twocam_distill:..." class names to this module when run as a script.
    sys.modules.setdefault("twocam_distill", sys.modules[__name__])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("train", "eval"):
        p = sub.add_parser(mode)
        p.add_argument("--scene", type=Path, default=RIG / "plate_scene.xml")
        p.add_argument("--references", type=Path, default=RIG / "bank/references.npz")
        p.add_argument("--teacher-checkpoint", type=Path, default=DEFAULT_TEACHER)
        p.add_argument("--output", type=Path, required=True, help="Run directory (train: also the W&B run name)")
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--camera-every", type=int, default=1, help="Refresh observations every N policy decisions")
        p.add_argument("--heightmap-source", choices=("depth", "rgb"), default="depth",
                       help="Fixed-camera sensor source (default: depth); saved student evals recover their source")
        p.add_argument("--no-reference", action="store_true",
                       help="Sensor-only actor from every episode start: zero plan, reference clock and hover cues")
        p.add_argument("--progress-clock", action="store_true",
                       help="With --no-reference: fill the clock slot with the robot-computable stillness/holds/"
                            "elapsed clock (twocam_progress_clock); saved student evals recover it")
        p.add_argument("--hidden", type=int, default=256)
        p.add_argument("--frame0-probability", type=float)
        p.add_argument("--offset-starts", action=argparse.BooleanOptionalAction, default=None,
                       help="Physically perturb the initial gripper hover by up to 8 mm per lateral axis and 18 mm vertically")
        p.add_argument("--seed", type=int, default=731)
        p.add_argument("--teacher-timing", choices=("clock", "state"), default=None,
                       help="Private teacher timing (default: legacy clock; saved evals recover checkpoint mode)")
        p.add_argument("--teacher-max-seconds", type=float, default=120.0,
                       help="Physical episode cap for state timing; truncates without object failure (default: 120 s)")
        p.add_argument("--teacher-lift-lead", action=argparse.BooleanOptionalAction, default=None,
                       help="Ask for the next upward target on confirmed grounded pinch during a lift")
        p.add_argument("--progress-window", type=int, default=0,
                       help="Progress-indexed reference: re-anchor the frame within +-N frames of the clock "
                            "each decision (0 = reference clock, 4 frames per decision; stage 2 uses 4)")
        p.add_argument("--progress-prior", type=float, default=0.02,
                       help="Cost per decision (4 frames) of clock offset, in squared action units (linear)")
        p.add_argument("--max-lag-frames", type=int, default=200, help="Per-episode pause budget (frames)")
    t = sub.choices["train"]
    t.add_argument("--num-envs", type=int, default=512, help="At least 384 and even (2 worlds per clip)")
    t.add_argument("--steps", type=int, default=24)
    t.add_argument("--updates", type=int, default=800)
    t.add_argument("--ramp", type=float, default=0.5, help="Fraction of updates by which no env is teacher-executed")
    t.add_argument("--p-start", type=float, default=1.0)
    t.add_argument("--p-end", type=float, help="Final expert episode fraction (state-guided sensor student 0.2)")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--gradient-length", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--save-every", type=int, default=25)
    t.add_argument("--logger", choices=("wandb", "tensorboard"), default="wandb")
    t.add_argument("--wandb-project", default="so101-duplo-inspection")
    t.add_argument("--wandb-entity", default="fsandco")
    t.add_argument("--wandb-group", default="vision-student")
    t.add_argument("--upload-model", action="store_true", help="Also upload checkpoints to W&B")
    t.add_argument("--eval-every", type=int, default=100, help="Held-out eval interval in updates")
    t.add_argument("--eval-envs", type=int, default=192, help="Held-out eval cases (0 disables)")
    t.add_argument("--init-student", type=Path, help="Start from these student weights (model_*.pt)")
    t.add_argument("--plan-drop-start", type=float, default=0.0,
                   help="Stage 2: fraction of updates at which episodes start dropping the plan")
    t.add_argument("--plan-drop-end", type=float,
                   help="Stage 2: fraction of updates by which every episode drops the plan (unset: stage 1)")
    e = sub.choices["eval"]
    e.add_argument("--student-checkpoint", type=Path)
    e.add_argument("--controllers", nargs="+", default=["teacher", "student"], choices=("teacher", "student"))
    e.add_argument("--num-envs", type=int, default=512)
    e.add_argument("--keep-plan", action="store_true", help="Student with the plan input (stage 1); default: none")
    args = parser.parse_args()
    if args.mode == "train":
        train(args)
    else:
        if "student" in args.controllers and args.student_checkpoint is None:
            parser.error("--student-checkpoint is required to evaluate the student")
        evaluate(args)


if __name__ == "__main__":
    main()
