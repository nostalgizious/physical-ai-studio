# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Post-train the mixed-policy camera student with mjlab's kickstarted PPO runner."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import os
import select
import shutil
import sys
import time
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import torch
import numpy as np
from mjlab.rl.config import RslRlDistillPpoAlgorithmCfg
from mjlab.rl.distill_ppo import DistillPPO
from mjlab.rl.distill_ppo_runner import MjlabDistillPpoRunner
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.utils import unpad_trajectories

from twocam_distill import (
    DEFAULT_TEACHER,
    DELTA_SCALE,
    RIG,
    LabelTeacher,
    VisionDistillEnv,
    VisionStudent,
    checkpoint_observation_config,
    checkpoint_teacher_config,
    sha256,
)
from twocam_recovery import RecoveryEvaluator, configure_starts, spread_case_ids

ACTOR_INPUTS = ("proprio", "plan", "heightmap", "wrist")
SENSOR_INPUTS = ("proprio", "heightmap", "wrist")
COMMIT_MANIFEST = ".ppo_commit.json"
BASELINE_CHECKPOINT = "baseline_student.pt"


def resume_contract(args, provenance):
    """Pin the objective, inputs, optimizer and held-out selection protocol."""
    ignored = {"resume", "run_owner", "after_distill_pid", "device", "output", "mode", "teacher_lift_lead"}
    return {
        "provenance": provenance,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ignored},
    }


def committed_state(output):
    path = output / COMMIT_MANIFEST
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    if state.get("version") != 1 or not isinstance(state.get("files"), dict):
        raise ValueError("Invalid PPO commit manifest")
    checkpoint = Path(state.get("checkpoint", ""))
    if (checkpoint.name != str(checkpoint) or checkpoint.suffix != ".pt"
            or not checkpoint.stem.removeprefix("model_").isdigit() or checkpoint.name not in state["files"]):
        raise ValueError("Invalid PPO committed checkpoint")
    for name, digest in state["files"].items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or not (output / rel).is_file() or sha256(output / rel) != digest:
            raise ValueError(f"PPO committed file is missing or incomplete: {name}")
    return state


def preserve_baseline(args):
    """Keep the exact original distillation checkpoint, independent of the PPO actor."""
    target = args.output / BASELINE_CHECKPOINT
    digest = sha256(args.student_checkpoint)
    if target.exists():
        if sha256(target) != digest:
            raise ValueError("The frozen distillation baseline has changed")
    else:
        temporary = target.with_suffix(".tmp")
        with args.student_checkpoint.open("rb") as source, temporary.open("wb") as dest:
            shutil.copyfileobj(source, dest)
            dest.flush()
            os.fsync(dest.fileno())
        temporary.replace(target)
    return target


def prepare_resume(args, provenance):
    """Authorize reentry before constructing simulation worlds or loading weights."""
    state = committed_state(args.output)
    previous_path = args.output / "run.json"
    existing = any(args.output.glob("model_*.pt")) or state is not None
    if not getattr(args, "resume", False):
        if existing or previous_path.exists():
            raise ValueError("Choose a fresh PPO output directory or explicitly use --resume")
        return None
    if not previous_path.is_file():
        if existing:
            raise ValueError("Cannot resume a PPO output without run.json provenance")
        return None  # A preemption before the first initialization may retry fresh.
    previous = json.loads(previous_path.read_text())
    contract = resume_contract(args, provenance)
    if state:
        expected = state["contract"]
        if state.get("owner") != getattr(args, "run_owner", None):
            raise ValueError("PPO output belongs to another run owner")
    else:
        # Explicit migration of native checkpoints written before recovery support.
        expected = previous.get("resume_contract")
        if expected is None:
            old_args = {k: v for k, v in previous["args"].items() if k in contract["args"]}
            if "objective_version" in contract["args"]:
                old_args.setdefault("objective_version", previous.get("objective_version", 1))
            expected = {"args": old_args, "provenance": {k: previous.get(k) for k in provenance}}
    if expected != contract:
        raise ValueError("PPO resume objective, inputs or training/validation settings differ from run.json")
    if previous.get("run_owner") not in (None, getattr(args, "run_owner", None)):
        raise ValueError("PPO output belongs to another run owner")
    if state:
        return args.output / state["checkpoint"] if state.get("checkpoint") else None
    paths = list(args.output.glob("model_*.pt"))
    return max(paths, key=lambda p: int(p.stem.split("_")[-1]), default=None)


def actor_inputs(obs):
    return (*ACTOR_INPUTS, "clock") if "clock" in obs.keys() else ACTOR_INPUTS


def sensor_inputs(progress_clock=False):
    return (*SENSOR_INPUTS, "clock") if progress_clock else SENSOR_INPUTS


def default_training_worlds(references, minibatches):
    """Keep one resident pair per train clip and evenly sized recurrent batches."""
    with np.load(references, allow_pickle=False) as bank:
        clips = int((bank["split"].astype(str) == "train").sum())
    if clips == 0 or minibatches < 1:
        raise ValueError("The PPO runner needs train clips and a positive minibatch count")
    multiple = math.lcm(128, minibatches)
    return multiple * ((max(384, 2 * clips) + multiple - 1) // multiple)


class StudentActor(VisionStudent):
    """The distilled mean policy plus RSL-RL's diagonal Gaussian in joint-delta units."""

    supports_padded_batches = True

    def __init__(self, obs, obs_groups, obs_set, output_dim, *, hidden, init_std,
                 no_reference=False, heightmap_source="depth", progress_clock=False):
        groups = tuple(obs_groups[obs_set])
        if progress_clock and (not no_reference or "clock" not in obs.keys()):
            raise ValueError("A progress-clock actor requires the robot clock in a reference-free environment")
        valid_inputs = (actor_inputs(obs), sensor_inputs(progress_clock)) if no_reference else (actor_inputs(obs),)
        if groups not in valid_inputs or output_dim != len(DELTA_SCALE):
            raise ValueError("Expected the two-camera student's observation and action contract")
        super().__init__(obs, hidden=hidden, no_reference=no_reference, heightmap_source=heightmap_source,
                         progress_clock=progress_clock)
        self.rollout_envs = obs.batch_size[0]
        self.distribution = GaussianDistribution(output_dim, init_std=init_std, std_type="log", std_range=(0.015, 0.25))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        mean = super().forward(obs, masks=masks, hidden_state=hidden_state)
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return mean

    def update_normalization(self, obs):
        # Freeze the distilled input transform across PPO rollouts and their minibatches.
        pass

    def get_hidden_state(self):
        state = super().get_hidden_state()
        if state is None:
            # Storage also needs the initial state when the entire rollout is one decision.
            return self.coords.new_zeros(1, self.rollout_envs, self.rnn.rnn.hidden_size)
        return state

    @property
    def output_std(self):
        return self.distribution.std

    @property
    def output_entropy(self):
        return self.distribution.entropy

    @property
    def output_distribution_params(self):
        return self.distribution.params

    def get_output_log_prob(self, actions):
        return self.distribution.log_prob(actions)

    def get_kl_divergence(self, old_params, new_params):
        return self.distribution.kl_divergence(old_params, new_params)


class AbsoluteTargetTeacher(LabelTeacher):
    """The frozen residual teacher's absolute label, aligned to the actor minibatch."""

    def __init__(self, obs, obs_groups, obs_set, output_dim):
        super().__init__()
        if tuple(obs_groups[obs_set]) != ("teacher",) or obs["teacher"].shape[-1] != output_dim:
            raise ValueError("Expected the six-dimensional absolute teacher target")

    def forward(self, obs, masks=None, **kwargs):
        label = obs["teacher"]
        return label if masks is None else unpad_trajectories(label, masks)


class RigDistillPPO(DistillPPO):
    def __init__(self, *args, refit_critic=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.refit_critic = refit_critic
        self.critic_initialization = None
        self._expect_critic_donor = False

    def load(self, loaded_dict, load_cfg, strict):
        if self._expect_critic_donor and load_cfg == {"critic": True}:
            from twocam_critic_refit import initialize_refit_critic

            self.critic_initialization = initialize_refit_critic(self._raw_critic, loaded_dict["critic_state_dict"])
            self._expect_critic_donor = False
            return False
        if "student_state_dict" in loaded_dict:
            # MSE distillation trained every mean-policy parameter but no exploration head.
            # Add only the new Gaussian parameter, retaining strict checks for all other keys.
            state = dict(loaded_dict["student_state_dict"])
            for key, value in self.actor.distribution.state_dict().items():
                state.setdefault(f"distribution.{key}", value)
            self.actor.load_weights(state)
            loaded_dict = {**loaded_dict, "student_state_dict": self.actor.state_dict()}
            self._expect_critic_donor = self.refit_critic and load_cfg is None
        return super().load(loaded_dict, load_cfg, strict)


class RecoveryEnv(VisionDistillEnv):
    def __init__(self, args, num_envs, split, *, profile, evaluation, seed):
        self.reward_mode = getattr(args, "reward_mode", None) or "tracking"
        self.objective_version = getattr(args, "objective_version", None) or 1
        self.milestones = None
        self.label_steps = args.kickstart_updates * args.steps if not evaluation else 0

        def starts(cfg):
            self.recovery_start_cfg = cfg
            cfg = configure_starts(cfg, profile)
            # A full physical episode is needed to establish which faces were inspected.
            return replace(cfg, frame0_probability=1.0) if self.reward_mode == "milestone" else cfg

        super().__init__(
            args, num_envs, split, evaluation=evaluation, seed=seed, configure_starts=starts,
        )
        self.num_steps_per_env = args.steps
        if self.reward_mode == "milestone":
            from twocam_milestones import MilestoneReward
            from twocam_ppo_visibility import InspectionVisibility

            self.milestones = MilestoneReward(self.inner, objective_version=self.objective_version)
            self.visibility = InspectionVisibility(self.inner)
            self.view_held = torch.zeros_like(self.milestones.face_mask)
            self.inner.physical_objective = self._score_milestones

    def _score_milestones(self, inner, **transition):
        visible = self.visibility.measure().clone()
        visible[:, 0] = self.visibility.last_passed_by_camera[:, 0, 0]
        if self.objective_version >= 2:
            transition["terminal"] = inner.episode_length_buf >= inner.physical_time_limit_decisions
        reward, complete, failure, metrics = self.milestones.step(inner, visible_faces=visible, **transition)
        metrics["approach_error_xy_m"] = self.approach_error()[:, :2].norm(dim=-1)
        return reward, complete, failure, metrics

    def _track_views(self, metrics, live):
        if self.milestones is None:
            super()._track_views(metrics, live)
        else:
            self.view_held.copy_(metrics["milestone_face_mask"])

    def _new_episodes(self, ids):
        super()._new_episodes(ids)
        if self.milestones is not None and len(ids):
            self.milestones.reset(self.inner, ids)
        if self.no_reference:
            return
        # On a full start the VLA hands over the measured jaw hover. The existing
        # 2 mm cue noise stays in place. Mid-clip restarts have no recorded handoff.
        full = self.inner.start_frame[ids] == 0
        self.hover_xy[ids] += self.inner.start_achieved_offset[ids, :2] * full[:, None]

    def _label(self):
        if self.common_step_counter < self.label_steps:
            super()._label()
        else:
            self._label_delta = self.scale.new_zeros(self.num_envs, self.num_actions)

    def get_observations(self):
        obs = super().get_observations()
        critic = self.inner.get_observations()["critic"]
        if self.milestones is not None:
            critic = torch.cat((critic, self.milestones.critic_features()), dim=-1)
        obs["critic"] = critic
        return obs

    def approach_error(self):
        # Jaw-to-target error relative to the measured approach. A shifted brick
        # moves the rewarding grasp location with it.
        env = self.inner
        actual = self.physics.tip_midpoint - self.physics.brick_xyz
        if getattr(self, "reward_mode", None) == "milestone":
            return actual
        clip, frame = env.clip, env.frame
        desired = env.refs.tip_midpoint[clip, frame] - env.refs.qpos[clip, frame, 6:9]
        return actual - desired

    @staticmethod
    def _alignment(error):
        return torch.exp(-0.5 * (error / 0.012).square().sum(-1))

    def step(self, actions):
        env = self.inner
        if not env.evaluation and self.common_step_counter % self.num_steps_per_env == 0:
            completed = self.common_step_counter // self.num_steps_per_env
            if env.clip_roster is not None:
                env.clip_roster.rebalance(completed, env.sampler)
            env.sampler.update_policy_iteration(completed + 1)
        if self.reward_mode == "milestone":
            obs, reward, done, extras = self._step(actions.to(self.device), teacher_exec=None)
            # This is a finite return. At the cap the remaining return is zero.
            for key, value in extras["task_metrics"].items():
                if key.startswith("milestone_event_") or (key.startswith("milestone_") and key.endswith("_cost")) or key == "milestone_shaping":
                    extras["log"]["Milestone/" + key.removeprefix("milestone_")] = value.float().mean()
            return obs, reward, done, extras
        before = self._alignment(self.approach_error())
        approach = (
            (env.start_frame == 0)
            & ~env.target_grasp_seen
            & ~env.finished
            & ~env.refs.contacts[env.clip, env.frame, :2].any(-1)
        )
        # None explicitly selects student interpolation even if its action equals the teacher label.
        obs, reward, done, extras = self._step(actions.to(self.device), teacher_exec=None)
        error = self.approach_error()
        shaping = 0.5 * (env.settings.gamma * self._alignment(error) - before) * (approach & ~done)
        metrics = extras["task_metrics"]
        phases = env.refs.phase_features[metrics["phase_id"]]
        if self.teacher_timing == "state":
            extras["time_outs"] = metrics["truncated"]
        metrics["approach_error_xy_m"] = error[:, :2].norm(dim=-1)
        on_pose = (metrics["position_error_m"] < 0.025) & (metrics["rotation_error_rad"] < 0.4)
        correct_hold = (phases[:, 0] | phases[:, 2]) & metrics["held"] & on_pose
        correct_release = phases[:, 1] & metrics["expected_released"] & metrics["released_supported"]
        inspection = (
            0.08 * (correct_hold * metrics["stable"] + correct_release)
            + 1.0 * (metrics["complete"] & correct_hold & phases[:, 2])
        ) * ~metrics["wrong_grip_seen"]
        extras["log"]["Rig/approach_progress"] = shaping.mean()
        extras["log"]["Rig/inspection_reward"] = inspection.mean()
        return obs, reward + shaping + inspection, done, extras


def runner_config(args, hidden, gamma, inputs=ACTOR_INPUTS):
    physical = getattr(args, "reward_mode", None) == "milestone"
    progress_clock = getattr(args, "progress_clock", False)
    if physical and getattr(args, "no_reference", False):
        inputs = sensor_inputs(progress_clock)
    algorithm = RslRlDistillPpoAlgorithmCfg(
        class_name="twocam_ppo:RigDistillPPO",
        num_learning_epochs=args.epochs,
        num_mini_batches=args.minibatches,
        learning_rate=args.lr,
        schedule="fixed",
        clip_param=0.15,
        gamma=1.0 if physical else gamma,
        lam=0.95,
        entropy_coef=0.001,
        max_grad_norm=0.5,
        kickstart_coef_initial=0.02,
        kickstart_coef_final=0.0,
        kickstart_anneal_iterations=args.kickstart_updates,
        kickstart_loss_type="nll",
    )
    return {
        "algorithm": {**asdict(algorithm), "refit_critic": physical},
        "num_steps_per_env": args.steps,
        "actor": {"class_name": "twocam_ppo:StudentActor", "hidden": hidden, "init_std": args.init_std,
                  "no_reference": getattr(args, "no_reference", False),
                  "heightmap_source": getattr(args, "heightmap_source", "depth"), "progress_clock": progress_clock},
        "critic": {"class_name": "MLPModel", "hidden_dims": [128, 128], "activation": "elu"},
        "teacher": {"class_name": "twocam_ppo:AbsoluteTargetTeacher"},
        "critic_checkpoint_path": str(args.teacher_checkpoint),
        "obs_groups": {"actor": inputs, "critic": ["critic"], "teacher": ["teacher"]},
        "logger": "tensorboard",
        "check_for_nan": True,
        "upload_model": False,
        "save_interval": args.eval_every,
        "experiment_name": "twocam_recovery_ppo",
    }


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as file:
        file.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def validation_score(report):
    nominal, offset = (report["profiles"][p] for p in ("nominal", "offset"))
    retained = report["evidence"]["nominal_retained"] and report["evidence"]["wrong_grip_not_increased"]
    recovery_delta = offset["displaced_recovery_comparison"]["rate_delta"]
    score = (
        retained,
        -1.0 if recovery_delta is None else recovery_delta,
        offset["candidate"]["full_task_success_rate"],
        offset["candidate"]["early_acquisition_rate"],
        nominal["candidate"]["full_task_success_rate"],
    )
    if report.get("reward_mode") == "milestone":
        candidate = offset["candidate"]
        score += (candidate["reacquired_rate"], candidate["valid_setdown_rate"], candidate["mean_inspected_faces"])
    return score


class RecoveryRunner(MjlabDistillPpoRunner):
    """Let mjlab own learning and checkpointing, and evaluate its saved checkpoints."""

    def __init__(self, env, cfg, args, evaluator, baseline, provenance):
        super().__init__(env, cfg, str(args.output), args.device)
        self.output, self.evaluator, self.baseline = args.output, evaluator, baseline
        self.provenance = provenance
        self.contract = resume_contract(args, provenance)
        self.eval_seed = args.eval_seed
        self.owner = getattr(args, "run_owner", None)
        self.records = {}
        self.files = {}
        self.best_score, self.best_checkpoint, self.last_evaluated = None, None, None

    def _commit(self, path):
        for name in (BASELINE_CHECKPOINT, "run.json", Path(path).name):
            self.files[name] = sha256(self.output / name)
        for name in ("acquisition_refit.json", "critic_refit.json"):
            if (self.output / name).is_file():
                self.files[name] = sha256(self.output / name)
        write_json(self.output / COMMIT_MANIFEST, {
            "version": 1, "checkpoint": Path(path).name, "next_iteration": int(Path(path).stem.split("_")[-1]) + 1,
            "owner": self.owner, "contract": self.contract, "files": self.files, "validation": self.records,
            "best_checkpoint": self.best_checkpoint.name if self.best_checkpoint else None,
            "last_evaluated": self.last_evaluated,
        })

    def save(self, path, infos=None):
        path = Path(path)
        # Native saves contain the optimizer, teacher, anneal clock and env counter.
        # The loop saves its final iteration twice; never replace an immutable model.
        if path.exists() and (path.name not in self.files or sha256(path) != self.files[path.name]):
            raise ValueError(f"Refusing to replace an uncommitted or changed PPO checkpoint: {path}")
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            super().save(str(temporary), {**(infos or {}), "rig": self.provenance, "recovery_contract": self.contract})
            with temporary.open("rb") as file:
                os.fsync(file.fileno())
            temporary.replace(path)
        self._commit(path)  # Publish before the expensive paired validation starts.
        it = self.current_learning_iteration
        if self.last_evaluated == it:
            return
        report = self.evaluator(self.baseline, self.alg.get_policy(), iteration=it)
        # The evaluator writes directly; republish the complete report atomically.
        report_path = Path(report["report_path"])
        write_json(report_path, report)
        self._record(path, report, report_path)
        self._commit(path)

    def _record(self, path, report, report_path):
        it = int(Path(path).stem.split("_")[-1])
        for name, profile in report["profiles"].items():
            metrics = ("full_task_success_rate", "early_acquisition_rate", "wrong_grip_rate")
            if report.get("reward_mode") == "milestone":
                metrics += ("mean_inspected_faces", "valid_setdown_rate", "reacquired_rate", "truncated_rate")
            for metric in metrics:
                if self.logger.writer is not None:
                    self.logger.writer.add_scalar(f"Recovery/{name}/{metric}", profile["candidate"][metric], it)
        score = validation_score(report)
        relative = str(report_path.relative_to(self.output))
        self.files[relative] = sha256(report_path)
        self.records[str(it)] = {"checkpoint": Path(path).name, "report": relative, "score": list(score)}
        self.last_evaluated = max(it, self.last_evaluated if self.last_evaluated is not None else it)
        if self.best_score is None or score > self.best_score:
            self.best_score, self.best_checkpoint = score, Path(path)
            write_json(
                self.output / "validation_best.json",
                {"checkpoint": self.best_checkpoint.name, "evaluation": Path(report["report_path"]).name},
            )
        print(
            f"Validation after update {it + 1}: offset full-task "
            f"{report['profiles']['offset']['candidate']['full_task_success_rate']:.1%}, "
            f"nominal {report['profiles']['nominal']['candidate']['full_task_success_rate']:.1%}",
            flush=True,
        )

    def resume_from(self, path):
        state = committed_state(self.output)
        if state:
            if state["contract"] != self.contract or state.get("owner") != self.owner:
                raise ValueError("PPO resume objective, settings or owner differ from the committed run")
            self.files = dict(state["files"])
        checkpoints = sorted(self.output.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        if state:
            checkpoints = [p for p in checkpoints if p.name in self.files]
        for checkpoint in checkpoints:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (saved.get("infos", {}).get("rig") != self.provenance
                    or saved.get("num_updates") != saved.get("iter", -2) + 1
                    or not {"actor_state_dict", "critic_state_dict", "teacher_state_dict", "optimizer_state_dict"} <= saved.keys()):
                raise ValueError(f"PPO checkpoint is incomplete or belongs to another objective: {checkpoint}")
            self.files[checkpoint.name] = sha256(checkpoint)
        # Recover every finished held-out report, including a report written just
        # before preemption but before the best pointer was updated.
        for checkpoint in checkpoints:
            it = int(checkpoint.stem.split("_")[-1])
            report_path = self.output / "validation" / f"recovery_eval_{it}_seed{self.eval_seed}.json"
            try:
                report = json.loads(report_path.read_text())
                if report["seed"] != self.eval_seed or report["iteration"] != it:
                    raise ValueError("Validation report belongs to another split")
                if report.get("case_ids") != getattr(self.evaluator, "case_ids", report.get("case_ids")):
                    raise ValueError("Validation report belongs to another case schedule")
                self._record(checkpoint, report, report_path)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        for checkpoint in checkpoints:
            it = int(checkpoint.stem.split("_")[-1])
            if str(it) not in self.records:
                self.load(str(checkpoint), map_location="cpu")
                # Avoid save(): this checkpoint is already immutable.
                report = self.evaluator(self.baseline, self.alg.get_policy(), iteration=it)
                report_path = Path(report["report_path"])
                write_json(report_path, report)
                self._record(checkpoint, report, report_path)
        self.load(str(path), map_location="cpu")
        self._commit(path)
        # RSL-RL stores the completed iteration; its loop starts at this field.
        self.current_learning_iteration += 1
        self.alg.get_policy().reset()


def load_baseline(args, obs, saved):
    hidden = saved["student_state_dict"]["rnn.rnn.weight_hh_l0"].shape[1]
    contract = checkpoint_observation_config(saved)
    baseline = VisionStudent(obs, hidden=hidden, no_reference=contract["no_reference"],
                             heightmap_source=contract["heightmap_source"], progress_clock=contract["progress_clock"]).to(args.device)
    baseline.load_weights(saved["student_state_dict"])
    return baseline.eval().requires_grad_(False), hidden


def evaluate_checkpoint(args, obs, baseline, hidden, checkpoint, evaluator, provenance):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    training_rig = saved["infos"].get("rig", {})
    expected = provenance
    if "camera_profile" not in training_rig:  # Pre-Studio-fit checkpoints had neither a profile tag nor a clock input.
        expected = {k: v for k, v in provenance.items() if k != "camera_profile"}
        expected["actor_inputs"] = list(ACTOR_INPUTS)
    if "no_reference" not in training_rig and not args.no_reference and args.heightmap_source == "depth":
        expected = {k: v for k, v in expected.items()
                    if k not in ("no_reference", "heightmap_source", "teacher_timing", "teacher_max_seconds")}
    if training_rig != expected:
        raise ValueError("PPO checkpoint belongs to a different student, teacher, scene, bank or camera cadence")
    progress_clock = getattr(args, "progress_clock", False)
    inputs = sensor_inputs(progress_clock) if args.no_reference and args.reward_mode == "milestone" else actor_inputs(obs)
    actor = StudentActor(obs, {"actor": inputs}, "actor", 6, hidden=hidden, init_std=args.init_std,
                         no_reference=args.no_reference, heightmap_source=args.heightmap_source, progress_clock=progress_clock)
    actor.load_weights(saved["actor_state_dict"])
    report = evaluator(baseline, actor.to(args.device), seed=args.test_seed)
    supported = report["evidence"]["recovery_gain_supported"]
    selected = actor if supported else baseline
    state = selected.state_dict()
    export = args.output / "selected_student.pt"
    tmp = export.with_suffix(".tmp")
    # The distillation/play entry point consumes exactly the deterministic mean-policy keys.
    torch.save(
        {
            "student_state_dict": {k: state[k].cpu() for k in baseline.state_dict()},
            "infos": {**checkpoint_observation_config({}, provenance), **checkpoint_teacher_config({}, provenance),
                      "offset_starts": True, "rig": provenance, "recovery_gain_supported": supported},
        },
        tmp,
    )
    tmp.replace(export)
    result = {
        "recovery_gain_supported": supported,
        "candidate": str(checkpoint.resolve()),
        "distilled_baseline": str(args.student_checkpoint.resolve()),
        "report": report["report_path"],
        "deployable_student": str(export.resolve()),
        "offset_recovery": report["profiles"]["offset"]["displaced_recovery_comparison"],
        "nominal_full_task": report["profiles"]["nominal"]["comparison"],
        "selected_checkpoint": str((checkpoint if supported else args.student_checkpoint).resolve()),
    }
    write_json(args.output / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


def run(args):
    from twocam_camera_rig import CAMERA_PROFILE

    student = torch.load(args.student_checkpoint, weights_only=True, map_location="cpu")
    if "student_state_dict" not in student or student.get("teacher_state_dict") is None:
        raise ValueError("Pass the mixed-policy distillation model_*.pt as --student-checkpoint")
    contract = checkpoint_observation_config(student)
    args.no_reference, args.heightmap_source = contract["no_reference"], contract["heightmap_source"]
    if contract["progress_clock"]:
        args.progress_clock = True
    if args.camera_every is None:
        args.camera_every = contract["camera_every"]
    timing = checkpoint_teacher_config(student)
    trained_rig = {}
    if args.mode == "eval":
        evaluated = torch.load(args.ppo_checkpoint, weights_only=True, map_location="cpu")
        trained_rig = evaluated["infos"].get("rig", {})
        if evaluated["infos"].get("recovery_contract", {}).get("args", {}).get("spread_eval_clips"):
            args.spread_eval_clips = True
        del evaluated
        if args.reward_mode is None:
            args.reward_mode = trained_rig.get("reward_mode", "tracking")
    elif args.reward_mode is None:
        args.reward_mode = "milestone" if args.no_reference and timing["teacher_timing"] == "state" else "tracking"
    if args.reward_mode == "milestone":
        from twocam_milestones import CURRENT_OBJECTIVE_VERSION

        timing["teacher_timing"] = "state"
        if args.objective_version is None:
            if args.mode == "eval":
                args.objective_version = trained_rig.get("objective_version", 1)
            elif getattr(args, "resume", False) and (args.output / "run.json").is_file():
                args.objective_version = json.loads((args.output / "run.json").read_text()).get("objective_version", 1)
            else:
                args.objective_version = CURRENT_OBJECTIVE_VERSION
        if args.objective_version >= 2 or timing.get("teacher_lift_lead", False):
            args.teacher_lift_lead = True
            timing["teacher_lift_lead"] = True
    args.teacher_timing, args.teacher_max_seconds = timing["teacher_timing"], timing["teacher_max_seconds"]
    torch.manual_seed(args.seed)
    provenance = {
        "student_sha256": sha256(args.student_checkpoint),
        "teacher_sha256": sha256(args.teacher_checkpoint),
        "bank_sha256": sha256(args.references),
        "scene_sha256": sha256(args.scene),
        "camera_every": args.camera_every,
        "camera_profile": CAMERA_PROFILE,
        "heightmap_source": args.heightmap_source,
        "no_reference": args.no_reference,
        **timing,
        "delta_scale": list(DELTA_SCALE),
        "actor_inputs": [*ACTOR_INPUTS, "clock"],
    }
    if args.reward_mode == "milestone":
        provenance.update(reward_mode="milestone", objective_gamma=1.0, objective_version=args.objective_version)
        if args.no_reference:
            provenance["actor_inputs"] = list(sensor_inputs(contract["progress_clock"]))
    if contract["progress_clock"]:
        provenance["progress_clock"] = True
    args.output.mkdir(parents=True, exist_ok=True)

    def eval_env(profile):
        return RecoveryEnv(args, args.eval_envs, "eval", profile=profile, evaluation=True, seed=args.eval_seed)

    def evaluation_ids(count, seed):
        if not getattr(args, "spread_eval_clips", False):
            return None
        with np.load(args.references, allow_pickle=False) as bank:
            clips = int((bank["split"].astype(str) == "eval").sum())
        return spread_case_ids(clips, count, seed)

    if args.mode == "eval":
        env = eval_env("nominal")
        obs = env.get_observations()
        baseline, hidden = load_baseline(args, obs, student)
        test = RecoveryEvaluator(lambda profile: env, case_count=args.test_cases, output=args.output,
                                 case_ids=evaluation_ids(args.test_cases, args.test_seed))
        evaluate_checkpoint(args, obs, baseline, hidden, args.ppo_checkpoint, test, provenance)
        return

    resume_path = prepare_resume(args, provenance)
    preserve_baseline(args)
    env = RecoveryEnv(args, args.num_envs, "train", profile="train", evaluation=False, seed=args.seed)
    obs = env.get_observations()
    baseline, hidden = load_baseline(args, obs, student)
    del student
    cfg = runner_config(args, hidden, env.cfg.gamma, actor_inputs(obs))
    metadata_path = args.output / "run.json"
    metadata = (
        {
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "runner": f"{MjlabDistillPpoRunner.__module__}.{MjlabDistillPpoRunner.__name__}",
            "algorithm": f"{DistillPPO.__module__}.{DistillPPO.__name__}",
            "runner_source": sys.modules[MjlabDistillPpoRunner.__module__].__file__,
            "algorithm_source": sys.modules[DistillPPO.__module__].__file__,
            "rsl_rl_version": version("rsl-rl-lib"),
            "train_cfg": cfg,
            "env_cfg": asdict(env.cfg),
            "resume_contract": resume_contract(args, provenance),
            "run_owner": getattr(args, "run_owner", None),
            **provenance,
        }
    )
    if not metadata_path.exists():
        write_json(metadata_path, metadata)
    val = RecoveryEvaluator(
        eval_env, seed=args.eval_seed, case_count=args.eval_cases, output=args.output / "validation",
        case_ids=evaluation_ids(args.eval_cases, args.eval_seed),
        resume_context=resume_contract(args, provenance),
    )
    runner = RecoveryRunner(env, cfg, args, val, baseline, provenance)
    if resume_path is not None:
        runner.resume_from(resume_path)
    else:
        runner.load(str(args.output / BASELINE_CHECKPOINT), map_location="cpu")
        with torch.inference_mode():
            if not torch.equal(runner.alg.get_policy()(obs), baseline(obs)):
                raise RuntimeError("Warm-started PPO mean differs from the distilled policy")
            runner.alg.get_policy().reset()
            baseline.reset()
    if args.reward_mode == "milestone" and resume_path is None:
        from twocam_critic_refit import warm_start_physical_critic

        calibration_seed = args.seed + 1009
        calibration = RecoveryEnv(args, args.critic_calibration_envs, "train", profile="train",
                                  evaluation=True, seed=calibration_seed)
        if args.objective_version >= 2 and args.no_reference:
            from twocam_acquisition_refit import refit_acquisition_actor
            from twocam_hover_check import measure_acquisition

            # Use disjoint train layouts for fitting and selection. PPO validation
            # and test keep their separate bank split.
            gate_seed = calibration_seed + 65537
            case_offset = max(calibration.num_envs, calibration.inner.refs.clip_count - calibration.num_envs)
            train_cases = gate_cases = None
            if args.objective_version >= 3 and calibration.inner.refs.clip_count >= 2 * calibration.num_envs:
                # Small contiguous slices of the wide bank concentrate on the centre of the plate.
                paired = spread_case_ids(calibration.inner.refs.clip_count, 2 * calibration.num_envs, calibration_seed)
                train_cases, gate_cases = paired[::2], paired[1::2]
            checks = []

            def score_pickup(actor):
                check = measure_acquisition(calibration, actor, seed=gate_seed, case_offset=case_offset,
                                            case_ids=gate_cases, decisions=200)
                if checks and check["initial_camera_sha256"] != checks[0]["initial_camera_sha256"]:
                    raise RuntimeError("Acquisition candidates received different initial camera observations")
                checks.append(check)
                return check["clean_lifts"] if check["wrong_grips"] <= checks[0]["wrong_grips"] else 0

            print("Fitting the camera student's pickup commands on certified train-bank lifts", flush=True)
            acquisition = refit_acquisition_actor(
                runner.alg.get_policy(), calibration, seed=calibration_seed, lr=3e-4, validate=score_pickup,
                case_ids=train_cases,
            )
            acquisition["paired_train_checks"] = checks
            write_json(args.output / "acquisition_refit.json", acquisition)
            print(f"Acquisition refit: {acquisition['status']}; clean lifts on {calibration.num_envs} starts: "
                  f"{[check['clean_lifts'] for check in checks]}", flush=True)
        print("Calibrating the privileged critic on physical returns from the selected initial actor", flush=True)
        fit = warm_start_physical_critic(runner, calibration, seed=calibration_seed)
        write_json(args.output / "critic_refit.json", {"initialization": runner.alg.critic_initialization, "fit": fit})
        # Release the calibration ray context and camera buffers before allocating validation worlds.
        del calibration.inner.physical_objective
        del calibration
        gc.collect()
        print(f"Critic calibration: {fit['status']}", flush=True)
    remaining = args.updates - runner.current_learning_iteration
    if remaining > 0:
        runner.learn(remaining)
    # Reuse the same evaluation simulator. Lock the candidate before opening a fresh test seed.
    test = RecoveryEvaluator(lambda profile: val.env if val.env is not None else eval_env(profile),
                             case_count=args.test_cases, output=args.output / "test",
                             case_ids=evaluation_ids(args.test_cases, args.test_seed),
                             resume_context=resume_contract(args, provenance))
    evaluate_checkpoint(args, obs, baseline, hidden, runner.best_checkpoint, test, provenance)


def wait_for_distillation(pid, checkpoint):
    """Wait on the identified Linux process and require its exact final checkpoint and eval."""
    root = Path("/proc") / str(pid)

    def process_start():
        try:
            fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
        except FileNotFoundError:
            return None
        return None if fields[0] == "Z" else fields[19]  # Linux /proc field 22, starttime

    started = process_start()
    cmdline = root / "cmdline"
    raw = cmdline.read_bytes()
    # During execve Linux briefly exposes an empty argument list for a live
    # newly spawned interpreter. Keep the original PID/starttime identity.
    until = time.monotonic() + 0.25
    while not raw and started and process_start() == started and time.monotonic() < until:
        select.select([], [], [], 0.002)
        raw = cmdline.read_bytes()
    cmd = raw.decode().strip("\0").split("\0")
    if not started or not any(Path(word).name == "twocam_distill.py" for word in cmd) or "train" not in cmd:
        raise ValueError(f"PID {pid} is not the mixed-policy distillation trainer")

    def option(name, default):
        return cmd[cmd.index(name) + 1] if name in cmd else default

    source = (root.joinpath("cwd").resolve() / option("--output", "")).resolve()
    final_it = int(option("--updates", 800)) - 1
    expected = source / f"model_{final_it}.pt"
    if checkpoint.resolve() != expected:
        raise ValueError(f"This distillation process writes its final checkpoint to {expected}")
    print(f"Queued after distillation PID {pid}, waiting for {expected}", flush=True)
    boot = next(line.split()[1] for line in Path("/proc/stat").read_text().splitlines() if line.startswith("btime "))
    start_time = int(boot) + int(started) / os.sysconf("SC_CLK_TCK")
    while process_start() == started:
        time.sleep(10)
    if expected.stat().st_mtime < start_time:
        raise RuntimeError("Final checkpoint predates the distillation process")
    saved = torch.load(expected, weights_only=True, map_location="cpu")
    if saved.get("iter") != final_it or "student_state_dict" not in saved:
        raise RuntimeError("Distillation exited without a complete final student checkpoint")
    if int(option("--eval-envs", 192)):
        report = source / "eval" / f"eval_{final_it:05d}.json"
        result = json.loads(report.read_text())
        if report.stat().st_mtime < start_time or result["student"]["cases"] != int(option("--eval-envs", 192)):
            raise RuntimeError("Incomplete final distillation evaluation")


def train(args):
    if args.output.resolve() == args.student_checkpoint.resolve().parent:
        raise ValueError("Choose a separate PPO output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".ppo.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A PPO job already owns {args.output}") from exc
        if any(args.output.glob("model_*.pt")) and not args.resume:
            raise ValueError("Choose a fresh PPO output directory to keep previous checkpoints")
        status = {
            "pid": os.getpid(),
            "distillation_pid": args.after_distill_pid,
            "student": str(args.student_checkpoint.resolve()),
        }
        path = args.output / "status.json"
        try:
            if args.after_distill_pid:
                write_json(path, {**status, "state": "waiting_for_distillation"})
                wait_for_distillation(args.after_distill_pid, args.student_checkpoint)
            write_json(path, {**status, "state": "training"})
            run(args)
            write_json(path, {**status, "state": "complete", "result": "result.json"})
        except Exception as exc:
            write_json(path, {**status, "state": "failed", "error": str(exc)})
            raise


def main():
    sys.modules.setdefault("twocam_ppo", sys.modules[__name__])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("train", "eval"):
        p = sub.add_parser(mode)
        p.add_argument("--student-checkpoint", type=Path, required=True, help="Original mixed-policy student model")
        p.add_argument("--teacher-checkpoint", type=Path, default=DEFAULT_TEACHER)
        p.add_argument("--references", type=Path, default=RIG / "bank/references.npz")
        p.add_argument("--scene", type=Path, default=RIG / "plate_scene.xml")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--spread-eval-clips", action="store_true", default=argparse.SUPPRESS,
                       help="Spread small paired case sets across the whole ordered evaluation bank")
        p.add_argument("--camera-every", type=int, help="Override the distilled checkpoint's camera cadence")
        p.add_argument("--reward-mode", choices=("tracking", "milestone"),
                       help="Defaults to physical milestones for state-guided reference-free students")
        p.add_argument("--objective-version", type=int, choices=(1, 2, 3),
                       help="Fresh milestone runs use the latest reward version. Evaluation follows the checkpoint.")
        p.add_argument("--seed", type=int, default=1907)
        p.add_argument("--eval-envs", type=int, default=48, help="Parallel camera worlds for paired evaluations")
        p.add_argument("--test-cases", type=int, default=192)
        p.add_argument("--test-seed", type=int, default=982451)
        p.set_defaults(frame0_probability=None, init_std=0.08, kickstart_updates=60, steps=16, eval_seed=51503,
                       progress_window=0, progress_prior=0.02, max_lag_frames=200)
    t = sub.choices["train"]
    t.add_argument("--resume", action="store_true", help="Continue the exact same objective and held-out protocol")
    t.add_argument("--run-owner", help="Stable cloud job owner; checked on every recovery")
    t.add_argument(
        "--after-distill-pid", type=int, help="Wait for this active distillation to finish before using the GPU"
    )
    t.add_argument("--num-envs", type=int, help="Defaults to at least two resident worlds per train clip and at least 384")
    t.add_argument("--updates", type=int, default=240)
    t.add_argument("--steps", type=int, default=16)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--minibatches", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--init-std", type=float, default=0.08)
    t.add_argument("--kickstart-updates", type=int, default=60)
    t.add_argument("--eval-every", type=int, default=40)
    t.add_argument("--eval-cases", type=int, default=96)
    t.add_argument("--critic-calibration-envs", type=int, default=48,
                   help="Parallel train-split episodes for the physical critic refit")
    t.add_argument("--eval-seed", type=int, default=51503)
    sub.choices["eval"].add_argument("--ppo-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if min(args.eval_envs, args.test_cases) < 1 or (args.camera_every is not None and args.camera_every < 1):
        parser.error("Evaluation batch, case count and camera period must be positive")
    if args.mode == "train":
        if args.num_envs is None:
            previous = args.output / "run.json"
            if args.resume and previous.is_file():
                args.num_envs = json.loads(previous.read_text())["args"]["num_envs"]
            else:
                args.num_envs = default_training_worlds(args.references, args.minibatches)
            print(f"Resolved {args.num_envs} native training worlds for {args.references}", flush=True)
        if (
            min(
                args.steps,
                args.epochs,
                args.updates,
                args.eval_every,
                args.eval_cases,
                args.critic_calibration_envs,
                args.minibatches,
                args.num_envs,
                args.lr,
                args.kickstart_updates,
            )
            <= 0
            or args.num_envs % args.minibatches
        ):
            parser.error("Use positive training settings and a world count divisible by the recurrent minibatch count")
        if args.eval_seed == args.test_seed or not 0.015 <= args.init_std <= 0.25:
            parser.error("Use distinct validation/test seeds and an initial std between 0.015 and 0.25")
        train(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
