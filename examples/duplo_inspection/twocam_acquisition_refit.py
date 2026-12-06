# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Bounded training-only refit of a sensor actor's first physical acquisition.

The replay contains the actor's frozen sensor encodings, six normalized teacher
targets, and episode masks. References and reference clocks never enter the actor.
An actor that opts into the public, robot-computable progress clock receives it
from the environment alongside the camera and proprioception observations.
Only the GRU and action head are fitted; encoders, normalization and the PPO
exploration distribution retain their original state. Use a separate train-bank,
evaluation-mode environment so collection cannot autoreset into another episode.

``teacher_chunk`` collects the successful teacher's actual servo trajectories.
Its endpoint labels are not a certification that student interpolation can repeat
those dynamics. ``student_profile`` executes the labels through the deployment
profile and reports whether that physically acquired the object. A validation
callback can reject a candidate and restore the actor exactly.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Literal

import torch


@dataclass
class AcquisitionReplay:
    features: torch.Tensor  # [time, episodes, frozen sensor features], on CPU
    labels: torch.Tensor  # [time, episodes, normalized joint targets], on CPU
    valid: torch.Tensor  # [time, episodes]; no post-terminal samples
    moving: torch.Tensor  # nontrivial teacher commands, for balanced regression
    report: dict


@contextmanager
def _actor_context(actor):
    modes = [(module, module.training) for module in actor.modules()]
    hidden = [(module, module.hidden_state) for module in actor.modules() if hasattr(module, "hidden_state")]
    distribution = getattr(actor, "distribution", None)
    distribution_state = getattr(distribution, "_distribution", None)
    try:
        actor.eval()
        actor.reset()
        yield
    finally:
        for module, state in hidden:
            module.hidden_state = state
        for module, mode in modes:
            module.training = mode
        if distribution is not None and hasattr(distribution, "_distribution"):
            distribution._distribution = distribution_state


@contextmanager
def _enabled_teacher_labels(env, decisions):
    """RecoveryEnv suppresses evaluation labels unless explicitly requested."""
    previous = getattr(env, "label_steps", None)
    try:
        if previous is not None:
            env.label_steps = max(previous, env.common_step_counter + decisions + 1)
            env._label()
        yield
    finally:
        if previous is not None:
            env.label_steps = previous
            env._label()


def _public_actor_observations(actor, env, obs):
    """Keep privileged fields out; pass the progress clock only by actor opt-in."""
    sensors = {key: obs[key] for key in ("proprio", "heightmap", "wrist")}
    if not getattr(actor, "progress_clock", False):
        return sensors
    source = getattr(env, "progress_clock", None)
    if source is None or not callable(getattr(source, "features", None)):
        raise ValueError("Progress-clock actor requires the environment's public progress clock")
    if "clock" not in obs:
        raise ValueError("Progress-clock actor requires a clock observation")
    from twocam_progress_clock import CLOCK_DIM

    clock = obs["clock"]
    dimension = getattr(actor, "clock_dim", CLOCK_DIM)
    if dimension != CLOCK_DIM or clock.shape != (*sensors["proprio"].shape[:-1], dimension):
        raise ValueError("Acquisition clock shape does not match the actor and public progress clock")
    sensors["clock"] = clock
    return sensors


@torch.no_grad()
def collect_acquisition_replay(
    actor,
    env,
    *,
    seed: int = 75103,
    case_offset: int = 0,
    case_ids=None,
    max_decisions: int = 160,
    execution: Literal["teacher_chunk", "student_profile", "student"] = "student_profile",
    acquisition_dwell: int = 3,
    min_lift_m: float = 0.020,
    motion_threshold: float = 0.03,
    keep_failed: bool | None = None,
) -> AcquisitionReplay:
    """Collect one complete initial acquisition per world, from physical starts.

    The caller must construct ``env`` with the train reference split. Fixed case
    IDs are recorded to make collection reproducible and distinct from held-out
    selection. ``student`` gathers corrective teacher labels on the candidate's
    own states, bounded to ``max_decisions`` even if it stalls.
    """
    if execution not in ("teacher_chunk", "student_profile", "student"):
        raise ValueError(f"Unknown collection execution: {execution!r}")
    if max_decisions < 1 or acquisition_dwell < 1 or min_lift_m < 0 or motion_threshold < 0:
        raise ValueError("Acquisition limits must be positive (lift/threshold may be zero)")
    if not env.inner.evaluation:
        raise ValueError("Acquisition replay requires an evaluation-mode train-bank env without autoresets")
    if not getattr(env, "no_reference", False) or not getattr(actor, "no_reference", False):
        raise ValueError("Acquisition replay requires a sensor-only actor and environment")
    if getattr(env, "teacher_timing", None) != "state":
        raise ValueError("Acquisition replay requires measured-state teacher timing")
    if keep_failed is None:
        keep_failed = execution == "student"
    device = env.device
    cases = (torch.arange(env.num_envs, device=device) + case_offset if case_ids is None
             else torch.as_tensor(case_ids, device=device, dtype=torch.long))
    features, labels, validity, motion = [], [], [], []
    acquired = torch.zeros(env.num_envs, device=device, dtype=torch.bool)
    pinched = torch.zeros_like(acquired)
    stopped = torch.zeros_like(acquired)
    dwell = torch.zeros(env.num_envs, device=device, dtype=torch.long)
    first_acquisition = torch.full_like(dwell, -1)
    with _actor_context(actor), _enabled_teacher_labels(env, max_decisions):
        env.reset_cases(cases, seed)
        initial_z = env.physics.qpos[:, 8].clone()
        obs = env.get_observations()
        for decision in range(max_decisions):
            live = ~stopped & ~env.inner.finished
            if not bool(live.any()):
                break
            # The same public inputs feed cached encodings and corrective
            # execution; teacher labels and reference fields remain private.
            sensors = _public_actor_observations(actor, env, obs)
            encoded = actor.encode(sensors).detach()
            target = obs["teacher"].detach().clone()
            if not bool(torch.isfinite(encoded[live]).all() & torch.isfinite(target[live]).all()):
                raise ValueError("Nonfinite acquisition sensor features or teacher targets")
            features.append(encoded.cpu().clone())
            labels.append(target.cpu().clone())
            validity.append(live.cpu().clone())
            motion.append((target.abs().amax(-1) >= motion_threshold).cpu())
            if execution == "student":
                action = actor(sensors)
            else:
                action = target
            # An explicit false mask exercises deployment even when a target is
            # numerically equal to the identity teacher label.
            teacher_mask = torch.full_like(live, execution == "teacher_chunk")
            obs, _, done, extras = env._step(action, teacher_mask)
            held = extras["task_metrics"]["held"].bool()
            pinched |= env.inner.contacts[:, :2].all(-1) & live
            lifted = env.physics.qpos[:, 8] >= initial_z + min_lift_m
            good = held & lifted & live
            dwell = torch.where(good, dwell + 1, torch.zeros_like(dwell))
            newly_acquired = ~acquired & (dwell >= acquisition_dwell)
            first_acquisition[newly_acquired] = decision + 1
            acquired |= newly_acquired
            stopped |= acquired | done.bool().reshape(-1)
    valid = torch.stack(validity)
    if not keep_failed:
        valid &= acquired.cpu()[None]
    moving = torch.stack(motion)
    targets = torch.stack(labels)
    bank_ids = tuple(getattr(env.inner.refs, "clip_ids", ()))
    selected_clips = getattr(env.inner, "clip", None)
    if selected_clips is None and bank_ids:
        selected_clips = cases % len(bank_ids)
    used_ids = ([bank_ids[index] for index in selected_clips.cpu().tolist()]
                if bank_ids and selected_clips is not None else [])
    report = {
        "execution": execution,
        "progress_clock": bool(getattr(actor, "progress_clock", False)),
        "teacher_lift_lead": bool(getattr(env, "teacher_lift_lead", False)),
        "deployment_profile_certified": execution == "student_profile" and bool(acquired.all()),
        "seed": seed, "case_ids": cases.cpu().tolist(),
        "reference_clip_ids": used_ids, "reference_bank_clip_count": len(bank_ids),
        "episodes": env.num_envs, "pinched": int(pinched.sum()), "acquired": int(acquired.sum()),
        "acquisition_rate": float(acquired.float().mean()),
        "first_acquisition_decisions": first_acquisition.cpu().tolist(),
        "decisions": len(features), "samples": int(valid.sum()),
        "moving_samples": int((valid & moving).sum()), "holding_samples": int((valid & ~moving).sum()),
        "max_decisions": max_decisions, "acquisition_dwell": acquisition_dwell,
        "min_lift_m": min_lift_m, "motion_threshold": motion_threshold,
        "keep_failed": keep_failed,
        "label_abs_max": float(targets[valid].abs().max()) if bool(valid.any()) else None,
        "label_abs_mean": float(targets[valid].abs().mean()) if bool(valid.any()) else None,
    }
    return AcquisitionReplay(torch.stack(features), targets, valid, moving, report)


def _balanced_loss(prediction, target, valid, moving, counts=None):
    per_sample = (prediction - target).square().mean(-1)
    groups = [valid & moving, valid & ~moving]
    if counts is None:
        losses = [per_sample[group].mean() for group in groups if bool(group.any())]
    else:
        losses = [per_sample[group].sum() / count for group, count in zip(groups, counts) if count > 0]
    return torch.stack(losses).mean() if losses else prediction.sum() * 0


def merge_acquisition_replays(*replays: AcquisitionReplay) -> AcquisitionReplay:
    """Batch separate episodes together, preserving their start and stop masks."""
    if not replays:
        raise ValueError("At least one acquisition replay is required")
    clocks = {bool(replay.report.get("progress_clock", False)) for replay in replays}
    if len(clocks) != 1:
        raise ValueError("Cannot merge acquisition replays with different progress-clock contracts")
    duration = max(len(replay.features) for replay in replays)

    def combine(field):
        batches = []
        for replay in replays:
            values = getattr(replay, field)
            padding = values.new_zeros((duration - len(values), *values.shape[1:]))
            batches.append(torch.cat((values, padding), 0))
        return torch.cat(batches, 1)

    return AcquisitionReplay(*(combine(key) for key in ("features", "labels", "valid", "moving")),
                             {"progress_clock": clocks.pop(), "sources": [replay.report for replay in replays]})


def fit_acquisition_replay(
    actor,
    replay: AcquisitionReplay,
    *,
    epochs: int = 12,
    block_length: int = 16,
    lr: float = 1e-4,
    max_grad_norm: float = 1.0,
) -> dict:
    """Fit GRU/head with complete episode burn-in before each gradient block.

    Each block recomputes all preceding states without gradients using the
    current weights. This retains an earned physical dwell in recurrent memory,
    even across optimizer steps, and never treats adjacent episodes as one.
    Moving commands and holding commands have equal aggregate loss weight.
    """
    if epochs < 1 or block_length < 1 or lr <= 0 or max_grad_norm <= 0:
        raise ValueError("Refit epochs, block length, learning rate and gradient norm must be positive")
    if bool(replay.report.get("progress_clock", False)) != bool(getattr(actor, "progress_clock", False)):
        raise ValueError("Acquisition replay progress-clock contract does not match the actor")
    if not bool(replay.valid.any()):
        return {"status": "no_successful_demonstrations", "samples": 0}
    device = next(actor.parameters()).device
    features, labels = replay.features.to(device), replay.labels.to(device)
    valid, moving = replay.valid.to(device), replay.moving.to(device)
    if not bool(torch.isfinite(features[valid]).all() & torch.isfinite(labels[valid]).all()):
        raise ValueError("Nonfinite acquisition replay")
    features = features.masked_fill(~valid[..., None], 0)
    labels = labels.masked_fill(~valid[..., None], 0)
    recurrent = actor.rnn.rnn
    parameters = list(recurrent.parameters()) + list(actor.head.parameters())
    optimizer = torch.optim.Adam(parameters, lr=lr)
    counts = [int((valid & moving).sum()), int((valid & ~moving).sum())]
    blocks = (len(features) + block_length - 1) // block_length
    with _actor_context(actor):
        # cuDNN requires training mode for recurrent backward. Encoders and
        # normalizers stay frozen and are absent from this optimizer.
        recurrent.train()

        @torch.no_grad()
        def score():
            latent, _ = recurrent(features)
            return float(_balanced_loss(actor.head(latent), labels, valid, moving))

        before = score()
        for _ in range(epochs):
            for start in range(0, len(features), block_length):
                end = min(start + block_length, len(features))
                if not bool(valid[start:end].any()):
                    continue
                with torch.no_grad():
                    hidden = recurrent(features[:start])[1] if start else None
                latent, _ = recurrent(features[start:end], hidden)
                loss = blocks * _balanced_loss(
                    actor.head(latent), labels[start:end], valid[start:end], moving[start:end], counts)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite acquisition fit loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
        after = score()
    return {"status": "fitted", "samples": int(valid.sum()), "loss_before": before, "loss_after": after,
            "epochs": epochs, "block_length": block_length, "burn_in": "full_episode_prefix",
            "trainable": "gru_and_head", "encoders_and_normalizer": "frozen"}


def refit_acquisition_actor(
    actor,
    env,
    *,
    seed: int = 75103,
    execution: Literal["teacher_chunk", "student_profile"] = "student_profile",
    max_decisions: int = 160,
    epochs: int = 12,
    block_length: int = 16,
    lr: float = 1e-4,
    correction_rounds: int = 0,
    validate: Callable | None = None,
    **collection_options,
) -> dict:
    """Collect and refit before PPO, restoring the original on failed validation.

    ``validate(actor) -> float`` should measure deterministic held-out physical
    acquisition on a separate environment. A candidate without a strictly higher score is
    restored exactly. Without validation, the result is explicitly unvalidated;
    the outer PPO selection must retain the immutable original checkpoint.
    """
    if correction_rounds < 0:
        raise ValueError("Correction rounds must be nonnegative")
    original = {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}
    report = {"status": "started", "collection": [], "fit": []}
    try:
        with _actor_context(actor):
            baseline = float(validate(actor)) if validate is not None else None
        if baseline is not None and not torch.isfinite(torch.tensor(baseline)):
            raise ValueError("Nonfinite baseline acquisition validation")
        report["baseline_acquisition_score"] = baseline
        best_score, best_state, best_stage = baseline, original, None

        def assess(stage):
            nonlocal best_score, best_state, best_stage
            with _actor_context(actor):
                score = float(validate(actor))
            report.setdefault("validation", []).append({"stage": stage, "acquisition_score": score})
            report["candidate_acquisition_score"] = score
            if bool(torch.isfinite(torch.tensor(score))) and score > best_score:
                best_score, best_stage = score, stage
                best_state = {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}
        replay = collect_acquisition_replay(actor, env, seed=seed, max_decisions=max_decisions,
                                             execution=execution, **collection_options)
        report["collection"].append(replay.report)
        fit = fit_acquisition_replay(actor, replay, epochs=epochs, block_length=block_length, lr=lr)
        report["fit"].append(fit)
        if fit["status"] != "fitted":
            report["status"] = fit["status"]
            return report
        if validate is not None:
            assess("demonstration_fit")
        for round_index in range(correction_rounds):
            corrections = collect_acquisition_replay(
                actor, env, seed=seed + round_index + 1, max_decisions=max_decisions,
                execution="student", keep_failed=True,
                **{key: value for key, value in collection_options.items() if key != "keep_failed"})
            report["collection"].append(corrections.report)
            # Keep successful demonstration episodes in the same objective so
            # bounded student stalls cannot erase the demonstrated descent.
            replay = merge_acquisition_replays(replay, corrections)
            report["fit"].append(fit_acquisition_replay(
                actor, replay, epochs=max(1, epochs // 2), block_length=block_length, lr=lr))
            if validate is not None:
                assess(f"corrective_fit_{round_index + 1}")
        if validate is not None:
            actor.load_state_dict(best_state)
            report.update(selected_acquisition_score=best_score, selected_fit_stage=best_stage)
            report["status"] = "accepted" if best_stage is not None else "rejected_restored_original"
        else:
            report["status"] = "fitted_unvalidated"
    except Exception:
        actor.load_state_dict(original)
        raise
    return report
