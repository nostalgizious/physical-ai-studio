# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Calibrate the privileged PPO critic on the frozen camera policy's new reward.

The teacher's scalar value output is intentionally never transferred. Calibration
uses complete physical episodes, with gamma=1 and no value bootstrap, in a
separate train-split evaluation environment. Camera frames live for one decision;
only a bounded reservoir of critic vectors and reward prefixes is retained.
"""

from __future__ import annotations

import copy
import math
import random

import torch
from tensordict import TensorDict
from torch import nn


def _linear_layers(critic):
    layers = [(name, module) for name, module in critic.named_modules() if isinstance(module, nn.Linear)]
    if not layers or layers[-1][1].out_features != 1:
        raise ValueError("Critic refit requires an MLP with a scalar linear value head")
    return layers


def _zero_value_head(critic):
    _, head = _linear_layers(critic)[-1]
    with torch.no_grad():
        head.weight.zero_()
        if head.bias is not None:
            head.bias.zero_()


def initialize_refit_critic(critic, donor_state):
    """Transfer compatible hidden layers and zero the obsolete teacher value head.

    ``donor_state`` may be a critic state dict or a PPO checkpoint. An extended
    first input layer keeps the old columns and gets zero weights for the new
    milestone flags. Other architecture mismatches select a fresh MLP instead
    of silently combining incompatible layers. This is for initialization, not
    resuming an already calibrated physical-reward checkpoint.
    """
    donor = donor_state.get("critic_state_dict", donor_state)
    layers = _linear_layers(critic)
    first_name, first = layers[0]
    last_name, _ = layers[-1]
    head_keys = {f"{last_name}.weight", f"{last_name}.bias"}
    own = critic.state_dict()
    proposed = {}
    padded = 0
    reason = None
    old_input_dim = None
    for name, layer in layers[:-1]:
        for suffix in ("weight", "bias"):
            key = f"{name}.{suffix}"
            if suffix == "bias" and layer.bias is None:
                continue
            value = donor.get(key)
            if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
                reason = f"missing or nonfinite hidden parameter: {key}"
                break
            if key == f"{first_name}.weight":
                old_input_dim = value.shape[1] if value.ndim == 2 else None
            if value.shape == own[key].shape:
                proposed[key] = value.to(own[key]).clone()
            elif (
                key == f"{first_name}.weight"
                and value.ndim == 2
                and value.shape[0] == first.out_features
                and value.shape[1] < first.in_features
            ):
                expanded = torch.zeros_like(own[key])
                expanded[:, :value.shape[1]] = value.to(expanded)
                proposed[key] = expanded
                padded = first.in_features - value.shape[1]
            else:
                reason = f"incompatible hidden parameter: {key}"
                break
        if reason:
            break
    # Reject donors with additional hidden layers, even if a prefix matches.
    donor_weights = {key for key in donor if key.startswith("mlp.") and key.endswith(".weight")}
    own_weights = {f"{name}.weight" for name, _ in layers}
    if donor_weights and donor_weights != own_weights:
        reason = "different hidden-layer architecture"
    with torch.no_grad():
        if reason:
            for _, layer in layers:
                layer.reset_parameters()
            proposed.clear()
            padded = 0
        else:
            # Normalizer state is deliberately left as configured on this model.
            # The physical critic uses obs_normalization=False; never update the
            # distilled actor's empirical transform as part of this operation.
            own.update(proposed)
            critic.load_state_dict(own, strict=True)
        _zero_value_head(critic)
    return {
        "status": "fresh_architecture" if reason else "hidden_transfer",
        "reason": reason,
        "input_dim": first.in_features,
        "old_input_dim": old_input_dim,
        "padded_input_features": padded,
        "copied_hidden_parameters": sorted(proposed),
        "discarded_value_head": sorted(key for key in head_keys if key in donor),
        "value_head_initialization": "zeros",
    }


class _CriticReservoir:
    """Uniform stream sample with O(capacity * critic_dim) memory."""

    def __init__(self, capacity, groups, seed):
        self.capacity, self.groups = capacity, tuple(groups)
        self.random = random.Random(seed)
        self.seen = 0
        self.size = 0
        self.observations = None
        self.prefix = torch.empty(capacity, dtype=torch.float64)
        self.episode = torch.empty(capacity, dtype=torch.long)

    def add(self, obs, live_ids, prefix, episode):
        if self.observations is None:
            self.observations = {
                key: torch.empty((self.capacity, *obs[key].shape[1:]), dtype=obs[key].dtype)
                for key in self.groups
            }
        # Last writer wins for a repeated reservoir slot in this decision.
        slots = {}
        for env_id in live_ids.cpu().tolist():
            slot = self.seen if self.seen < self.capacity else self.random.randrange(self.seen + 1)
            self.seen += 1
            if slot < self.capacity:
                slots[slot] = env_id
        if not slots:
            return
        positions = torch.tensor(list(slots), dtype=torch.long)
        env_ids = torch.tensor(list(slots.values()), device=prefix.device, dtype=torch.long)
        for key in self.groups:
            self.observations[key][positions] = obs[key][env_ids].detach().cpu()
        self.prefix[positions] = prefix[env_ids].detach().cpu()
        self.episode[positions] = episode[env_ids].detach().cpu()
        self.size = min(self.capacity, self.seen)

    def finish(self, totals, completed):
        episode = self.episode[:self.size]
        valid = completed[episode]
        observations = {key: value[:self.size][valid] for key, value in self.observations.items()}
        targets = (totals[episode] - self.prefix[:self.size])[valid].float().unsqueeze(-1)
        return TensorDict(observations, batch_size=[int(valid.sum())]), targets, episode[valid]


def _clone_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_clone_state(item) for item in value)
    return copy.copy(value)


def _collect_realized_returns(actor, critic, env, *, seed, max_samples, cohorts, max_steps):
    """Collect terminal returns, excluding observations after each world's done.

    Reward prefixes let a retained observation receive ``episode_total-prefix``
    when its episode ends. A done observation may already be an autoreset state;
    it is never associated with the preceding reward or episode.
    """
    n = env.num_envs
    device = next(actor.parameters()).device
    groups = critic.obs_groups
    reservoir = _CriticReservoir(max_samples, groups, seed)
    total_episodes = n * cohorts
    totals = torch.zeros(total_episodes, dtype=torch.float64)
    lengths = torch.zeros(total_episodes, dtype=torch.long)
    completed = torch.zeros(total_episodes, dtype=torch.bool)
    invalid = torch.zeros(total_episodes, dtype=torch.bool)
    transition_count = 0
    for cohort in range(cohorts):
        # Contiguous IDs cover clips evenly; subsequent cohorts change layout
        # draws even when the number of parallel worlds is smaller than a bank.
        cases = torch.arange(n, device=device) + cohort * n
        env.reset_cases(cases, seed)
        actor.reset()
        obs = env.get_observations()
        live = torch.ones(n, dtype=torch.bool, device=device)
        prefix = torch.zeros(n, dtype=torch.float64, device=device)
        episode = torch.arange(n, device=device) + cohort * n
        for _ in range(max_steps):
            live_ids = live.nonzero().flatten()
            reservoir.add(obs, live_ids, prefix, episode)
            # Calling the actor directly avoids PPO storage, normalizer updates,
            # teacher labels in the loss, and kickstart/optimizer clocks.
            action = actor(obs, stochastic_output=True)
            if not bool(torch.isfinite(action[live]).all()):
                raise ValueError("Frozen actor produced nonfinite actions during critic calibration")
            action = torch.where(live[:, None], action, torch.zeros_like(action))
            obs, rewards, dones, _ = env.step(action)
            rewards = rewards.reshape(n).to(device=device, dtype=torch.float64)
            dones = dones.reshape(n).to(device=device, dtype=torch.bool)
            finite = torch.isfinite(rewards)
            bad = live & ~finite
            invalid[episode[bad].cpu()] = True
            prefix += torch.where(live & finite, rewards, 0)
            invalid[episode[live & ~torch.isfinite(prefix)].cpu()] = True
            lengths[episode[live].cpu()] += 1
            transition_count += int(live.sum())
            ended = live & dones
            ended_ids = episode[ended].cpu()
            totals[ended_ids] = prefix[ended].cpu()
            completed[ended_ids] = ~invalid[ended_ids]
            live &= ~dones
            actor.reset(dones)
            if not bool(live.any()):
                break
        if bool(live.any()):
            raise ValueError(
                f"Critic calibration reached {max_steps} decisions with {int(live.sum())} unfinished episodes; "
                "use the physical finite-horizon terminal (120 s), without an old-value bootstrap"
            )
    obs, targets, episodes = reservoir.finish(totals, completed)
    finite_features = torch.ones(len(targets), dtype=torch.bool)
    for value in obs.values():
        finite_features &= torch.isfinite(value).flatten(1).all(-1)
    finite_features &= torch.isfinite(targets).flatten(1).all(-1)
    obs, targets, episodes = obs[finite_features], targets[finite_features], episodes[finite_features]
    support = {
        "episodes": int(completed.sum()),
        "invalid_episodes": int(invalid.sum()),
        "transitions": transition_count,
        "retained_samples": len(targets),
        "discarded_nonfinite_samples": int((~finite_features).sum()),
        "max_samples": max_samples,
        "cohorts": cohorts,
        "episode_length_min": int(lengths.min()),
        "episode_length_max": int(lengths.max()),
        "episode_return_min": float(totals[completed].min()) if bool(completed.any()) else None,
        "episode_return_max": float(totals[completed].max()) if bool(completed.any()) else None,
    }
    return obs, targets, episodes, support


def _calibration_metrics(critic, obs, targets, batch_size, device):
    squared_error, absolute_error, predictions = 0.0, 0.0, 0.0
    with torch.no_grad():
        for start in range(0, len(targets), batch_size):
            predicted = critic(obs[start:start + batch_size].to(device)).double().cpu()
            error = predicted - targets[start:start + batch_size].double()
            if not bool(torch.isfinite(error).all()):
                return {"mse": None, "rmse": None, "mae": None, "prediction_mean": None}
            squared_error += float(error.square().sum())
            absolute_error += float(error.abs().sum())
            predictions += float(predicted.sum())
    mse = squared_error / len(targets)
    return {"mse": mse, "rmse": math.sqrt(mse), "mae": absolute_error / len(targets),
            "prediction_mean": predictions / len(targets)}


def warm_start_physical_critic(
    runner,
    calibration_env,
    *,
    seed=0,
    max_samples=32768,
    epochs=30,
    batch_size=2048,
    learning_rate=1e-3,
    cohorts=2,
    max_steps=None,
    holdout_fraction=0.25,
):
    """Fit only the native critic before PPO, returning measured calibration data.

    Use a separate ``evaluation=True`` environment with train-split references.
    It must implement ``reset_cases`` and a finite-horizon done at its episode
    limit. The PPO algorithm/storage, training env and actor parameters are not
    used for optimization. Entire episodes are held out. A fit is accepted only
    when finite held-out MSE improves; otherwise the fresh zero head is restored
    and the report explicitly records the reinitialization fallback.
    """
    alg = runner.alg
    if not math.isclose(float(alg.gamma), 1.0, abs_tol=1e-12):
        raise ValueError("Physical critic calibration requires gamma=1 finite-horizon returns")
    if calibration_env is runner.env or getattr(calibration_env.inner, "evaluation", True) is False:
        raise ValueError("Critic calibration requires a separate evaluation environment on the train split")
    if max_samples < 4 or cohorts < 1 or epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Invalid critic calibration sample or optimization settings")
    if not 0 < holdout_fraction < 1:
        raise ValueError("Critic calibration holdout_fraction must be between zero and one")
    max_steps = int(calibration_env.max_episode_length if max_steps is None else max_steps)
    if max_steps < 1:
        raise ValueError("Critic calibration needs a positive finite episode limit")
    actor, critic = alg._raw_actor, alg._raw_critic
    device = next(critic.parameters()).device
    actor_state = {key: value.detach().clone() for key, value in actor.state_dict().items()}
    actor_modes = [(module, module.training) for module in actor.modules()]
    critic_modes = [(module, module.training) for module in critic.modules()]
    hidden = [(module, _clone_state(module.hidden_state)) for module in actor.modules()
              if hasattr(module, "hidden_state")]
    distributions = [(module, module._distribution) for module in actor.modules()
                     if hasattr(module, "_distribution")]
    # The zero head is also the fallback: old-value estimates cannot survive an
    # unsupported rollout, failed optimization, or failed held-out calibration.
    _zero_value_head(critic)
    initial = {key: value.detach().clone() for key, value in critic.state_dict().items()}
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        actor.eval()
        critic.eval()
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            with torch.inference_mode():
                obs, targets, episodes, support = _collect_realized_returns(
                    actor, critic, calibration_env, seed=seed, max_samples=max_samples,
                    cohorts=cohorts, max_steps=max_steps,
                )
            # Buffers allocated during inference must become ordinary tensors
            # before their vectors are consumed by autograd in the critic.
            obs, targets, episodes = obs.clone(), targets.clone(), episodes.clone()
            unique = episodes.unique()
            if len(unique) < 2 or len(targets) < 4:
                raise ValueError("Critic calibration needs samples from at least two finite complete episodes")
            generator = torch.Generator().manual_seed(seed + 1)
            unique = unique[torch.randperm(len(unique), generator=generator)]
            heldout_count = min(len(unique) - 1, max(1, round(len(unique) * holdout_fraction)))
            heldout = torch.isin(episodes, unique[:heldout_count])
            train = ~heldout
            train_obs, train_targets = obs[train], targets[train]
            heldout_obs, heldout_targets = obs[heldout], targets[heldout]
            before = _calibration_metrics(critic, heldout_obs, heldout_targets, batch_size, device)
            train_before = _calibration_metrics(critic, train_obs, train_targets, batch_size, device)
            report = {
                "status": "refitted", "gamma": 1.0, "bootstrap": "none; complete realized episode returns",
                "sampling_policy": "frozen stochastic current actor", "seed": seed,
                "support": {**support, "train_samples": int(train.sum()), "heldout_samples": int(heldout.sum()),
                            "train_episodes": len(unique) - heldout_count, "heldout_episodes": heldout_count},
                "targets": {"mean": float(targets.double().mean()), "std": float(targets.double().std(unbiased=False)),
                            "min": float(targets.min()), "max": float(targets.max()),
                            "nonzero_samples": int((targets.abs() > 1e-8).sum())},
                "heldout_before": before, "train_before": train_before,
                "epochs_requested": epochs, "epochs_completed": 0,
            }
            if not bool((train_targets.abs() > 1e-8).any()):
                report["status"] = "reinitialized_no_return_signal"
            else:
                optimizer = torch.optim.Adam(critic.parameters(), lr=learning_rate)
                scale = max(1.0, float(train_targets.double().square().mean().sqrt()))
                best_train_mse = train_before["mse"]
                best = initial
                try:
                    for epoch in range(epochs):
                        order = torch.randperm(len(train_targets), generator=generator)
                        for start in range(0, len(order), batch_size):
                            batch = order[start:start + batch_size]
                            predicted = critic(train_obs[batch].to(device))
                            target = train_targets[batch].to(device)
                            loss = ((predicted - target) / scale).square().mean()
                            if not bool(torch.isfinite(loss)):
                                raise FloatingPointError("nonfinite calibration loss")
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
                            optimizer.step()
                        report["epochs_completed"] = epoch + 1
                        train_metrics = _calibration_metrics(critic, train_obs, train_targets, batch_size, device)
                        if train_metrics["mse"] is None:
                            raise FloatingPointError("nonfinite calibration prediction")
                        if best_train_mse is None or train_metrics["mse"] < best_train_mse:
                            best_train_mse = train_metrics["mse"]
                            best = {key: value.detach().clone() for key, value in critic.state_dict().items()}
                    critic.load_state_dict(best)
                except (FloatingPointError, RuntimeError) as error:
                    critic.load_state_dict(initial)
                    report["status"] = "reinitialized_optimization_failure"
                    report["failure"] = str(error)
            candidate = _calibration_metrics(critic, heldout_obs, heldout_targets, batch_size, device)
            report["heldout_candidate"] = candidate
            if report["status"] == "refitted" and (
                candidate["mse"] is None or before["mse"] is None or candidate["mse"] >= before["mse"]
            ):
                critic.load_state_dict(initial)
                report["status"] = "reinitialized_no_heldout_improvement"
            report["heldout_after"] = _calibration_metrics(critic, heldout_obs, heldout_targets, batch_size, device)
            report["train_after"] = _calibration_metrics(critic, train_obs, train_targets, batch_size, device)
            report["accepted"] = report["status"] == "refitted"
            return report
    except BaseException:
        critic.load_state_dict(initial)
        raise
    finally:
        for parameter in critic.parameters():
            parameter.grad = None
            # A separate Adam fitted the critic. PPO must start with no moments
            # inherited from either the teacher or these calibration updates.
            alg.optimizer.state.pop(parameter, None)
        for module, state in hidden:
            module.hidden_state = state
        for module, distribution in distributions:
            module._distribution = distribution
        for module, training in actor_modes + critic_modes:
            module.training = training
        if any(not torch.equal(value, actor.state_dict()[key]) for key, value in actor_state.items()):
            actor.load_state_dict(actor_state)
            raise RuntimeError("Critic calibration changed the frozen actor or its normalizer")
