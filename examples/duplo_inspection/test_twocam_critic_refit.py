# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for physical-return calibration before recurrent RGB PPO."""

from itertools import chain
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization, RNN
from rsl_rl.modules.distribution import GaussianDistribution
from tensordict import TensorDict
from torch import nn

from twocam_critic_refit import (
    _collect_realized_returns,
    initialize_refit_critic,
    warm_start_physical_critic,
)


@pytest.fixture(autouse=True)
def small_cpu_workload():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class SensorActor(nn.Module):
    """Small recurrent sensor policy with the real RSL-RL state contract."""

    def __init__(self):
        super().__init__()
        self.normalizer = EmpiricalNormalization(2)
        self.rnn = RNN(2, 4, 1, "gru")
        self.head = nn.Linear(4, 1)
        self.distribution = GaussianDistribution(1, init_std=0.03)

    def forward(self, obs, stochastic_output=False):
        # A privileged critic field exists but cannot enter this actor.
        latent = self.normalizer(obs["sensor"])
        mean = self.head(self.rnn(latent).squeeze(0))
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return mean

    def reset(self, dones=None):
        self.rnn.reset(dones)


class MixedLengthEnv:
    """Terminal obs/rewards are poisoned after done, including autoresets."""

    def __init__(self, *, zero_reward=False, autoreset=False, nonfinite_world=None):
        self.num_envs, self.num_actions = 4, 1
        self.max_episode_length = 5
        self.length = torch.tensor([2, 4, 3, 5])
        self.inner = SimpleNamespace(refs=SimpleNamespace(clip_count=3), evaluation=True)
        self.zero_reward, self.autoreset, self.nonfinite_world = zero_reward, autoreset, nonfinite_world
        self.reset_log = []
        self.reset_cases(torch.arange(self.num_envs), 0)

    def reset_cases(self, cases, seed):
        self.reset_log.append((cases.clone(), seed))
        self.t = torch.zeros(self.num_envs, dtype=torch.long)
        self.inner.finished = torch.zeros(self.num_envs, dtype=torch.bool)
        self.rate = torch.ones(self.num_envs)

    def get_observations(self):
        remaining = (self.length - self.t).float()
        critic = torch.stack((remaining, self.rate, self.t.float() / 5, self.t >= 2), -1)
        critic[self.inner.finished] = 10000
        return TensorDict({"sensor": torch.stack((self.t.float(), self.rate), -1), "critic": critic,
                           "camera": torch.zeros(self.num_envs, 3, 16, 16, dtype=torch.uint8)}, [self.num_envs])

    def step(self, action):
        assert action.shape == (self.num_envs, 1)
        old_finished = self.inner.finished.clone()
        self.t += 1
        done = (self.t >= self.length) & ~old_finished
        reward = self.rate.clone() * (0 if self.zero_reward else 1)
        reward[old_finished] = 10000
        if self.nonfinite_world is not None:
            reward[self.nonfinite_world] = float("nan")
        self.inner.finished |= done
        if self.autoreset:
            # A wrapper may expose the following episode's initial observation
            # in the same step that returns the terminal reward and done.
            self.t[done] = 0
        return self.get_observations(), reward, done, {"time_outs": done.clone()}


def make_runner(env):
    actor = SensorActor()
    actor.normalizer.update(torch.randn(12, 2))
    critic = MLPModel(env.get_observations(), {"critic": ["critic"]}, "critic", 1,
                      hidden_dims=[16, 16], activation="elu")
    alg = SimpleNamespace(
        actor=actor, _raw_actor=actor, critic=critic, _raw_critic=critic, gamma=1.0,
        num_updates=7, storage=SimpleNamespace(step=0),
        optimizer=torch.optim.Adam(chain(actor.parameters(), critic.parameters()), lr=3e-5),
    )
    return SimpleNamespace(alg=alg, env=SimpleNamespace(common_step_counter=193, sampler_calls=17))


@pytest.mark.parametrize("new_flags", [0, 5])
def test_hidden_transfer_pads_only_new_inputs_and_discards_teacher_value_head(new_flags):
    base = TensorDict({"critic": torch.randn(3, 6)}, [3])
    extended = TensorDict({"critic": torch.randn(3, 6 + new_flags)}, [3])
    donor = MLPModel(base, {"critic": ["critic"]}, "critic", 1, hidden_dims=[8, 8])
    critic = MLPModel(extended, {"critic": ["critic"]}, "critic", 1, hidden_dims=[8, 8])
    with torch.no_grad():
        donor.mlp[4].weight.fill_(9000)
        donor.mlp[4].bias.fill_(9000)
    saved = {key: value.clone() for key, value in donor.state_dict().items()}
    report = initialize_refit_critic(critic, {"critic_state_dict": saved})
    assert report["status"] == "hidden_transfer"
    assert report["padded_input_features"] == new_flags
    torch.testing.assert_close(critic.mlp[0].weight[:, :6], donor.mlp[0].weight)
    assert not bool(critic.mlp[0].weight[:, 6:].any())
    torch.testing.assert_close(critic.mlp[2].weight, donor.mlp[2].weight)
    assert not bool(critic.mlp[4].weight.any()) and not bool(critic.mlp[4].bias.any())
    torch.testing.assert_close(critic(extended), torch.zeros(3, 1))
    assert all(torch.equal(saved[key], value) for key, value in donor.state_dict().items())


def test_incompatible_or_nonfinite_backbone_gets_fresh_architecture_and_zero_head():
    env = MixedLengthEnv()
    runner = make_runner(env)
    critic = runner.alg.critic
    incompatible = MLPModel(env.get_observations(), {"critic": ["critic"]}, "critic", 1, hidden_dims=[7, 7])
    original = critic.mlp[0].weight.detach().clone()
    report = initialize_refit_critic(critic, incompatible.state_dict())
    assert report["status"] == "fresh_architecture"
    assert not torch.equal(original, critic.mlp[0].weight)
    state = {key: value.clone() for key, value in critic.state_dict().items()}
    state["mlp.0.weight"][0, 0] = float("nan")
    report = initialize_refit_critic(critic, state)
    assert report["status"] == "fresh_architecture"
    assert all(bool(torch.isfinite(value).all()) for value in critic.state_dict().values())
    assert not bool(critic.mlp[4].weight.any())


@pytest.mark.parametrize("autoreset", [False, True])
def test_realized_returns_obey_mixed_episode_boundaries_without_storing_camera_history(autoreset):
    env = MixedLengthEnv(autoreset=autoreset)
    runner = make_runner(env)
    with torch.inference_mode():
        observations, targets, episodes, support = _collect_realized_returns(
            runner.alg.actor, runner.alg.critic, env, seed=11, max_samples=100, cohorts=2, max_steps=5,
        )
    assert set(observations.keys()) == {"critic"}
    assert len(targets) == 2 * int(env.length.sum())
    torch.testing.assert_close(targets[:, 0], observations["critic"][:, 0])
    assert episodes.unique().tolist() == list(range(8))
    assert support["episodes"] == 8 and support["episode_length_max"] == 5
    assert float(targets.max()) == 5
    cases0, cases1 = env.reset_log[-2][0], env.reset_log[-1][0]
    assert set(cases0.tolist()).isdisjoint(cases1.tolist())


def test_critic_refit_improves_actual_heldout_error_and_preserves_frozen_actor_and_native_state():
    torch.manual_seed(3)
    env = MixedLengthEnv()
    runner = make_runner(env)
    actor, critic, optimizer = runner.alg.actor, runner.alg.critic, runner.alg.optimizer
    actor.rnn.hidden_state = torch.randn(1, 7, 4)  # Training worlds differ from calibration worlds.
    hidden_before = actor.rnn.hidden_state.clone()
    actor.distribution.update(torch.randn(7, 1))
    old_distribution = actor.distribution._distribution
    actor.rnn.eval()  # Preserve individual module modes, not just root.training.
    modes = [module.training for module in actor.modules()]
    actor_before = {key: value.clone() for key, value in actor.state_dict().items()}
    actor_parameter = next(actor.parameters())
    optimizer.state[actor_parameter] = {"marker": 19}
    for parameter in critic.parameters():
        optimizer.state[parameter] = {"old_teacher_moments": torch.ones_like(parameter)}
    rng_before = torch.random.get_rng_state().clone()
    report = warm_start_physical_critic(
        runner, env, seed=12, max_samples=100, epochs=100, batch_size=16, learning_rate=0.01, cohorts=3,
    )
    assert report["accepted"], report
    assert report["heldout_after"]["mse"] < report["heldout_before"]["mse"] * 0.1
    assert report["support"]["episodes"] == 12
    assert report["support"]["train_episodes"] + report["support"]["heldout_episodes"] == 12
    assert report["support"]["train_samples"] + report["support"]["heldout_samples"] == 42
    assert all(torch.equal(actor_before[key], value) for key, value in actor.state_dict().items())
    torch.testing.assert_close(actor.rnn.hidden_state, hidden_before)
    assert actor.distribution._distribution is old_distribution
    assert [module.training for module in actor.modules()] == modes
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert optimizer.state[actor_parameter] == {"marker": 19}
    assert all(parameter not in optimizer.state and parameter.grad is None for parameter in critic.parameters())
    assert runner.alg.num_updates == 7 and runner.alg.storage.step == 0
    assert runner.env.common_step_counter == 193 and runner.env.sampler_calls == 17


def test_stationary_zero_reward_has_honest_zero_calibration_and_valid_support():
    env = MixedLengthEnv(zero_reward=True)
    runner = make_runner(env)
    with torch.no_grad():
        runner.alg.critic.mlp[4].weight.fill_(10000)
        runner.alg.critic.mlp[4].bias.fill_(10000)
    report = warm_start_physical_critic(runner, env, seed=8, epochs=2)
    assert report["status"] == "reinitialized_no_return_signal"
    assert report["targets"]["nonzero_samples"] == 0
    assert report["support"]["episodes"] == 8
    assert report["heldout_before"]["mse"] == report["heldout_after"]["mse"] == 0
    assert not bool(runner.alg.critic.mlp[4].weight.any())


def test_nonfinite_episode_is_excluded_from_the_reported_finite_return_support():
    env = MixedLengthEnv(nonfinite_world=0)
    runner = make_runner(env)
    report = warm_start_physical_critic(runner, env, epochs=5, cohorts=2)
    assert report["support"]["invalid_episodes"] == 2
    assert report["support"]["episodes"] == 6
    assert report["support"]["retained_samples"] == 24
    assert report["heldout_after"]["mse"] is not None


def test_nonfinite_fit_restores_fresh_value_head_and_clears_native_critic_moments(monkeypatch):
    env = MixedLengthEnv()
    runner = make_runner(env)
    original_step = torch.optim.Adam.step

    def fail_step(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        with torch.no_grad():
            runner.alg.critic.mlp[4].bias.fill_(float("nan"))
        return result

    monkeypatch.setattr(torch.optim.Adam, "step", fail_step)
    report = warm_start_physical_critic(runner, env, epochs=3)
    assert report["status"] == "reinitialized_optimization_failure"
    assert report["heldout_after"]["mse"] == report["heldout_before"]["mse"]
    assert not bool(runner.alg.critic.mlp[4].weight.any())
    assert bool(torch.isfinite(runner.alg.critic.mlp[4].bias).all())
    assert not runner.alg.optimizer.state


def test_a_finite_fit_without_measured_improvement_uses_explicit_reinitialization_fallback(monkeypatch):
    env = MixedLengthEnv()
    runner = make_runner(env)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *_args, **_kwargs: None)
    report = warm_start_physical_critic(runner, env, epochs=3)
    assert report["status"] == "reinitialized_no_heldout_improvement"
    assert not report["accepted"]
    assert report["heldout_after"]["mse"] == report["heldout_before"]["mse"]
    assert not bool(runner.alg.critic.mlp[4].weight.any())


def test_truncated_collection_never_bootstraps_from_the_old_teacher_and_restores_actor():
    env = MixedLengthEnv()
    runner = make_runner(env)
    actor_before = {key: value.clone() for key, value in runner.alg.actor.state_dict().items()}
    with pytest.raises(ValueError, match="unfinished episodes"):
        warm_start_physical_critic(runner, env, max_steps=2)
    assert all(torch.equal(actor_before[key], value) for key, value in runner.alg.actor.state_dict().items())
    assert runner.alg.actor.rnn.hidden_state is None
    assert not bool(runner.alg.critic.mlp[4].weight.any())
    with pytest.raises(ValueError, match="gamma=1"):
        runner.alg.gamma = 0.997
        warm_start_physical_critic(runner, env)


def test_reservoir_capacity_bounds_samples_while_retaining_exact_returns():
    env = MixedLengthEnv()
    runner = make_runner(env)
    with torch.inference_mode():
        observations, targets, _, support = _collect_realized_returns(
            runner.alg.actor, runner.alg.critic, env, seed=4, max_samples=9, cohorts=10, max_steps=5,
        )
    assert support["transitions"] == 140 and len(targets) == 9
    torch.testing.assert_close(targets[:, 0], observations["critic"][:, 0])
