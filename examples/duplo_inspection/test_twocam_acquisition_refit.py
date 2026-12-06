# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for bounded sensor-only recurrent acquisition fitting."""

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.modules import EmpiricalNormalization, RNN
from torch import nn

from twocam_acquisition_refit import (
    AcquisitionReplay,
    _balanced_loss,
    collect_acquisition_replay,
    fit_acquisition_replay,
    merge_acquisition_replays,
    refit_acquisition_actor,
)
from twocam_progress_clock import CLOCK_DIM, ProgressClock


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class SensorActor(nn.Module):
    no_reference = True

    def __init__(self):
        super().__init__()
        self.normalizer = EmpiricalNormalization(2)
        self.encoder = nn.Linear(2, 4)
        self.rnn = RNN(4, 8, 1, "gru")
        self.head = nn.Linear(8, 6)

    def encode(self, obs):
        assert set(obs) == {"proprio", "heightmap", "wrist"}
        return self.encoder(self.normalizer(obs["proprio"]))

    def forward(self, obs):
        return self.head(self.rnn(self.encode(obs)).squeeze(0))

    def reset(self):
        self.rnn.reset()


class AcquisitionEnv:
    """World0 lifts, world1 only pinches; poison every post-done teacher label."""

    no_reference, teacher_timing, device, num_envs = True, "state", "cpu", 2

    def __init__(self):
        self.inner = SimpleNamespace(evaluation=True, refs=SimpleNamespace(clip_ids=("train0", "train1")))
        self.physics = SimpleNamespace(qpos=torch.zeros(2, 13))
        self.reset_cases(torch.arange(2), 0)

    def reset_cases(self, cases, seed):
        self.case_ids = cases.clone()
        self.t = 0
        self.inner.finished = torch.zeros(2, dtype=torch.bool)
        self.inner.contacts = torch.zeros(2, 3, dtype=torch.bool)
        self.physics.qpos.zero_()
        self.masks = []

    def get_observations(self):
        labels = torch.full((2, 6), .4 if self.t < 3 else .01)
        labels[self.inner.finished] = 1e8
        return {"proprio": torch.tensor([[self.t / 6, 0], [self.t / 6, 1]]),
                "heightmap": torch.zeros(2, 1), "wrist": torch.zeros(2, 1),
                "plan": torch.full((2, 33), 10000.), "clock": torch.full((2, 66), 10000.),
                "teacher": labels}

    def _step(self, action, teacher_mask):
        self.masks.append(teacher_mask.clone())
        self.t += 1
        self.inner.contacts[:, :2] = self.t >= 2
        held = torch.tensor([self.t >= 3, False])
        self.physics.qpos[0, 8] = .03 if self.t >= 3 else 0
        done = torch.tensor([False, self.t == 5])
        self.inner.finished |= done
        return self.get_observations(), torch.zeros(2), done, {"task_metrics": {"held": held}}


class ClockActor(SensorActor):
    progress_clock, clock_dim = True, CLOCK_DIM

    def __init__(self):
        super().__init__()
        self.encoded_clocks = []
        self.executed_clocks = []

    def encode(self, obs):
        assert set(obs) == {"proprio", "heightmap", "wrist", "clock"}
        self.encoded_clocks.append(obs["clock"].clone())
        sensors = {key: obs[key] for key in ("proprio", "heightmap", "wrist")}
        return super().encode(sensors) + obs["clock"][:, :4]

    def forward(self, obs):
        self.executed_clocks.append(obs["clock"].clone())
        return obs["clock"][:, :6]


class ClockEnv(AcquisitionEnv):
    def __init__(self):
        self.progress_clock = ProgressClock(self.num_envs, self.device)
        super().__init__()

    def reset_cases(self, cases, seed):
        super().reset_cases(cases, seed)
        self.progress_clock.reset(torch.arange(self.num_envs))
        self.actions = []

    def get_observations(self):
        obs = super().get_observations()
        obs["clock"] = self.progress_clock.features()
        return obs

    def _step(self, action, teacher_mask):
        self.actions.append(action.clone())
        self.progress_clock.update(torch.zeros(self.num_envs, 6))
        return super()._step(action, teacher_mask)


def test_opted_in_clock_reaches_cached_encoding_and_actual_corrective_execution():
    actor, env = ClockActor(), ClockEnv()
    replay = collect_acquisition_replay(actor, env, execution="student", max_decisions=6)
    assert replay.report["progress_clock"]
    assert len(actor.encoded_clocks) == len(actor.executed_clocks) == replay.report["decisions"]
    for encoded, executed, command in zip(actor.encoded_clocks, actor.executed_clocks, env.actions):
        torch.testing.assert_close(encoded, executed)
        torch.testing.assert_close(command, encoded[:, :6])
    assert not torch.equal(actor.encoded_clocks[0], actor.encoded_clocks[-1])


def test_legacy_actor_keeps_clock_free_inputs_even_when_public_clock_is_available():
    actor, env = SensorActor(), ClockEnv()
    replay = collect_acquisition_replay(actor, env, execution="student", max_decisions=6)
    # SensorActor.encode asserts that clock, plan and teacher keys are absent.
    assert not replay.report["progress_clock"]


def test_reference_clock_without_public_progress_producer_cannot_enter_opted_in_actor():
    actor, env = ClockActor(), AcquisitionEnv()
    assert torch.all(env.get_observations()["clock"] == 10000.)
    with pytest.raises(ValueError, match="public progress clock"):
        collect_acquisition_replay(actor, env, execution="student", max_decisions=6)
    assert not actor.encoded_clocks and not actor.executed_clocks


def test_real_vision_actor_uses_public_clock_and_ignores_private_reference_timing():
    from twocam_distill import VisionDistillEnv, VisionStudent

    class VisionClockEnv(ClockEnv):
        def get_observations(self):
            obs = super().get_observations()
            obs["proprio"] = obs["proprio"].repeat(1, 9)
            obs["heightmap"] = torch.zeros(2, 6, 16, 16, dtype=torch.uint8)
            obs["wrist"] = torch.zeros(2, 3, 16, 16, dtype=torch.uint8)
            obs["clock"] = VisionDistillEnv.clock_features(self)
            return obs

    torch.manual_seed(27)
    env = VisionClockEnv()
    env.task_time = torch.ones(2)
    obs = env.get_observations()
    actor = VisionStudent(obs, hidden=8, no_reference=True, heightmap_source="rgb", progress_clock=True).eval()
    with torch.no_grad():
        expected = actor.encode(obs)
        env.task_time += 10000
        env.inner.frame = torch.full((2,), 100000)
        changed = env.get_observations()
        changed["plan"] *= -1000
        changed["teacher"] *= 1000
        torch.testing.assert_close(actor.encode(changed), expected, rtol=0, atol=0)
    replay = collect_acquisition_replay(actor, env, execution="student", max_decisions=6)
    torch.testing.assert_close(replay.features[0], expected, rtol=0, atol=0)
    assert replay.report["progress_clock"]


@pytest.mark.parametrize("fault", ["missing_clock", "wrong_observation_shape", "wrong_actor_shape"])
def test_opted_in_actor_rejects_incompatible_clock_observation(fault):
    class BadClockEnv(ClockEnv):
        def get_observations(self):
            obs = super().get_observations()
            if fault == "missing_clock":
                del obs["clock"]
            elif fault == "wrong_observation_shape":
                obs["clock"] = obs["clock"][:, :-1]
            return obs

    actor, env = ClockActor(), BadClockEnv()
    if fault == "wrong_actor_shape":
        actor.clock_dim = CLOCK_DIM - 1
    with pytest.raises(ValueError, match="clock"):
        collect_acquisition_replay(actor, env, max_decisions=6)
    assert not actor.encoded_clocks


def test_deployment_collection_uses_sensors_and_real_lift_dwell_and_masks_terminals():
    actor, env = SensorActor(), AcquisitionEnv()
    actor.rnn.hidden_state = torch.randn(1, 7, 8)
    hidden = actor.rnn.hidden_state
    actor.encoder.eval()
    modes = [module.training for module in actor.modules()]
    before = {key: value.clone() for key, value in actor.state_dict().items()}
    replay = collect_acquisition_replay(actor, env, max_decisions=8, case_offset=9)
    assert replay.report["pinched"] == 2 and replay.report["acquired"] == 1
    assert replay.report["first_acquisition_decisions"] == [5, -1]
    assert replay.report["samples"] == 5 and replay.valid[:, 0].all() and not replay.valid[:, 1].any()
    assert not replay.report["deployment_profile_certified"]
    assert not any(bool(mask.any()) for mask in env.masks)
    assert env.case_ids.tolist() == [9, 10]
    assert actor.rnn.hidden_state is hidden
    assert modes == [module.training for module in actor.modules()]
    assert all(torch.equal(before[key], value) for key, value in actor.state_dict().items())


def test_corrective_rollout_keeps_failed_states_but_excludes_post_terminal_labels():
    actor, env = SensorActor(), AcquisitionEnv()
    replay = collect_acquisition_replay(actor, env, execution="student", max_decisions=9)
    assert replay.report["samples"] == 10
    assert float(replay.labels[replay.valid].max()) < 1
    assert not any(bool(mask.any()) for mask in env.masks)
    env.inner.evaluation = False
    with pytest.raises(ValueError, match="autoresets"):
        collect_acquisition_replay(actor, env)


def test_active_labels_keep_half_the_objective_despite_many_stationary_duplicates():
    prediction = torch.zeros(1001, 1)
    target = torch.zeros_like(prediction)
    target[0] = 1
    valid = torch.ones(1001, dtype=torch.bool)
    moving = torch.zeros_like(valid)
    moving[0] = True
    assert _balanced_loss(prediction, target, valid, moving) == .5


def test_merging_keeps_episode_start_separate_and_pads_only_invalid_samples():
    short = AcquisitionReplay(torch.ones(2, 1, 4), torch.ones(2, 1, 6),
                              torch.ones(2, 1, dtype=torch.bool), torch.ones(2, 1, dtype=torch.bool), {})
    long = AcquisitionReplay(torch.full((4, 2, 4), 2.), torch.zeros(4, 2, 6),
                             torch.ones(4, 2, dtype=torch.bool), torch.zeros(4, 2, dtype=torch.bool), {})
    combined = merge_acquisition_replays(short, long)
    assert combined.features.shape == (4, 3, 4)
    assert combined.valid.sum() == 10
    assert not combined.valid[2:, 0].any()
    assert combined.features[0, :, 0].tolist() == [1, 2, 2]


def test_cached_replay_clock_contract_must_match_actor_and_other_replays():
    legacy = collect_acquisition_replay(SensorActor(), AcquisitionEnv(), max_decisions=6)
    clocked = collect_acquisition_replay(ClockActor(), ClockEnv(), max_decisions=6)
    with pytest.raises(ValueError, match="progress-clock contract"):
        fit_acquisition_replay(ClockActor(), legacy, epochs=1)
    with pytest.raises(ValueError, match="progress-clock contracts"):
        merge_acquisition_replays(legacy, clocked)
    combined = merge_acquisition_replays(clocked, clocked)
    assert combined.report["progress_clock"]


def test_recurrent_refit_learns_delayed_motion_without_changing_encoders_or_normalization():
    torch.manual_seed(18)
    actor = SensorActor()
    # Identical sensor features require remembering the preceding physical dwell.
    features = torch.ones(12, 3, 4)
    labels = torch.zeros(12, 3, 6)
    labels[5:] = .6
    valid = torch.ones(12, 3, dtype=torch.bool)
    moving = labels.abs().amax(-1) > .03
    replay = AcquisitionReplay(features, labels, valid, moving, {})
    frozen = {key: value.clone() for key, value in actor.state_dict().items()
              if key.startswith(("encoder.", "normalizer."))}
    hidden = torch.randn(1, 7, 8)
    actor.rnn.hidden_state = hidden
    report = fit_acquisition_replay(actor, replay, epochs=45, block_length=4, lr=.005)
    assert report["loss_after"] < .15 * report["loss_before"]
    assert actor.rnn.hidden_state is hidden
    assert all(torch.equal(value, actor.state_dict()[key]) for key, value in frozen.items())


@pytest.mark.parametrize("scores", [(.5, .25), (0., 0.), (.5, float("nan"))])
def test_combined_fit_restores_original_without_strict_physical_validation_gain(scores):
    torch.manual_seed(11)
    actor, env = SensorActor(), AcquisitionEnv()
    before = {key: value.clone() for key, value in actor.state_dict().items()}
    scores = iter(scores)
    report = refit_acquisition_actor(actor, env, epochs=2, max_decisions=6, validate=lambda _: next(scores))
    assert report["status"] == "rejected_restored_original"
    assert all(torch.equal(before[key], value) for key, value in actor.state_dict().items())


def test_evaluation_label_suppression_is_temporarily_disabled_and_restored():
    class SuppressedLabelsEnv(AcquisitionEnv):
        label_steps = 0
        common_step_counter = 100

        def _label(self):
            self.label_enabled = self.common_step_counter < self.label_steps

        def get_observations(self):
            self._label()
            obs = super().get_observations()
            if not self.label_enabled:
                obs["teacher"] = torch.zeros(2, 6)
            return obs

        def _step(self, action, teacher_mask):
            self.common_step_counter += 1
            return super()._step(action, teacher_mask)

    actor, env = SensorActor(), SuppressedLabelsEnv()
    replay = collect_acquisition_replay(actor, env, max_decisions=6)
    assert float(replay.labels[replay.valid].max()) == pytest.approx(.4)
    assert env.label_steps == 0 and not env.label_enabled


def test_corrective_regression_keeps_the_earlier_physically_better_fit(monkeypatch):
    actor, env = SensorActor(), AcquisitionEnv()
    stages = []

    def controlled_fit(model, replay, **_kwargs):
        stages.append(len(stages) + 1)
        with torch.no_grad():
            model.head.bias.fill_(stages[-1])
        return {"status": "fitted"}

    monkeypatch.setattr("twocam_acquisition_refit.fit_acquisition_replay", controlled_fit)
    scores = iter([0., .5, .25])
    report = refit_acquisition_actor(actor, env, epochs=2, max_decisions=6, correction_rounds=1,
                                     validate=lambda _: next(scores))
    assert report["status"] == "accepted" and report["selected_fit_stage"] == "demonstration_fit"
    assert report["selected_acquisition_score"] == .5
    assert torch.all(actor.head.bias == 1)
