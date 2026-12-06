# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Recovery comparisons must stay paired and preserve the running learner."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from examples.duplo_inspection.twocam_recovery import RecoveryEvaluator, configure_starts, spread_case_ids


@dataclass(frozen=True)
class StartCfg:
    frames_per_action: int = 1
    start_xy_m: float = 0.003
    start_dz_m: float = 0.012
    frame0_probability: float = 0.65
    spawn_y_m: float = 0.008


class TinyStudent(nn.Module):
    def __init__(self, succeeds):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(float(succeeds)))
        self.rnn = nn.Module()
        self.rnn.hidden_state = torch.tensor([123.0], requires_grad=True)
        self.calls = 0

    def reset(self):
        if self.rnn.hidden_state is not None:
            self.rnn.hidden_state.zero_()

    def forward(self, obs, stochastic_output=False):
        assert not stochastic_output
        self.calls += 1
        self.rnn.hidden_state = torch.ones(1)
        return self.weight.expand(len(obs["heightmap"]), 1)


class TinyEnv:
    def __init__(self):
        self.num_envs, self.device, self.max_episode_length = 3, "cpu", 4
        refs = SimpleNamespace(
            clip_ids=("heldout-a", "heldout-b"),
            phase_features=torch.tensor([[True, False, False]]),
            contacts=torch.tensor([True, True, False]).expand(2, 5, 3),
            phase=torch.zeros(2, 5, dtype=torch.long),
            terminal=torch.tensor([4, 4]),
        )
        self.inner = SimpleNamespace(settings=StartCfg(), cfg=StartCfg(), evaluation=True, refs=refs)
        self.cfg = self.inner.cfg
        self.resets = 0

    def reset_cases(self, cases, seed, *, camera_seed):
        self.resets += 1
        inner = self.inner
        inner.clip = cases % 2
        inner.start_frame = torch.zeros(3, dtype=torch.long)
        inner.frame = inner.start_frame.clone()
        inner.finished = torch.zeros(3, dtype=torch.bool)
        inner.layout_seeds = cases + seed
        inner.initially_blocked = torch.zeros(3, dtype=torch.bool)
        inner.start_commanded_offset = torch.tensor([0.9, 0.9, 0.8])[None] * torch.tensor([
            inner.settings.start_xy_m,
            inner.settings.start_xy_m,
            inner.settings.start_dz_m,
        ])
        inner.start_commanded_offset = inner.start_commanded_offset.expand(3, 3).clone()
        inner.start_achieved_offset = inner.start_commanded_offset * 0.95
        # Deliberately default torch RNG, as well as an explicit camera generator.
        self.image = torch.randint(256, (3, 1, 2, 2), dtype=torch.uint8)
        self.camera_generator = torch.Generator().manual_seed(camera_seed)

    def get_observations(self):
        return {"heightmap": self.image, "wrist": self.image}

    def approach_error(self):
        return self.inner.start_achieved_offset

    def step(self, actions):
        inner = self.inner
        inner.frame += 1
        good = actions[:, 0] > 0.5
        end = inner.frame >= 4
        inner.finished |= end
        self.image = torch.randint(256, (3, 1, 2, 2), generator=self.camera_generator, dtype=torch.uint8)
        metrics = {
            "complete": good & end,
            "held": good,
            "expected_held": torch.ones(3, dtype=torch.bool),
            "released_supported": ~good,
            "expected_released": torch.zeros(3, dtype=torch.bool),
            "wrong_grip": torch.zeros(3, dtype=torch.bool),
            "wrong_grip_seen": torch.zeros(3, dtype=torch.bool),
            "position_error_m": torch.where(good, 0.01, 0.10),
            "rotation_error_rad": torch.zeros(3),
            "stable": torch.ones(3),
            "approach_error_xy_m": torch.zeros(3),
        }
        return self.get_observations(), torch.zeros(3), end, {"task_metrics": metrics}


def test_train_changes_only_hover_curriculum():
    nominal = StartCfg()
    train = configure_starts(nominal, "train")
    assert train.start_xy_m > nominal.start_xy_m
    assert train.start_dz_m > nominal.start_dz_m
    assert train.frame0_probability >= 0.8
    assert train.spawn_y_m == nominal.spawn_y_m
    with pytest.raises(ValueError):
        configure_starts(nominal, "bad")


def test_wide_donor_preserves_its_offset_range_and_paired_nominal_stays_close():
    wide = StartCfg(start_xy_m=0.020, start_dz_m=0.040)
    for profile in ("train", "offset"):
        cfg = configure_starts(wide, profile)
        assert (cfg.start_xy_m, cfg.start_dz_m) == (0.020, 0.040)
    near = configure_starts(wide, "nominal")
    assert (near.start_xy_m, near.start_dz_m) == (0.003, 0.012)


def test_small_wide_validation_samples_every_stratum_and_larger_suites_get_fresh_layout_ids():
    cases = spread_case_ids(236, 16, 123)
    assert cases == spread_case_ids(236, 16, 123)
    assert all(i * 236 // 16 <= case < (i + 1) * 236 // 16 for i, case in enumerate(cases))
    repeated = spread_case_ids(3, 8, 123)
    assert repeated[:6] == list(range(6)) and all(case >= 6 for case in repeated[6:])


def test_paired_evaluation_caches_baseline_and_preserves_training_state(tmp_path):
    baseline, candidate = TinyStudent(False), TinyStudent(True)
    saved_hidden = candidate.rnn.hidden_state
    saved_rng = torch.random.get_rng_state().clone()
    allocations = []

    def factory(profile):
        allocations.append(profile)
        return TinyEnv()

    evaluate = RecoveryEvaluator(factory, seed=17, case_count=10, output=tmp_path)
    first = evaluate(baseline, candidate, iteration=1)
    assert candidate.training and baseline.training
    assert candidate.rnn.hidden_state is saved_hidden
    assert candidate.rnn.hidden_state.item() == 123
    assert torch.equal(torch.random.get_rng_state(), saved_rng)
    assert first["profiles"]["offset"]["comparison"]["wins"] == 10
    assert first["evidence"]["recovery_gain_supported"]
    assert first["cross_profile_layout_matches"] == 10
    assert len(first["profiles"]["offset"]["candidate"]["per_case"]) == 10
    assert (tmp_path / "recovery_eval_1_seed17.json").is_file()
    baseline_calls = baseline.calls
    second = evaluate(baseline, candidate, iteration=2)
    assert baseline.calls == baseline_calls
    assert first["profiles"] == second["profiles"]
    assert allocations == ["nominal"]
    assert evaluate.env.inner.settings == StartCfg()
    evaluate(baseline, candidate, seed=18)
    assert baseline.calls > baseline_calls


def test_unchanged_policy_cannot_claim_recovery_gain():
    policy = TinyStudent(True)
    evaluate = RecoveryEvaluator(lambda profile: TinyEnv(), case_count=10)
    report = evaluate(policy, policy)
    assert report["profiles"]["offset"]["comparison"]["wins"] == 0
    assert not report["evidence"]["recovery_gain_supported"]


def test_physical_recovery_scores_faces_and_handoff_with_unrelated_reference():
    env = TinyEnv()
    env.reward_mode, env.teacher_timing = "milestone", "state"
    env.inner.refs.terminal[:] = 1000
    original_step = env.step

    def step(actions):
        obs, reward, done, extras = original_step(actions)
        m = extras["task_metrics"]
        good = actions[:, 0] > 0.5
        m.update(
            milestone_lifted=good & (env.inner.frame >= 2),
            milestone_handoff=good & done,
            milestone_setdown=good & (env.inner.frame >= 2),
            milestone_reacquired=good & done,
            milestone_face_mask=(good & done)[:, None].expand(-1, 5),
            failure=torch.zeros_like(done), truncated=~good & done,
        )
        m["position_error_m"].fill_(0.8)
        return obs, reward, done, extras

    env.step = step
    evaluator = RecoveryEvaluator(lambda profile: env, case_count=10)
    report = evaluator(TinyStudent(False), TinyStudent(True))
    offset = report["profiles"]["offset"]
    assert report["evidence"]["recovery_gain_supported"]
    assert offset["baseline"]["truncated_rate"] == 1
    assert offset["candidate"]["mean_inspected_faces"] == 5
    assert all(row["acquisition_deadline_decision"] is None for row in offset["candidate"]["per_case"])


def test_state_timing_credits_physical_pickup_after_nominal_deadline():
    env = TinyEnv()
    env.teacher_timing = "state"
    evaluate = RecoveryEvaluator(lambda profile: env, case_count=3, early_window_decisions=1)
    report = evaluate(TinyStudent(False), TinyStudent(True))
    for case in report["profiles"]["offset"]["candidate"]["per_case"]:
        assert case["first_acquisition_decision"] == 3
        assert case["early_acquisition"]
        assert case["acquisition_deadline_decision"] is None


def test_mismatched_camera_reset_is_rejected():
    env = TinyEnv()
    original_reset = env.reset_cases

    def broken_reset(cases, seed, *, camera_seed):
        original_reset(cases, seed, camera_seed=camera_seed)
        env.image = env.image + env.resets

    env.reset_cases = broken_reset
    evaluate = RecoveryEvaluator(lambda profile: env, case_count=3)
    with pytest.raises(RuntimeError, match="initial_camera_hash"):
        evaluate(TinyStudent(False), TinyStudent(True))


def test_acquisition_deadline_tracks_reference_and_precedes_release():
    contacts = torch.zeros(1, 301, 3, dtype=torch.bool)
    contacts[:, :231, 2] = True
    contacts[:, 231:260, :2] = True
    contacts[:, 260:, 2] = True
    refs = SimpleNamespace(terminal=torch.tensor([300]), contacts=contacts)
    evaluate = RecoveryEvaluator(lambda profile: None)
    timing = evaluate._acquisition_timing(refs, [0], 4)[0]
    assert timing["reference_acquisition_decision"] == 60
    assert timing["reference_first_release_decision"] == 65
    assert timing["acquisition_deadline_decision"] == 64


def test_preempted_validation_resumes_finished_case_batches_without_changing_pairs(tmp_path):
    broken = TinyEnv()
    original_reset = broken.reset_cases

    def preempt_second_batch(*args, **kwargs):
        if broken.resets == 1:
            raise RuntimeError("preempted")
        original_reset(*args, **kwargs)

    broken.reset_cases = preempt_second_batch
    context = {"objective_version": 2, "student_sha256": "fixed-baseline"}
    evaluator = RecoveryEvaluator(lambda profile: broken, seed=17, case_count=7, output=tmp_path,
                                  resume_context=context)
    with pytest.raises(RuntimeError, match="preempted"):
        evaluator(TinyStudent(False), TinyStudent(True), iteration=0)
    assert len(list(tmp_path.glob(".batches/**/*.json"))) == 1
    restored_env = TinyEnv()
    resumed = RecoveryEvaluator(lambda profile: restored_env, seed=17, case_count=7, output=tmp_path,
                                resume_context=context)
    report = resumed(TinyStudent(False), TinyStudent(True), iteration=0)
    assert restored_env.resets == 11  # Twelve controller/profile batches, one already committed.
    reference = RecoveryEvaluator(lambda profile: TinyEnv(), seed=17, case_count=7)(
        TinyStudent(False), TinyStudent(True), iteration=0,
    )
    assert report["profiles"] == reference["profiles"]
    assert report["evidence"] == reference["evidence"]
    # All durable batches can be reused in a fresh process with identical models.
    cached_env = TinyEnv()
    RecoveryEvaluator(lambda profile: cached_env, seed=17, case_count=7, output=tmp_path,
                      resume_context=context)(TinyStudent(False), TinyStudent(True), iteration=0)
    assert cached_env.resets == 0
    # An objective change cannot inherit old evidence, even with identical weights.
    new_env = TinyEnv()
    RecoveryEvaluator(lambda profile: new_env, seed=17, case_count=7, output=tmp_path,
                      resume_context={**context, "objective_version": 3})(
                          TinyStudent(False), TinyStudent(True), iteration=0,
                      )
    assert new_env.resets == 12
