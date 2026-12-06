# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the deterministic-to-Gaussian recurrent PPO handoff."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import numpy as np
import torch
from mjlab.rl.distill_ppo_runner import MjlabDistillPpoRunner
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from twocam_distill import VisionStudent
from twocam_ppo import RecoveryEnv, actor_inputs, default_training_worlds, runner_config, wait_for_distillation


@pytest.mark.parametrize("train_clips,worlds", ((192, 384), (961, 2048)))
def test_bank_chooses_native_paired_worlds_without_counting_eval_clips(tmp_path, train_clips, worlds):
    bank = tmp_path / "ref.npz"
    np.savez(bank, split=np.array(["train"] * train_clips + ["eval"] * 236))
    assert default_training_worlds(bank, 32) == worlds


def test_pickup_gate_keeps_lazy_simulator_buffers_writable_for_following_refit():
    from twocam_hover_check import measure_acquisition

    idle = torch.zeros(1, dtype=torch.bool)
    inner = SimpleNamespace(evaluation=True, finished=idle.clone(), start_achieved_offset=torch.zeros(1, 3))
    physics = SimpleNamespace(tip_midpoint=torch.zeros(1, 3), qpos=torch.zeros(1, 6))
    env = SimpleNamespace(inner=inner, device="cpu", num_envs=1, physics=physics, scale=torch.ones(6),
                          label_steps=7, common_step_counter=0, last_target=torch.zeros(1, 6), max_episode_length=1)
    images = {"heightmap": torch.zeros(1, 6, 2, 2), "wrist": torch.zeros(1, 3, 2, 2)}
    env.get_observations = lambda: images

    def reset(cases, seed, *, camera_seed):
        # mjlab also materializes tensor views on the first physics reset.
        physics.mass = torch.ones(1)
        inner.finished.zero_()

    def parked(action, teacher_mask):
        assert teacher_mask is None and torch.equal(action, env.last_target)
        inner.finished.fill_(True)
        metrics = dict.fromkeys(("milestone_first_pinch", "milestone_lifted", "complete", "wrong_grip_seen"), idle)
        return images, torch.zeros(1), inner.finished, {"task_metrics": {**metrics, "truncated": inner.finished}}

    env.reset_cases, env._step = reset, parked
    result = measure_acquisition(env, driver="park", seed=1, decisions=1)
    physics.mass.zero_()
    assert env.label_steps == 7 and result["mean_return"] == 0
    assert result["clean_lifts"] == 0 and result["timeouts"] == 1


@pytest.mark.parametrize("with_clock,reference_free,physical,progress_clock", [
    (False, False, False, False), (True, False, False, False), (True, True, False, False),
    (True, True, True, False), (True, True, True, True),
])
def test_native_runner_loads_student_and_critic_and_updates_across_episode_boundaries(
    tmp_path, with_clock, reference_free, physical, progress_clock,
):
    torch.manual_seed(23)
    n = 4
    obs = TensorDict(
        {
            "proprio": torch.randn(n, 18),
            "plan": torch.randn(n, 33),
            "heightmap": torch.randint(256, (n, 6, 16, 16), dtype=torch.uint8),
            "wrist": torch.randint(256, (n, 3, 16, 16), dtype=torch.uint8),
            "critic": torch.randn(n, 10),
            "teacher": torch.randn(n, 6),
        },
        batch_size=[n],
    )
    env = SimpleNamespace(num_envs=n, num_actions=6, cfg={}, common_step_counter=0, get_observations=lambda: obs)
    env.unwrapped = env
    args = SimpleNamespace(
        epochs=1,
        minibatches=2,
        lr=3e-5,
        kickstart_updates=1,
        steps=4,
        init_std=0.08,
        eval_every=1,
        teacher_checkpoint=tmp_path / "teacher.pt",
    )
    args.no_reference, args.heightmap_source = reference_free, "rgb" if reference_free else "depth"
    args.progress_clock = progress_clock
    args.reward_mode = "milestone" if physical else "tracking"
    if reference_free:
        obs["clock"] = torch.randn(n, 66)
    student = VisionStudent(obs, hidden=8, no_reference=reference_free, heightmap_source=args.heightmap_source,
                            progress_clock=progress_clock)
    student.update_normalization(obs)
    if with_clock and not reference_free:  # A saved stage-1 model predates this deployment observation.
        obs["clock"] = torch.randn(n, 16)
    cfg = runner_config(args, 8, 1.0 if physical else 0.997, actor_inputs(obs))
    donor_obs = obs.clone()
    if physical:
        donor_obs["critic"] = donor_obs["critic"][:, :7]
        expected = ("proprio", "heightmap", "wrist", "clock") if progress_clock else ("proprio", "heightmap", "wrist")
        assert tuple(cfg["obs_groups"]["actor"]) == expected
    donor = MLPModel(donor_obs, cfg["obs_groups"], "critic", 1, hidden_dims=[128, 128], activation="elu")
    torch.save({"critic_state_dict": donor.state_dict()}, args.teacher_checkpoint)
    path = tmp_path / "student.pt"
    torch.save(
        {
            "student_state_dict": student.state_dict(),
            "teacher_state_dict": {},
            "iter": 799,
            "infos": {"env_state": {"common_step_counter": 19200}},
        },
        path,
    )
    runner = MjlabDistillPpoRunner(env, cfg, str(tmp_path), "cpu")
    runner.load(str(path))
    alg = runner.alg
    assert runner.current_learning_iteration == env.common_step_counter == 0
    if physical:
        assert alg.critic_initialization["padded_input_features"] == 3
        assert torch.count_nonzero(alg.critic(obs)) == 0
    else:
        torch.testing.assert_close(alg.critic(obs), donor(obs), rtol=0, atol=0)
    with torch.no_grad():
        for _ in range(2):
            torch.testing.assert_close(alg.actor(obs), student(obs), rtol=0, atol=1e-7 if with_clock else 0)
        if progress_clock:
            altered = obs.clone()
            altered["clock"].zero_()
            assert not torch.equal(alg.actor.encode(obs), alg.actor.encode(altered))
    alg.actor.reset()
    student.reset()
    for update in range(2):
        with torch.inference_mode():
            for i in range(args.steps):
                alg.act(obs)
                done = torch.tensor([i == 1, False, i == 0, False])
                alg.process_env_step(obs, torch.arange(n, dtype=torch.float), done, {})
            alg.compute_returns(obs)
            batch = next(alg.storage.recurrent_mini_batch_generator(1, 1))
            labels = alg.teacher(batch.observations, masks=batch.masks)
            torch.testing.assert_close(labels, obs["teacher"].expand(args.steps, -1, -1))
            assert labels.shape == batch.actions.shape
        losses = alg.update()
        assert all(torch.isfinite(torch.tensor(x)) for x in losses.values())
        assert losses["kickstart_coef"] == pytest.approx(0.02 if update == 0 else 0)
    assert not torch.equal(alg.actor.rnn.rnn.weight_ih_l0, student.rnn.rnn.weight_ih_l0)
    assert torch.equal(alg.actor.normalizer.count, student.normalizer.count)
    saved = alg.save()
    assert "actor_state_dict" in saved and saved["num_updates"] == 2
    with pytest.raises(RuntimeError, match="Missing key"):
        broken = {k: v for k, v in student.state_dict().items() if k != "head.2.weight"}
        alg.load({"student_state_dict": broken, "teacher_state_dict": {}}, None, True)


def test_approach_potential_follows_the_actual_target():
    xyz = torch.tensor([[0.2, -0.02, 0.01]])
    actual = SimpleNamespace(tip_midpoint=xyz + torch.tensor([[0.0, 0.0, 0.03]]), brick_xyz=xyz.clone())
    env = SimpleNamespace(
        clip=torch.tensor([0]),
        frame=torch.tensor([0]),
        refs=SimpleNamespace(
            tip_midpoint=actual.tip_midpoint.view(1, 1, 3).clone(),
            qpos=torch.cat((torch.zeros(1, 1, 6), xyz.view(1, 1, 3)), -1),
        ),
    )
    wrapper = SimpleNamespace(inner=env, physics=actual)
    ideal = RecoveryEnv._alignment(RecoveryEnv.approach_error(wrapper))
    actual.brick_xyz[:, 1] += 0.006
    assert RecoveryEnv._alignment(RecoveryEnv.approach_error(wrapper)) < ideal
    actual.tip_midpoint[:, 1] += 0.006
    torch.testing.assert_close(RecoveryEnv._alignment(RecoveryEnv.approach_error(wrapper)), ideal)


@pytest.mark.parametrize("finish", [True, False])
def test_handoff_requires_the_identified_runs_final_student_and_evaluation(tmp_path, monkeypatch, finish):
    script = tmp_path / "twocam_distill.py"
    script.write_text("import sys\nsys.stdin.read()\n")
    expected = tmp_path / "model_1.pt"
    with subprocess.Popen(
        [sys.executable, str(script), "train", "--output", str(tmp_path), "--updates", "2", "--eval-envs", "3"],
        stdin=subprocess.PIPE,
    ) as process:

        def finish_producer(_):
            torch.save({"iter": 1, "student_state_dict": {}}, expected)
            if finish:
                (tmp_path / "eval").mkdir()
                (tmp_path / "eval/eval_00001.json").write_text(json.dumps({"student": {"cases": 3}}))
            process.communicate()

        monkeypatch.setattr("twocam_ppo.time.sleep", finish_producer)
        with pytest.raises(ValueError, match="final checkpoint"):
            wait_for_distillation(process.pid, tmp_path / "model_0.pt")
        if finish:
            wait_for_distillation(process.pid, expected)
        else:
            with pytest.raises(FileNotFoundError):
                wait_for_distillation(process.pid, expected)
