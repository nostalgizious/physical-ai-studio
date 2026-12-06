# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The mixed-policy camera actor must never acquire a reference through observations."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from twocam_distill import (
    DELTA_SCALE,
    PLAN_DIM,
    RigMixedPolicyDistillation,
    VisionDistillEnv,
    VisionStudent,
    checkpoint_observation_config,
)
from twocam_play import Player, heightmap_panel


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class PrivateTask:
    """Only the physical layout colours are public to the observation reset path."""

    layout_colors = [("blue", "red"), ("green", "yellow")]

    def __getattr__(self, name):
        raise AssertionError(f"Student observation read privileged task field {name}")

    def reset_cases(self, cases, seed):
        pass


class SensorVision:
    def __init__(self, source):
        self.source = source
        self.gen = torch.Generator()
        channels = 6 if source == "rgb" else 4
        self.measured = torch.arange(1, channels + 1, dtype=torch.uint8)[None, :, None, None].expand(2, -1, 16, 16)
        self.colors = None

    def resample(self, ids):
        pass

    def set_layout_colors(self, ids, colors):
        self.colors = colors

    def render(self):
        pass

    def observe_map(self):
        return self.measured.clone()

    def wrist(self):
        return torch.full((2, 3, 16, 16), 27, dtype=torch.uint8)

    def blob(self, *_args):
        raise AssertionError("No-reference observations attempted to render a reference cue")


def sensor_env(source):
    env = object.__new__(VisionDistillEnv)
    env.no_reference, env.heightmap_source = True, source
    env.progress_clock = None
    env.device, env.num_envs = "cpu", 2
    env.inner, env.vision = PrivateTask(), SensorVision(source)
    env.physics = SimpleNamespace(qpos=torch.arange(12).reshape(2, 6).float() / 100,
                                  qvel=torch.zeros(2, 6))
    env.scale = torch.tensor(DELTA_SCALE)
    env.last_target = torch.zeros(2, 6)
    env.hover_xy = torch.full((2, 2), 100.0)
    env.plan_keep, env.task_time = torch.ones(2), torch.full((2,), 17.0)
    env.plan_drop, env.drop_ramp = 0.0, (0.0, 0.4)
    env.lag, env.advance = torch.zeros(2), torch.zeros(2)
    env.view_run, env.view_held = torch.zeros(2, 6), torch.zeros(2, 6, dtype=torch.bool)
    env.images = {"heightmap": torch.full((2, 6, 16, 16), 255, dtype=torch.uint8),
                  "wrist": torch.full((2, 3, 16, 16), 255, dtype=torch.uint8)}
    env._label_delta = torch.zeros(2, 6)
    env._label = lambda: None  # Teacher labels are private and outside this sensor contract.
    return env


@pytest.mark.parametrize("source", ["depth", "rgb"])
def test_first_observation_partial_autoreset_and_paired_reset_never_read_reference(source):
    env = sensor_env(source)
    ids = torch.arange(2)
    env._new_episodes(ids)
    env._cameras()
    first = env.get_observations()
    assert not bool(first["plan"].any())
    assert not bool(first["clock"].any())
    assert not bool(env.hover_xy.any())
    assert not bool(env.task_time.any())
    assert not bool(env.plan_keep.any())
    torch.testing.assert_close(first["heightmap"][:, :4], env.vision.measured[:, :4])
    if source == "depth":
        assert not bool(first["heightmap"][:, 4:].any())
    else:
        torch.testing.assert_close(first["heightmap"], env.vision.measured)
        assert env.vision.colors == PrivateTask.layout_colors
    # An asynchronous train-mode autoreset clears only the new episode's cameras.
    env.task_time += 9
    env.plan_keep[:] = 1
    env._new_episodes(torch.tensor([1]))
    assert env.task_time[1] == env.plan_keep[1] == 0
    assert not bool(env.images["heightmap"][1].any())
    env._cameras()
    env.reset_cases(ids, seed=731)
    paired = env.get_observations()
    for key in ("proprio", "plan", "clock", "heightmap", "wrist"):
        torch.testing.assert_close(first[key], paired[key])


def actor_observation(*, clock=True):
    obs = TensorDict({
        "proprio": torch.randn(2, 18), "plan": torch.randn(2, PLAN_DIM),
        "heightmap": torch.randint(256, (2, 6, 16, 16), dtype=torch.uint8),
        "wrist": torch.randint(256, (2, 3, 16, 16), dtype=torch.uint8), "teacher": torch.randn(2, 6),
    }, batch_size=[2])
    if clock:
        obs["clock"] = torch.randn(2, 66)
    return obs


def test_public_clock_resets_at_handoff_without_reading_a_reference_frame():
    from twocam_progress_clock import ProgressClock

    env = sensor_env("rgb")
    env.progress_clock = ProgressClock(2, "cpu")
    env.progress_clock.update(env.physics.qvel)
    after_step = env.clock_features().clone()
    env._new_episodes(torch.tensor([0]))
    assert env.progress_clock.elapsed_s.tolist() == pytest.approx([0, 0.08])
    torch.testing.assert_close(env.clock_features()[1], after_step[1])
    assert not torch.equal(env.clock_features()[0], after_step[0])


@pytest.mark.parametrize("source", ["depth", "rgb"])
def test_actor_ignores_privileged_fields_even_if_caller_supplies_them(source):
    torch.manual_seed(5)
    obs = actor_observation()
    actor = VisionStudent(obs, hidden=8, no_reference=True, heightmap_source=source).eval()
    baseline = actor.encode(obs)
    changed = obs.clone()
    changed["plan"][:] = 1e6
    changed["clock"][:] = 1e6
    changed["teacher"][:] = 1e6
    if source == "depth":
        changed["heightmap"][:, 4:] = 0
    torch.testing.assert_close(baseline, actor.encode(changed), rtol=0, atol=0)
    # Neither plan nor clock needs to exist at the inference boundary after construction.
    sensors = {key: changed[key] for key in ("proprio", "heightmap", "wrist")}
    torch.testing.assert_close(baseline, actor.encode(sensors), rtol=0, atol=0)
    if source == "rgb":
        changed["heightmap"][:, 4:] = 0
        assert not torch.equal(baseline, actor.encode(changed))


def test_old_clockless_weights_warm_start_sensor_only_mixed_policy_and_update_across_resets():
    torch.manual_seed(8)
    obs = actor_observation()
    donor = VisionStudent(actor_observation(clock=False), hidden=8)
    cfg = {
        "num_steps_per_env": 4,
        "student": {"hidden": 8, "no_reference": True, "heightmap_source": "rgb"},
        "algorithm": {"max_iterations": 2, "num_learning_epochs": 1, "gradient_length": 2,
                      "mixed_policy_collection": {"enabled": True, "p_start": 0.5, "p_end": 0.5,
                                                  "resample_mode": "episode"}},
    }
    alg = RigMixedPolicyDistillation.construct_algorithm(obs, SimpleNamespace(num_envs=2, num_actions=6), cfg, "cpu")
    alg.student.load_weights(donor.state_dict())
    assert torch.count_nonzero(alg.student.vec_mlp[0].weight[:, -66:]) == 0
    before = alg.student.head[-1].weight.detach().clone()
    # Deterministically exercise teacher-driven and student-driven episodes.
    alg.execute_teacher_mask[:] = torch.tensor([True, False])
    alg._needs_mask_resample[:] = False
    for i in range(4):
        with torch.no_grad():
            actions = alg.act(obs)
        if i == 0:
            torch.testing.assert_close(actions[0], obs["teacher"][0])
        alg.process_env_step(obs, torch.zeros(2), torch.tensor([i == 1, i == 2]), {})
    losses = alg.update()
    assert np.isfinite(losses["behavior"])
    assert np.isfinite(losses["distillation/loss_teacher_executed"])
    assert np.isfinite(losses["distillation/loss_student_executed"])
    assert not torch.equal(before, alg.student.head[-1].weight)
    assert alg.student.no_reference
    assert alg.student.normalizer.count > 0


def test_checkpoint_contract_and_viewer_recover_sensor_source_without_cues(tmp_path):
    saved = {"infos": {"no_reference": True, "heightmap_source": "rgb", "camera_every": 2}}
    contract = checkpoint_observation_config(saved, {"no_reference": "False", "heightmap_source": "depth"})
    assert contract["no_reference"] is True
    assert contract["heightmap_source"] == "rgb"
    assert contract["camera_every"] == 2
    assert checkpoint_observation_config({})["heightmap_source"] == "depth"
    # Loading a flagged checkpoint must also enforce its contract on the live actor.
    player = object.__new__(Player)
    player.td = SimpleNamespace(checkpoint_observation_config=checkpoint_observation_config)
    player.args = SimpleNamespace(device="cpu", no_reference=False, heightmap_source=None)
    player.rig = {}
    player.env = SimpleNamespace(heightmap_source="rgb", no_reference=False, camera_every=1, progress_clock=None)
    player.student = VisionStudent(actor_observation(), hidden=8, heightmap_source="rgb")
    path = tmp_path / "model_0.pt"
    torch.save({**saved, "student_state_dict": player.student.state_dict()}, path)
    player._load_student(path)
    assert player.env.no_reference and player.student.no_reference
    assert player.env.plan_drop == 1
    assert player.env.camera_every == 2
    hm = np.zeros((6, 16, 16), dtype=np.uint8)
    hm[1] = 255
    hm[4:] = 99
    panel = heightmap_panel(hm, scale=1, source="rgb", no_reference=True)
    assert panel.shape == (34, 34, 3)
    assert np.all(panel[-1, :16] == 99)
