# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for delayed, measured-state teacher timing."""
from types import SimpleNamespace

import pytest
import torch

from twocam_teacher_progress import StateTeacherProgress


def task(worlds=2):
    states = 65
    qpos = torch.zeros(1, states, 13)
    qpos[..., 9] = 1
    # A real stable initial view, then translation, then a gripped final view.
    qpos[:, 12:41, 0] = torch.linspace(0, 1, 29)
    qpos[:, 41:, 0] = 1
    qpos[:, 12:41, 6] = torch.linspace(0, 0.10, 29)
    qpos[:, 41:, 6] = .10
    tip = qpos[..., 6:9].clone()
    phase = torch.zeros(1, states, dtype=torch.long)
    phase[:, 12:41] = 1
    phase[:, 41:] = 2
    contacts = torch.zeros(1, states, 3, dtype=torch.bool)
    contacts[:, :41, 2] = True
    contacts[:, 41:, :2] = True
    refs = SimpleNamespace(qpos=qpos, tip_midpoint=tip, phase=phase,
                           phase_names=("view_top_prepick", "move", "handoff"),
                           terminal=torch.tensor([states - 1]), contacts=contacts,
                           clip_count=1, state_count=states)
    physics = SimpleNamespace(qpos=qpos[:, 0].expand(worlds, -1).clone(),
                              qvel=torch.zeros(worlds, 12), tip_midpoint=torch.zeros(worlds, 3))
    env = SimpleNamespace(refs=refs, physics=physics, device="cpu", frame=torch.zeros(worlds, dtype=torch.long),
                          clip=torch.zeros(worlds, dtype=torch.long), contacts=contacts[:, 0].expand(worlds, -1).clone())
    return env, StateTeacherProgress(env)


def measure(env, world, frame):
    env.physics.qpos[world] = env.refs.qpos[0, frame]
    env.physics.tip_midpoint[world] = env.refs.tip_midpoint[0, frame]
    env.contacts[world] = env.refs.contacts[0, frame]


def test_off_path_stationary_hardware_delays_only_its_own_world_then_recovers():
    env, progress = task()
    live = torch.ones(2, dtype=torch.bool)
    # Hold world 1 off the path for longer than the former lag budget. World 0
    # really reaches and dwells at the initial pose, so only it may progress.
    env.physics.qpos[1, :6] += .4
    env.physics.tip_midpoint[1, 0] += .06
    for _ in range(70):
        progress(env, live)
        assert env.frame[1] == 0
    assert env.frame[0] >= 12
    # Recovery sees exactly the same private frame/dwell sequence as a fresh
    # nominal episode. No accumulated lag or prior can force it to catch up.
    nominal, nominal_progress = task(worlds=1)
    for target in [0] * 5 + list(range(12, 41, 3)) + [41] * 12 + [64] * 8:
        measure(env, 1, target)
        measure(nominal, 0, target)
        progress(env, live)
        nominal_progress(nominal, torch.ones(1, dtype=torch.bool))
        assert env.frame[1] == nominal.frame[0]
        assert progress.dwell[1] == nominal_progress.dwell[0]
    assert nominal.frame[0] == 64


def test_contact_and_consecutive_physical_hold_gate_departure_and_terminal():
    env, progress = task(worlds=1)
    env.frame[:] = 40
    progress.reset(env, torch.tensor([0]))
    measure(env, 0, 41)
    env.contacts[:] = torch.tensor([False, False, True])
    for _ in range(10):
        progress(env, torch.tensor([True]))
        assert env.frame.item() == 40
    env.contacts[:] = torch.tensor([True, True, False])
    progress(env, torch.tensor([True]))
    assert env.frame.item() >= 41
    # Physical movement interrupts, rather than satisfies, a hold.
    env.physics.qvel[:, 0] = 1
    for _ in range(10):
        progress(env, torch.tensor([True]))
        assert env.frame.item() < 64
        assert progress.dwell.item() == 0
        assert progress.control_limit(env).item() == 64
    env.physics.qvel.zero_()
    for _ in range(10):
        progress(env, torch.tensor([True]))
    assert env.frame.item() == 64


@pytest.mark.parametrize("phase,contacts,may_advance", [
    ("place_0", [True, True, True], True),
    ("open_release_0", [True, False, True], True),
    ("open_release_0", [False, False, False], False),
    ("lift_0", [True, True, True], False),
])
def test_early_table_contact_only_counts_on_set_down(phase, contacts, may_advance):
    env, _ = task(worlds=1)
    env.refs.phase_names = ("view_top_prepick", phase, "handoff")
    env.refs.contacts[:, 12:41] = torch.tensor([True, True, False])
    env.frame[:] = 20
    measure(env, 0, 24)
    env.contacts[:] = torch.tensor(contacts)
    StateTeacherProgress(env)(env, torch.tensor([True]))
    assert (env.frame.item() > 20) is may_advance


def test_hold_commands_cannot_depart_until_real_dwell_and_progress_is_monotone():
    env, progress = task(worlds=1)
    env.frame[:] = 10
    progress.reset(env, torch.tensor([0]))
    assert progress.control_limit(env).item() == 11
    for _ in range(2):
        progress(env, torch.tensor([True]))
        assert env.frame.item() <= 11
    progress(env, torch.tensor([True]))
    assert progress.control_limit(env).item() == 63
    previous = env.frame.clone()
    # Returning to an earlier pose is not permission to rewind the trajectory.
    measure(env, 0, 0)
    progress(env, torch.tensor([True]))
    assert bool((env.frame >= previous).all())
    previous = env.frame.clone()
    measure(env, 0, 30)
    progress(env, torch.tensor([False]))
    torch.testing.assert_close(env.frame, previous)


def test_timing_provenance_is_separate_from_student_sensor_contract():
    from twocam_distill import checkpoint_teacher_config
    assert checkpoint_teacher_config({})["teacher_timing"] == "clock"
    saved = {"infos": {"teacher_timing": "state", "teacher_max_seconds": 77}}
    assert checkpoint_teacher_config(saved) == {"teacher_timing": "state", "teacher_max_seconds": 77.0}
    with pytest.raises(ValueError):
        checkpoint_teacher_config({"infos": {"teacher_timing": "bad"}})
    saved["infos"]["teacher_lift_lead"] = True
    assert checkpoint_teacher_config(saved)["teacher_lift_lead"] is True


def test_grounded_pinch_can_command_a_lift_before_airborne_evidence():
    env, _ = task(worlds=5)
    env.refs.phase_names = ("view_top_prepick", "lift_0", "handoff")
    env.refs.qpos[0, 12:41, 8] = 0.001 * torch.arange(29)
    env.frame[:] = torch.tensor([12, 12, 12, 10, 39])
    env.finished = torch.zeros(5, dtype=torch.bool)
    env.physics.brick_xyz = env.refs.qpos[env.clip, env.frame, 6:9].clone()
    env.contacts[:] = True
    env.contacts[1, 2] = False  # Airborne already.
    env.contacts[2, 0] = False  # A single jaw on the target.
    progress = StateTeacherProgress(env)
    env.reference_control_start = progress.pickup_control_start
    measured = env.frame.clone()
    assert torch.equal(progress.pickup_control_start(env), torch.tensor([20, 12, 12, 10, 40]))
    assert progress.control_limit(env)[-1] == 40  # All servo ticks stay within the lift.
    assert torch.equal(env.frame, measured)
    env.finished[0] = True
    assert progress.pickup_control_start(env)[0] == measured[0]


def executable_task(*, evaluation):
    """Real PlateEnv scoring/reset path with deterministic CPU physical readings."""
    env, progress = task(worlds=1)
    env.num_envs = 1
    env.reference_progress = progress
    env.refs.qvel = torch.zeros(1, 65, 12)
    env.refs.phase_features = torch.tensor([[True, False, False], [False, False, False], [False, False, True]])
    env.physics.brick_xyz = env.physics.qpos[:, 6:9]
    env.physics.object_poses = torch.zeros(1, 6, 7)
    env.physics.object_poses[..., 3] = 1
    env.physics.sim = SimpleNamespace(data=SimpleNamespace(nacon=SimpleNamespace(_tensor=torch.tensor([0]))))
    env.physics.step = lambda *_args: None
    env.physics.forward = lambda: None
    env.physics.rim_contacts = lambda: torch.zeros(1, dtype=torch.bool)
    def contacts():
        result = torch.zeros(1, 6, 3, dtype=torch.bool)
        result[:, 0] = env.contacts
        return result
    env.physics.all_brick_contacts = contacts
    env.settings = SimpleNamespace(object_tracking_reward=True, push_max_n=0, blocker_threshold=.45)
    env.finished = torch.zeros(1, dtype=torch.bool)
    env.evaluation = evaluation
    env.ids = torch.tensor([0])
    env.applied = torch.zeros(1, 6)
    env.applied_controls = torch.zeros(1, 16, 6)
    env.last_target = torch.zeros(1, 6)
    env.elapsed_s = torch.zeros(1)
    env.episode_length_buf = torch.zeros(1, dtype=torch.long)
    env.good_episode = torch.ones(1, dtype=torch.bool)
    env.layout_poses = env.physics.object_poses.clone()
    env.plate_center = torch.zeros(2)
    for key in ("target_grasp_seen", "wrong_grip_seen", "rim_contact_seen", "initially_blocked",
                "early_jaw_obstacle_contact", "early_cleared"):
        setattr(env, key, torch.zeros(1, dtype=torch.bool))
    env.early_max_displacement = torch.zeros(1)
    env.blockage = lambda: torch.zeros(1)
    def geometry():
        reference = env.refs.qpos[env.clip, env.frame]
        position = env.physics.qpos[:, 6:9] - reference[:, 6:9]
        return reference, position, torch.zeros(1, 3), position
    env.geometry = geometry
    env.get_observations = lambda: {}
    env.clip_roster = None
    env.start_frame = torch.zeros(1, dtype=torch.long)
    env.accepted_failure_counts = torch.zeros(1, 65, dtype=torch.long)
    env.failure_end_counts = torch.zeros_like(env.accepted_failure_counts)
    env.counts = torch.zeros(4, dtype=torch.long)
    env._bank_capture = lambda: None
    env.refs.state_count = 65
    env.sampler_calls = []
    env.sampler = SimpleNamespace(clip_starts=torch.tensor([0]), post_step=lambda frame, **kw: env.sampler_calls.append((frame.clone(), kw)))
    env.resets = []
    def reset(ids):
        env.resets.append(ids.clone())
        env.frame[ids] = 0
        env.episode_length_buf[ids] = 0
    env._reset = reset
    return env


@pytest.mark.parametrize("evaluation", [False, True])
def test_state_match_happens_before_scoring_and_physical_cap_is_truncation(evaluation):
    from mjlab.tasks.duplo_grasp.plate_env import PlateEnv
    env = executable_task(evaluation=evaluation)
    # An early stationary off-path arm cannot advance into a future target pose,
    # accrue an artificial object failure, or complete on the reference clock.
    env.physics.qpos[:, :6] += .4
    env.physics.tip_midpoint[:, 0] += .06
    env.physical_time_limit_decisions = 3
    for i in range(3):
        _, _, done, extras = PlateEnv._execute(env, torch.zeros(1, 16, 6), torch.zeros(1, 6), direct=True)
        metrics = extras["task_metrics"]
        assert not metrics["object_failure"].any()
        assert not metrics["failure"].any()
        assert not metrics["complete"].any()
        assert bool(done.item()) == (i == 2)
    assert metrics["truncated"].all()
    if evaluation:
        assert env.finished.all()
        assert not env.resets
    else:
        assert len(env.resets[-1]) == 1
        assert env.sampler_calls[-1][0].item() == 0
        assert env.sampler_calls[-1][1]["truncated"].all()
        assert not env.sampler_calls[-1][1]["failure"].any()


def test_two_second_clock_shift_preserves_transition_reward_and_outcome():
    from mjlab.tasks.duplo_grasp.plate_env import PlateEnv

    results = []
    for extra_decisions in (0, 25):
        env = executable_task(evaluation=True)
        env.elapsed_s += extra_decisions * 0.08
        env.episode_length_buf += extra_decisions
        env.physical_time_limit_decisions = 1500
        measure(env, 0, 0)
        _, reward, done, extras = PlateEnv._execute(env, torch.zeros(1, 16, 6), torch.zeros(1, 6), direct=True)
        metrics = extras["task_metrics"]
        results.append((env.frame.clone(), reward, done, metrics["failure"], metrics["truncated"]))
    assert all(torch.equal(a, b) for a, b in zip(*results))


def test_state_terminal_requires_measured_pose_contact_and_dwell_before_completion():
    from mjlab.tasks.duplo_grasp.plate_env import PlateEnv
    env = executable_task(evaluation=True)
    env.frame[:] = 63
    env.reference_progress.reset(env, torch.tensor([0]))
    measure(env, 0, 64)
    for i in range(3):
        _, _, done, extras = PlateEnv._execute(env, torch.zeros(1, 16, 6), torch.zeros(1, 6), direct=True)
        assert bool(done.item()) == (i == 2)
        assert bool(extras["task_metrics"]["complete"].item()) == (i == 2)
    assert env.frame.item() == 64
    assert env.finished.all()


@pytest.mark.parametrize("evaluation", [False, True])
def test_physical_objective_controls_termination_and_uses_pre_reset_state(evaluation):
    from mjlab.tasks.duplo_grasp.plate_env import PlateEnv

    env = executable_task(evaluation=evaluation)
    env.reference_progress = lambda inner, live: inner.frame.fill_(64)
    calls = []

    def objective(inner, *, command, live, wrong_grip, wrong_lift):
        calls.append(command.clone())
        assert inner.frame.item() == 64 and inner.episode_length_buf.item() == len(calls)
        assert not (wrong_grip | wrong_lift).any()
        complete = live & (len(calls) == 2)
        return complete.float() * 10, complete, torch.zeros_like(live), {"prior_to_reset": inner.frame.clone()}

    env.physical_objective = objective
    controls = torch.randn(1, 16, 6)
    for decision in range(2):
        _, reward, done, extras = PlateEnv._execute(env, controls, torch.zeros(1, 6), direct=True)
        assert reward.item() == 10 * decision and done.item() == bool(decision)
        assert extras["task_metrics"]["prior_to_reset"].item() == 64
        torch.testing.assert_close(calls[-1], controls[:, -1])
    if evaluation:
        assert env.finished.all()
    else:
        assert env.frame.item() == 0 and env.sampler_calls[-1][1]["states"] is None
