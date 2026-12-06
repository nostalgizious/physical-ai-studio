# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""CPU proof of event accounting, recovery, and measured geometry gates."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from twocam_milestones import (
    DWELL,
    FACE_NAMES,
    PLACEMENT_DECISIONS,
    PLACEMENT_LATERAL_M,
    PLACEMENT_SETTLING_MARGIN_M,
    POTENTIAL_TERMS,
    MilestoneReward,
    _MilestoneRewardV1,
    _rotation,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def model():
    # Same primitive dimensions, jaw pad X normals and actuator ranges as the
    # rig, without loading a GPU simulator or any external visual mesh assets.
    joints = "".join(
        f'<body pos="0 0 0.2"><joint name="j{i}" type="hinge"/>'
        '<geom size="0.001" mass="0.01" contype="0" conaffinity="0"/></body>'
        for i in range(6)
    )
    actuators = "".join(f'<position joint="j{i}" ctrlrange="-2 2"/>' for i in range(6))
    studs = "".join(
        f'<geom type="cylinder" size=".00477 .0022" pos="{x} {y} .0118"/>'
        for x in (-0.00795, 0.00795)
        for y in (-0.00795, 0.00795)
    )
    bodies = "".join(
        f'<body name="duplo_brick{suffix}" pos=".18 -.028 .0096"><freejoint/>'
        f'<geom name="brick_collision{suffix}" type="box" size=".0159 .0159 .0096"/>'
        f"{studs}</body>"
        for suffix in ("", "_1", "_2", "_3", "_4", "_5")
    )
    return mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{joints}{bodies}"
        '<geom name="fixed_jaw_sph_tip1" size=".00075" contype="0" conaffinity="0"/>'
        '<geom name="moving_jaw_sph_tip1" size=".00075" contype="0" conaffinity="0"/>'
        '<geom name="table" type="plane" size="1 1 .01"/>'
        f"</worldbody><actuator>{actuators}</actuator></mujoco>"
    )


def task(model, worlds=1, *, objective_version=1):
    qpos = torch.tensor(model.qpos0.copy(), dtype=torch.float32).repeat(worlds, 1)
    poses = qpos[:, 6:].reshape(worlds, 6, 7)
    poses[:, 1:, :2] = torch.tensor([0.5, 0.4])
    sim = SimpleNamespace(
        mj_model=model, data=SimpleNamespace(geom_xmat=torch.eye(3).flatten().repeat(worlds, model.ngeom, 1))
    )
    physics = SimpleNamespace(
        qpos=qpos,
        qvel=torch.zeros(worlds, 42),
        object_poses=poses,
        jaw_xyz=torch.zeros(worlds, 2, 3),
        sim=sim,
        fixed_tip_geom_id=model.geom("fixed_jaw_sph_tip1").id,
        moving_tip_geom_id=model.geom("moving_jaw_sph_tip1").id,
        brick_body_id=model.body("duplo_brick").id,
    )
    inner = SimpleNamespace(
        physics=physics,
        num_envs=worlds,
        start_frame=torch.zeros(worlds, dtype=torch.long),
        contacts=torch.zeros(worlds, 3, dtype=torch.bool),
    )
    pose(inner, z=0.0096, gap=0.06, offset=(0, 0, 0.075), contacts=(0, 0, 1))
    return inner, MilestoneReward(inner, objective_version=objective_version)


def pose(inner, *, z=None, axis="y", gap=0.033, offset=(0, 0, -0.004), contacts=(1, 1, 0), ids=None, quat=None):
    ids = torch.arange(inner.num_envs) if ids is None else torch.as_tensor(ids)
    physics = inner.physics
    target = physics.object_poses[ids, 0].clone()
    if z is not None:
        target[:, 2] = z
    if quat is not None:
        target[:, 3:] = torch.tensor(quat, dtype=torch.float32)
    physics.object_poses[ids, 0] = target
    rotation = _rotation(target[:, 3:])
    local_axis = target.new_tensor(
        {"x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, 1)}[axis]
    )
    world_axis = (rotation @ local_axis[:, None]).squeeze(-1)
    midpoint = target[:, :3] + (rotation @ target.new_tensor(offset)[:, None]).squeeze(-1)
    physics.jaw_xyz[ids] = torch.stack((midpoint - gap / 2 * world_axis, midpoint + gap / 2 * world_axis), 1)
    # Pad normals follow actual jaw rotations, independently of the tip line.
    normal = world_axis
    alternate = torch.tensor([0.0, 0.0, 1.0]).expand_as(normal).clone()
    alternate[normal[:, 2].abs() > 0.9] = torch.tensor([0.0, 1.0, 0.0])
    tangent = torch.linalg.cross(alternate, normal)
    tangent /= tangent.norm(dim=-1, keepdim=True)
    pad_rotation = torch.stack((normal, tangent, torch.linalg.cross(normal, tangent)), -1).flatten(-2)
    for geom in (physics.fixed_tip_geom_id, physics.moving_tip_geom_id):
        physics.sim.data.geom_xmat[ids, geom] = pad_rotation
    inner.contacts[ids] = torch.tensor(contacts, dtype=torch.bool)


def step(inner, reward, faces=(), *, ticks=1, wrong_grip=False, wrong_lift=False, live=None, command=None, terminal=None):
    visible = torch.zeros(inner.num_envs, 5, dtype=torch.bool)
    for face in faces:
        visible[:, FACE_NAMES.index(face)] = True
    kwargs = dict(
        visible_faces=visible,
        live=torch.ones(inner.num_envs, dtype=torch.bool) if live is None else live,
        wrong_grip=torch.full((inner.num_envs,), wrong_grip),
        wrong_lift=torch.full((inner.num_envs,), wrong_lift),
        command=inner.physics.qpos[:, :6].clone() if command is None else command,
    )
    if terminal is not None:
        kwargs["terminal"] = terminal
    outputs = [reward.step(inner, **kwargs) for _ in range(ticks)]
    return outputs


def pickup(inner, reward, axis="y"):
    pose(inner, z=0.0096, axis=axis, gap=0.060, offset=(0, 0, 0.075), contacts=(0, 0, 1))
    step(inner, reward, ("+z",), ticks=DWELL)
    pose(inner, z=0.0096, axis=axis, contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    pose(inner, z=0.060, axis=axis)
    step(inner, reward, ticks=DWELL)


def first_inspection(inner, reward, axis="y"):
    pickup(inner, reward, axis)
    faces = ("+x", "-x") if axis.endswith("y") else ("+y", "-y")
    for face in faces:
        step(inner, reward, (face,), ticks=DWELL)


def release(inner, reward, axis="y"):
    pose(inner, z=0.0096, axis=axis, contacts=(1, 1, 1))
    step(inner, reward, ticks=DWELL)
    pose(inner, z=0.0096, axis=axis, gap=0.045, offset=(0, 0, 0.02), contacts=(0, 0, 1))
    result = step(inner, reward)
    pose(inner, z=0.0096, axis=axis, gap=0.065, offset=(0, 0, 0.02), contacts=(0, 0, 1))
    return result + step(inner, reward, ticks=DWELL)


def second_pickup(inner, reward, axis="x"):
    pose(inner, z=0.0096, axis=axis, contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    pose(inner, z=0.060, axis=axis)
    return step(inner, reward, ticks=DWELL)


def test_stationary_waiting_cannot_replace_milestones_or_earn_per_tick_reward(model):
    inner, reward = task(model)
    result = step(inner, reward, ticks=100)
    assert sum(float(x[0]) for x in result) == pytest.approx(0)
    assert not reward.first_pinch.any()
    assert not reward.lifted.any()
    top = step(inner, reward, ("+z",), ticks=100)
    assert sum(float(x[0]) for x in top) == pytest.approx(0.1)
    assert reward.top_seen.all() and not reward.first_pinch.any()
    assert not any(x[1].any() or x[2].any() for x in top)


@pytest.mark.parametrize("first_axis,second_axis", [("y", "x"), ("-y", "-x"), ("x", "y"), ("-x", "-y")])
def test_every_symmetric_feasible_grip_branch_completes_once(model, first_axis, second_axis):
    inner, reward = task(model)
    first_inspection(inner, reward, first_axis)
    outputs = release(inner, reward, first_axis)
    assert sum(float(x[3]["milestone_event_reward"]) for x in outputs) == 2
    assert reward.setdown.all()
    outputs = second_pickup(inner, reward, second_axis)
    assert sum(float(x[3]["milestone_event_reward"]) for x in outputs) == 4
    second_faces = ("+y", "-y") if second_axis.endswith("x") else ("+x", "-x")
    for face in second_faces:
        step(inner, reward, (face,), ticks=DWELL)
    pose(inner, z=float(reward.station[2]), axis=second_axis)
    inner.physics.object_poses[:, 0, :2] = reward.station[:2]
    pose(inner, axis=second_axis)
    outputs = step(inner, reward, ticks=DWELL)
    assert outputs[-1][1].all()
    assert float(outputs[-1][3]["milestone_event_reward"]) == 10
    assert reward.face_mask.all() and reward.handoff.all()
    assert (reward._approach_total <= 1.000001).all()
    assert not reward.failed.any()
    assert reward.critic_features().shape[0] == 1
    assert torch.isfinite(reward.critic_features()).all()
    for output in step(inner, reward, FACE_NAMES, ticks=20):
        assert not output[0].any() and not output[1].any() and not output[2].any()


def test_delay_changes_neither_undiscounted_events_nor_approach_return(model):
    returns = []
    for delay in (0, 40):
        inner, reward = task(model)
        total = 0.0
        stages = [
            dict(z=0.0096, gap=0.06, offset=(0, 0, 0.075), contacts=(0, 0, 1)),
            dict(z=0.0096, gap=0.06, offset=(0.02, 0.01, 0.04), contacts=(0, 0, 1)),
            dict(z=0.0096, gap=0.06, offset=(0, 0, -0.004), contacts=(0, 0, 1)),
            dict(z=0.0096, gap=0.033, contacts=(1, 1, 1)),
            dict(z=0.06, contacts=(1, 1, 0)),
        ]
        for index, state in enumerate(stages):
            pose(inner, **state)
            outputs = step(inner, reward, ("+z",) if index == 0 else (), ticks=DWELL + delay)
            total += sum(float(x[0]) for x in outputs)
        returns.append(total)
    assert returns[0] == pytest.approx(returns[1], abs=1e-6)
    assert returns[0] > 4.6


def test_approach_corrections_telescope_and_bad_descent_never_improves_it(model):
    inner, reward = task(model)
    original = reward._phi.clone()
    total = 0.0
    for _ in range(20):
        for offset in ((0.04, 0.02, 0.055), (0.004, 0, 0.03), (0, 0, -0.004), (0.04, 0.02, 0.055)):
            pose(inner, z=0.0096, gap=0.06, offset=offset, contacts=(0, 0, 1))
            total += float(step(inner, reward)[0][0])
    assert total == pytest.approx(float(reward._phi - original), abs=1e-5)
    assert abs(total) <= 1
    pose(inner, gap=0.06, offset=(0.05, 0, 0.04), contacts=(0, 0, 1))
    before = reward._potential(reward._geometry(inner)).item()
    pose(inner, gap=0.06, offset=(0.05, 0, -0.004), contacts=(0, 0, 1))
    assert reward._potential(reward._geometry(inner)).item() <= before
    # Entering a wrong grip cannot hide negative shaping then collect it again.
    for _ in range(10):
        pose(inner, gap=0.06, offset=(0, 0, -0.004), contacts=(0, 0, 1))
        step(inner, reward)
        pose(inner, gap=0.06, offset=(0.1, 0, 0.05), contacts=(0, 0, 1))
        step(inner, reward, wrong_grip=True)
    assert reward._approach_total[0, 0] <= 1.000001


def test_exact_jaw_rotation_closed_hover_and_unsupported_contacts_cannot_fake_lift(model):
    inner, reward = task(model)
    step(inner, reward, ("+z",), ticks=DWELL)
    pose(inner, z=0.0096, contacts=(1, 1, 1))
    # Geometrically aligned tips do not suffice when actual pad normals are wrong.
    inner.physics.sim.data.geom_xmat[:, inner.physics.fixed_tip_geom_id] = torch.eye(3).flatten()
    step(inner, reward, ticks=10)
    assert not reward.first_pinch.any()
    pose(inner, z=0.0096, contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    # No support flag is not proof of airborne geometry.
    pose(inner, z=0.019, contacts=(1, 1, 0))
    step(inner, reward, FACE_NAMES, ticks=10)
    assert not reward.lifted.any() and reward.face_mask.sum() == 1
    pose(inner, z=0.035, contacts=(1, 1, 1))
    step(inner, reward, ticks=10)
    assert not reward.lifted.any()
    # A bystander beneath the target raises its actual support surface.
    inner.physics.object_poses[:, 1, :3] = inner.physics.object_poses[:, 0, :3]
    inner.physics.object_poses[:, 1, 2] = 0.0096
    pose(inner, z=0.040, contacts=(1, 1, 0))
    step(inner, reward, ticks=10)
    assert not reward.lifted.any()
    pose(inner, z=0.060, contacts=(1, 1, 0))
    step(inner, reward, ticks=DWELL)
    assert reward.lifted.all()


def test_rotated_studs_count_in_true_bottom_clearance(model):
    inner, reward = task(model)
    pose(inner, z=0.030, quat=(0, 1, 0, 0))
    clearance = reward._geometry(inner)[-2]
    assert float(clearance) == pytest.approx(0.030 - 0.014, abs=1e-6)
    pose(inner, z=0.030, quat=(2**-0.5, 0, 2**-0.5, 0))
    clearance = reward._geometry(inner)[-2]
    assert float(clearance) == pytest.approx(0.030 - 0.0159, abs=1e-6)


def test_coverage_cannot_skip_release_regrasp_or_bank_visibility_while_moving(model):
    inner, reward = task(model)
    pickup(inner, reward)
    inner.physics.qvel[:, 9] = 1
    step(inner, reward, FACE_NAMES, ticks=20)
    assert reward.face_mask.sum() == 1
    inner.physics.qvel.zero_()
    step(inner, reward, FACE_NAMES, ticks=3)
    assert reward.face_mask.sum() == 2  # at most one new face per dwell
    step(inner, reward, FACE_NAMES, ticks=30)
    assert reward.face_mask.sum() == 3
    assert not reward.setdown.any() and not reward.reacquired.any() and not reward.handoff.any()
    release(inner, reward)
    second_pickup(inner, reward, "-y")  # symmetric sign flip is still the same grasp axis
    step(inner, reward, FACE_NAMES, ticks=20)
    assert not reward.reacquired.any()
    assert reward.face_mask.sum() == 3
    # A true alternate regrasp can recover after this failed attempt.
    pose(inner, z=0.0096, axis="x", contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    pose(inner, z=0.06, axis="x")
    step(inner, reward, ticks=3)
    assert reward.reacquired.all()


def test_uncontrolled_drop_is_penalized_and_recoverable_without_duplicate_rewards(model):
    inner, reward = task(model)
    first_inspection(inner, reward)
    pose(inner, z=0.05, contacts=(0, 0, 0), gap=0.06)
    outputs = step(inner, reward, ticks=5)
    assert sum(float(x[3]["milestone_drop_cost"]) for x in outputs) == 2
    assert not reward.failed.any()
    pose(inner, z=0.0096, contacts=(0, 0, 1), gap=0.06)
    step(inner, reward, ticks=10)
    assert not reward.setdown.any()
    pose(inner, z=0.0096, contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    pose(inner, z=0.06)
    outputs = step(inner, reward, ticks=3)
    assert not any(x[3]["milestone_event_lift"].any() for x in outputs)
    release(inner, reward)
    assert reward.setdown.all()


def test_wrong_object_does_not_permanently_poison_correct_recovery(model):
    inner, reward = task(model)
    step(inner, reward, ("+z",), ticks=3)
    pose(inner, z=0.06)
    outputs = step(inner, reward, FACE_NAMES, ticks=10, wrong_grip=True, wrong_lift=True)
    assert all(float(x[0]) < 0 for x in outputs)
    assert not reward.first_pinch.any() and not reward.lifted.any() and not reward.failed.any()
    pickup(inner, reward)
    assert reward.lifted.all()


def test_small_controlled_placement_clearance_still_needs_measured_supported_settling(model):
    inner, reward = task(model)
    first_inspection(inner, reward)
    pose(inner, z=0.0116, contacts=(1, 1, 0))  # actual bottom 2 mm above yellow floor
    step(inner, reward, ticks=3)
    assert reward._support_armed.all() and not reward.setdown.any()
    pose(inner, z=0.0116, gap=0.045, contacts=(0, 0, 0))
    output = step(inner, reward)[0]
    assert not output[3]["milestone_event_drop"].any()
    pose(inner, z=0.0116, gap=0.06, contacts=(0, 0, 0))
    step(inner, reward, ticks=2)
    assert not reward.setdown.any()
    pose(inner, z=0.0096, gap=0.06, contacts=(0, 0, 1))
    outputs = step(inner, reward, ticks=3)
    assert sum(float(x[3]["milestone_event_reward"]) for x in outputs) == 2
    assert reward.setdown.all()


def test_controlled_early_placement_is_not_a_drop_or_inspection_shortcut(model):
    inner, reward = task(model)
    pickup(inner, reward)
    outputs = release(inner, reward) + step(inner, reward, ticks=10)
    assert not reward.setdown.any() and not reward.reacquired.any()
    assert not any(x[3]["milestone_event_drop"].any() for x in outputs)
    assert not any(x[3]["milestone_event_setdown"].any() for x in outputs)
    pose(inner, z=0.0096, contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    pose(inner, z=0.06)
    step(inner, reward, ticks=3)
    for face in ("+x", "-x"):
        step(inner, reward, (face,), ticks=3)
    release(inner, reward)
    assert reward.setdown.all()


def test_table_supported_release_beside_a_bystander_survives_sequential_jaw_opening(model):
    inner, reward = task(model)
    first_inspection(inner, reward)
    # The rotated neighbour's conservative bounds overlap the target in XY.
    # Direct floor contact certifies the target's support in this situation.
    inner.physics.object_poses[:, 1, :2] = reward.plate_xy + torch.tensor([0.03, 0.03])
    inner.physics.object_poses[:, 1, 2] = 0.020
    pose(inner, z=0.0075, contacts=(1, 1, 1))
    step(inner, reward, ticks=3)
    assert reward._clearance.item() < -0.01
    # The supported brick rocks for one sample as the loaded pads open.
    inner.physics.qvel[:, 9] = 0.90
    pose(inner, z=0.008, gap=0.036, contacts=(1, 1, 1))
    step(inner, reward)
    pose(inner, z=0.009, gap=0.040, contacts=(0, 1, 1))
    outputs = step(inner, reward)
    inner.physics.qvel.zero_()
    pose(inner, z=0.0096, gap=0.060, contacts=(0, 0, 1))
    outputs += step(inner, reward, ticks=DWELL)
    assert reward.setdown.all()
    assert not any(output[3]["milestone_event_drop"].any() for output in outputs)


@pytest.mark.parametrize("shortcut", ["high", "wrong_plate", "fast_open", "lateral", "no_support"])
def test_controlled_placement_gate_rejects_each_uncontrolled_shortcut_and_recovers(model, shortcut):
    inner, reward = task(model)
    first_inspection(inner, reward)
    if shortcut == "wrong_plate":
        inner.physics.object_poses[:, 0, 0] += 0.15
    z = 0.0127 if shortcut == "high" else 0.0116
    pose(inner, z=z, contacts=(1, 1, 0))
    step(inner, reward, ticks=3)
    if shortcut == "lateral":
        inner.physics.object_poses[:, 0, 0] += 0.013
    gap = 0.065 if shortcut == "fast_open" else 0.045
    pose(inner, z=z, gap=gap, contacts=(0, 0, 0))
    outputs = step(inner, reward)
    # A stable floating image without observed support cannot satisfy placement.
    if shortcut == "no_support":
        pose(inner, z=z, gap=0.06, contacts=(0, 0, 0))
        outputs += step(inner, reward, ticks=10)
    pose(inner, z=0.0096, gap=0.06, contacts=(0, 0, 1))
    outputs += step(inner, reward, ticks=6)
    assert not reward.setdown.any()
    assert sum(float(x[3]["milestone_drop_cost"]) for x in outputs) == 2
    assert not reward.failed.any()
    # Correct physical recovery earns the missing event; no episode poison or
    # expired placement window survives a subsequent real lift-and-lower cycle.
    inner.physics.object_poses[:, 0, :2] = reward.plate_xy
    pose(inner, z=0.0096, contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    pose(inner, z=0.06)
    step(inner, reward, ticks=3)
    release(inner, reward)
    assert reward.setdown.all()


def start_supported_release(inner, reward):
    first_inspection(inner, reward)
    pose(inner, z=0.0096, contacts=(1, 1, 1))
    step(inner, reward, ticks=DWELL)
    assert reward._support_armed.all()
    anchor = reward._support_anchor.clone()
    pose(inner, z=0.0096, gap=0.045, contacts=(0, 0, 1))
    outputs = step(inner, reward)
    assert reward._release_pending.all() and not reward.setdown.any()
    return anchor, outputs


def slide_release(inner, anchor, distance, *, z=0.0096, gap=0.060, contacts=(0, 0, 1)):
    inner.physics.object_poses[:, 0, :2] = anchor[:, :2] + torch.tensor([distance, 0])
    pose(inner, z=z, gap=gap, contacts=contacts)


@pytest.mark.parametrize("objective_version", [1, 2, 3])
def test_v3_pending_supported_settling_recovers_brief_overshoot_without_changing_v1_v2(model, objective_version):
    inner, reward = task(model, objective_version=objective_version)
    anchor, outputs = start_supported_release(inner, reward)
    # Held-out clip 10590 briefly reached 12.022 mm while tipping on the floor,
    # then settled at 11.970 mm. Every final dwell sample must be back inside.
    slide_release(inner, anchor, 0.012022)
    outputs += step(inner, reward)
    assert not reward.setdown.any()
    assert reward.release_dwell.item() == 0
    if objective_version == 3:
        assert reward._release_pending.all() and reward._support_armed.all()
        assert not outputs[-1][3]["milestone_event_drop"].any()
    else:
        assert outputs[-1][3]["milestone_event_drop"].all()
        assert not reward._release_pending.any() and not reward._support_armed.any()
    slide_release(inner, anchor, 0.011970)
    outputs += step(inner, reward, ticks=DWELL - 1)
    assert not reward.setdown.any()
    outputs += step(inner, reward)
    assert reward.setdown.item() == (objective_version == 3)
    assert sum(int(x[3]["milestone_event_drop"]) for x in outputs) == (objective_version != 3)
    assert sum(float(x[3]["milestone_event_reward"]) for x in outputs) == (2 if objective_version == 3 else 0)
    assert reward.critic_features().shape == (1, 91 if objective_version == 1 else 115)


def test_v3_persistent_supported_slide_expires_without_out_of_radius_setdown(model):
    inner, reward = task(model, objective_version=3)
    anchor, outputs = start_supported_release(inner, reward)
    slide_release(inner, anchor, PLACEMENT_LATERAL_M + PLACEMENT_SETTLING_MARGIN_M / 2)
    # A stable picture in the settling margin cannot count toward final dwell.
    outputs += step(inner, reward, ticks=DWELL)
    assert reward._release_pending.all() and not reward.setdown.any()
    assert reward.release_dwell.item() == 0
    outputs += step(inner, reward, ticks=PLACEMENT_DECISIONS)
    assert not reward._release_pending.any() and not reward.setdown.any()
    assert sum(int(x[3]["milestone_event_drop"]) for x in outputs) == 1
    assert sum(float(x[3]["milestone_drop_cost"]) for x in outputs) == 2
    # Coming back after the original bounded release window cannot resurrect it.
    slide_release(inner, anchor, 0.011970)
    outputs += step(inner, reward, ticks=DWELL)
    assert not reward.setdown.any()
    assert not any(x[3]["milestone_event_setdown"].any() for x in outputs)


def test_v3_tipping_brick_can_widen_faster_than_the_opening_jaws_on_the_floor(model):
    inner, reward = task(model, objective_version=3)
    first_inspection(inner, reward)
    pose(inner, z=0.0096, contacts=(1, 1, 1))
    step(inner, reward, ticks=DWELL)
    anchor = reward._support_anchor.clone()
    slide_release(inner, anchor, 0.004083, gap=0.036157)
    step(inner, reward)
    assert reward._release_pending.all()
    # Recorded release 10590. At the next tick the brick tips on the floor.
    # The jaws are moving apart with no contact, but the projected width of
    # the brick temporarily exceeds their separation.
    slide_release(inner, anchor, 0.012022, gap=0.041879)
    pads = inner.physics.jaw_xyz
    center = pads.mean(dim=1, keepdim=True)
    jaw_axis = torch.tensor([0.93, 0.36, 0.07])
    pads[:] = center + torch.tensor([-0.5, 0.5])[:, None] * 0.041879 * jaw_axis / jaw_axis.norm()
    geometry = reward._geometry(inner)
    assert (geometry[4] < geometry[5] + 0.004).all()
    result = step(inner, reward)
    assert reward._release_pending.all() and not result[0][3]["milestone_event_drop"].any()
    assert reward.release_dwell.item() == 0
    slide_release(inner, anchor, 0.011970, gap=0.054126)
    step(inner, reward, ticks=DWELL)
    assert reward.setdown.all()


@pytest.mark.parametrize(
    "shortcut",
    ["not_pending", "no_floor_support", "airborne", "too_high", "jaw_contact", "not_open", "too_far", "off_plate", "wrong_object"],
)
def test_v3_settling_margin_requires_prior_release_floor_support_open_jaws_and_all_original_gates(model, shortcut):
    inner, reward = task(model, objective_version=3)
    if shortcut == "not_pending":
        first_inspection(inner, reward)
        pose(inner, z=0.0096, contacts=(1, 1, 1))
        step(inner, reward, ticks=DWELL)
        anchor = reward._support_anchor.clone()
        outputs = []
    else:
        anchor, outputs = start_supported_release(inner, reward)
    state = dict(gap=0.060, contacts=(0, 0, 1))
    distance = PLACEMENT_LATERAL_M + PLACEMENT_SETTLING_MARGIN_M / 2
    if shortcut == "no_floor_support":
        state["contacts"] = (0, 0, 0)
    elif shortcut == "airborne":
        state.update(z=0.050, contacts=(0, 0, 0))
    elif shortcut == "too_high":
        state["z"] = 0.0127
    elif shortcut == "jaw_contact":
        state["contacts"] = (0, 1, 1)
    elif shortcut in ("not_open", "not_pending"):
        state["gap"] = 0.036 if shortcut == "not_open" else 0.045
    elif shortcut == "too_far":
        distance = PLACEMENT_LATERAL_M + PLACEMENT_SETTLING_MARGIN_M + 0.0001
    elif shortcut == "off_plate":
        distance = 0.150
    slide_release(inner, anchor, distance, **state)
    outputs += step(inner, reward, wrong_grip=shortcut == "wrong_object")
    assert outputs[-1][3]["milestone_event_drop"].all()
    assert not reward._release_pending.any() and not reward._support_armed.any()
    # An unsupported excursion/throw followed by the same good resting image
    # does not become a placement once it lands inside the original radius.
    slide_release(inner, anchor, 0.011970)
    outputs += step(inner, reward, ticks=DWELL + PLACEMENT_DECISIONS)
    assert not reward.setdown.any()
    assert sum(int(x[3]["milestone_event_drop"]) for x in outputs) == 1
    assert not any(x[3]["milestone_event_setdown"].any() for x in outputs)


def test_v3_episode_timeout_in_settling_margin_cannot_become_a_late_placement(model):
    inner, reward = task(model, objective_version=3)
    anchor, outputs = start_supported_release(inner, reward)
    slide_release(inner, anchor, PLACEMENT_LATERAL_M + PLACEMENT_SETTLING_MARGIN_M / 2)
    outputs += step(inner, reward, terminal=torch.tensor([True]))
    assert reward._finalized.all() and not reward.setdown.any()
    assert reward.release_dwell.item() == 0
    slide_release(inner, anchor, 0.011970)
    outputs += step(inner, reward, ticks=DWELL + PLACEMENT_DECISIONS)
    assert not reward.setdown.any()
    assert not any(x[3]["milestone_event_setdown"].any() for x in outputs)


def test_v3_ordinary_full_task_matches_v2_bitwise_with_unchanged_features(model):
    def run(objective_version):
        inner, reward = task(model, objective_version=objective_version)
        recorded = []
        original = reward.step

        def record(*args, **kwargs):
            output = original(*args, **kwargs)
            recorded.append((output, reward.critic_features().clone()))
            return output

        reward.step = record
        first_inspection(inner, reward)
        release(inner, reward)
        second_pickup(inner, reward)
        for face in ("+y", "-y"):
            step(inner, reward, (face,), ticks=DWELL)
        inner.physics.object_poses[:, 0, :3] = reward.station
        pose(inner, axis="x")
        step(inner, reward, ticks=DWELL)
        assert reward.handoff.all()
        return recorded

    historical, refined = run(2), run(3)
    assert len(historical) == len(refined)
    for (before, before_features), (after, after_features) in zip(historical, refined, strict=True):
        assert before_features.shape == after_features.shape == (1, 115)
        torch.testing.assert_close(before_features, after_features, rtol=0, atol=0)
        for index in range(3):
            torch.testing.assert_close(before[index], after[index], rtol=0, atol=0)
        assert before[3].keys() == after[3].keys()
        for key in before[3]:
            if key != "milestone_objective_version":
                torch.testing.assert_close(before[3][key], after[3][key], rtol=0, atol=0)


def test_graded_policies_have_finite_strictly_ordered_event_budget(model):
    inner, reward = task(model)
    collected = []
    original_step = reward.step

    def record(*args, **kwargs):
        output = original_step(*args, **kwargs)
        collected.append(float(output[3]["milestone_event_reward"]))
        return output

    reward.step = record
    step(inner, reward, ticks=50)
    assert sum(collected) == 0
    step(inner, reward, ("+z",), ticks=3)
    assert sum(collected) == pytest.approx(0.1)
    pose(inner, z=0.0096, contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    assert sum(collected) == pytest.approx(0.6)
    pose(inner, z=0.06)
    step(inner, reward, ticks=3)
    assert sum(collected) == pytest.approx(4.6)
    for face in ("+x", "-x"):
        step(inner, reward, (face,), ticks=3)
    assert sum(collected) == pytest.approx(6.6)
    release(inner, reward)
    assert sum(collected) == pytest.approx(8.6)
    second_pickup(inner, reward)
    assert sum(collected) == pytest.approx(12.6)
    for face in ("+y", "-y"):
        step(inner, reward, (face,), ticks=3)
    assert sum(collected) == pytest.approx(14.6)
    inner.physics.object_poses[:, 0, :3] = reward.station
    pose(inner, axis="x")
    step(inner, reward, ticks=3)
    assert sum(collected) == pytest.approx(24.6)
    step(inner, reward, FACE_NAMES, ticks=50)
    assert sum(collected) == pytest.approx(24.6)


def test_partial_resets_clear_every_evidence_counter_and_reject_midclip_freebies(model):
    inner, reward = task(model, worlds=2)
    first_inspection(inner, reward)
    old = reward.face_mask[0].clone()
    inner.start_frame[1] = 4
    with pytest.raises(ValueError, match="frame-0"):
        reward.reset(inner, [1])
    inner.start_frame[1] = 0
    pose(inner, z=0.0096, contacts=(0, 0, 1), gap=0.06, ids=[1])
    reward.reset(inner, [1])
    assert torch.equal(reward.face_mask[0], old)
    assert not reward.face_mask[1].any() and not reward.first_pinch[1] and not reward.lifted[1]
    assert not reward._support_armed[1]
    before = reward.critic_features()[0].clone()
    step(inner, reward, FACE_NAMES, ticks=5, live=torch.tensor([False, True]))
    torch.testing.assert_close(reward.critic_features()[0], before)


def test_command_change_only_cost_and_physical_loss_are_finite_and_once(model):
    inner, reward = task(model)
    command = torch.full((1, 6), 0.1)
    outputs = step(inner, reward, command=command, ticks=5)
    assert float(outputs[0][3]["milestone_action_cost"]) > 0
    assert all(float(x[3]["milestone_action_cost"]) == 0 for x in outputs[1:])
    inner.physics.qpos[:, 6] = float("nan")
    result = step(inner, reward)[0]
    assert result[2].all() and torch.isfinite(result[0]).all()
    assert not step(inner, reward)[0][2].any()


def test_v1_checkpoint_objective_and_critic_layout_remain_exact(model):
    inner, reward = task(model)
    historical = _MilestoneRewardV1(inner)
    assert reward.objective_version == 1
    assert reward.critic_features().shape == (1, 91)
    for state in (
        dict(gap=0.06, offset=(0, 0, 0.075), contacts=(0, 0, 1)),
        dict(gap=0.06, offset=(0.02, 0.01, 0.04), contacts=(0, 0, 1)),
        dict(contacts=(1, 1, 1)),
        dict(z=0.06),
    ):
        pose(inner, **state)
        for _ in range(DWELL):
            actual = step(inner, reward, ("+z",), wrong_grip=True)[0]
            expected = step(inner, historical, ("+z",), wrong_grip=True)[0]
            for i in range(3):
                torch.testing.assert_close(actual[i], expected[i], rtol=0, atol=0)
            for key in expected[3]:
                torch.testing.assert_close(actual[3][key], expected[3][key], rtol=0, atol=0)
            torch.testing.assert_close(reward.critic_features(), historical.critic_features(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="objective version"):
        MilestoneReward(inner, objective_version=4)


def test_v2_static_top_view_is_evidence_with_zero_return(model):
    inner, reward = task(model, objective_version=2)
    outputs = step(inner, reward, ("+z",), ticks=300)
    assert sum(float(x[0]) for x in outputs) == 0
    assert sum(int(x[3]["milestone_event_top"]) for x in outputs) == 1
    assert reward.top_seen.all() and reward.face_mask[:, 0].all()
    assert not reward.first_pinch.any() and not reward.handoff.any()
    assert float(reward._approach_total.sum()) == 0
    assert reward.critic_features().shape == (1, 115)
    assert torch.isfinite(reward.critic_features()).all()


def test_v2_lateral_depth_and_controlled_closure_have_continuous_progress(model):
    inner, reward = task(model, objective_version=2)
    pose(inner, gap=0.06, offset=(0.080, 0, 0.075), contacts=(0, 0, 1))
    reward.reset(inner, [0])
    initial = reward._phi.clone()
    totals = dict(lateral=0.0, depth=0.0, closure=0.0)
    for horizontal in (0.060, 0.040, 0.020, 0.008, 0.0):
        pose(inner, gap=0.06, offset=(horizontal, 0, 0.075), contacts=(0, 0, 1))
        output = step(inner, reward)[0]
        assert output[0].item() > 0
        assert sum(output[3][f"milestone_shaping_{name}"].item() for name in POTENTIAL_TERMS) == pytest.approx(
            output[3]["milestone_shaping"].item(), abs=1e-6
        )
        totals["lateral"] += output[0].item()
    for height in (0.055, 0.035, 0.015, 0.0, -0.004):
        pose(inner, gap=0.06, offset=(0, 0, height), contacts=(0, 0, 1))
        output = step(inner, reward)[0]
        assert output[0].item() > 0  # including descent past the old 35 mm hover
        totals["depth"] += output[0].item()
    for gap in (0.055, 0.045, 0.038, 0.0333):
        pose(inner, gap=gap, contacts=(0, 0, 1))
        output = step(inner, reward)[0]
        assert output[0].item() > 0
        assert output[3]["milestone_shaping_closure"].item() > 0
        totals["closure"] += output[0].item()
    assert all(value > 0.1 for value in totals.values())
    assert sum(totals.values()) == pytest.approx(float(reward._phi - initial), abs=1e-6)
    # Holding, moving away and returning, and changing a joint command without
    # changing measured geometry cannot manufacture extra physical progress.
    assert sum(float(x[0]) for x in step(inner, reward, ticks=30)) == 0
    before = reward._approach_total.clone()
    for _ in range(10):
        pose(inner, gap=0.06, offset=(0.080, 0, 0.075), contacts=(0, 0, 1))
        step(inner, reward)
        pose(inner, gap=0.0333, contacts=(0, 0, 1))
        step(inner, reward)
    torch.testing.assert_close(reward._approach_total, before)
    output = step(inner, reward, command=torch.ones(1, 6))[0]
    assert output[0].item() < 0 and output[3]["milestone_shaping"].item() == 0


def test_v2_lift_progress_requires_real_loaded_airborne_geometry(model):
    inner, reward = task(model, objective_version=2)
    pose(inner, contacts=(1, 1, 1))
    outputs = step(inner, reward, ticks=2)
    assert reward.first_pinch.all() and not reward.top_seen.any()
    assert sum(float(x[3]["milestone_event_reward"]) for x in outputs) == 0.5
    previous = 0.0
    for z in (0.0116, 0.0146, 0.0176, 0.0196):
        pose(inner, z=z, contacts=(1, 1, 0))
        output = step(inner, reward)[0]
        current = output[3]["milestone_potential_lift"].item()
        assert current > previous
        assert output[3]["milestone_shaping_lift"].item() > 0
        previous = current
    assert previous == pytest.approx(0.2)
    pose(inner, z=0.060, contacts=(1, 1, 0))
    outputs = step(inner, reward, ticks=DWELL)
    assert reward.lifted.all() and not reward.top_seen.any()
    assert sum(float(x[3]["milestone_event_reward"]) for x in outputs) == 4
    assert float(reward._pending_terms.abs().sum()) == 0
    assert reward._approach_total[0, 0].item() <= 1


def test_v2_timeout_cancels_only_unconfirmed_progress_and_resets_its_ledger(model):
    inner, reward = task(model, worlds=2, objective_version=2)
    pose(inner, gap=0.06, offset=(0.060, 0, 0.075), contacts=(0, 0, 1))
    reward.reset(inner, [0, 1])
    pose(inner, gap=0.06, offset=(0, 0, -0.004), contacts=(0, 0, 1))
    approach = step(inner, reward)[0][0].clone()
    assert (approach > 0).all()
    output = step(inner, reward, terminal=torch.tensor([True, False]))[0]
    torch.testing.assert_close(approach[0] + output[0][0], torch.tensor(0.0))
    assert output[3]["milestone_terminal_rollback_cost"][0] > 0
    assert reward._approach_total[0].sum() == 0
    assert reward._approach_total[1].sum() > 0
    assert not step(inner, reward, live=torch.tensor([True, False]))[0][0].any()
    reward.reset(inner, [0])
    assert not reward._finalized[0] and reward._finalized[1] == 0
    assert reward._pending_terms[0].sum() == 0
    # A proven pickup is earned even if the remaining inspection times out.
    pickup(inner, reward)
    before = reward._approach_total.clone()
    output = step(inner, reward, terminal=torch.ones(2, dtype=torch.bool))[0]
    assert not output[3]["milestone_terminal_rollback_cost"].any()
    torch.testing.assert_close(reward._approach_total, before)


def test_v2_harm_pressure_is_visible_but_repetition_and_chatter_have_finite_cost(model):
    inner, reward = task(model, objective_version=2)
    outputs = step(inner, reward, FACE_NAMES, ticks=300, wrong_grip=True, wrong_lift=True)
    assert sum(float(x[3]["milestone_harm_cost"]) for x in outputs) == pytest.approx(1.05)
    assert sum(int(x[3]["milestone_wrong_grip_pressure"]) for x in outputs) == 300
    assert sum(int(x[3]["milestone_event_wrong_grip"]) for x in outputs) == 1
    assert sum(int(x[3]["milestone_event_wrong_lift"]) for x in outputs) == 1
    assert all(float(x[0]) == 0 for x in outputs[1:])
    assert not reward.first_pinch.any() and not reward.face_mask.any()
    # Returning to the same harmless physical state recovers only its debited
    # potential. Repeated wrong-grip toggles have zero shaping sum.
    step(inner, reward)
    total = 0.0
    for _ in range(100):
        total += step(inner, reward, wrong_grip=True, wrong_lift=True)[0][0].item()
        total += step(inner, reward)[0][0].item()
    assert total == pytest.approx(0, abs=1e-6)
    assert reward._harm_total.item() == pytest.approx(1.05)
    pickup(inner, reward)
    assert reward.lifted.all() and not reward.failed.any()
    # Repeated real drop events remain measurable without accumulating a cost
    # proportional to how long the policy waits or how often it recovers.
    drop_outputs = []
    for _ in range(5):
        pose(inner, z=0.060, contacts=(1, 1, 0))
        drop_outputs += step(inner, reward, ticks=2)
        pose(inner, z=0.050, gap=0.060, contacts=(0, 0, 0))
        drop_outputs += step(inner, reward, ticks=20)
    assert sum(int(x[3]["milestone_event_drop"]) for x in drop_outputs) == 5
    assert sum(float(x[3]["milestone_drop_cost"]) for x in drop_outputs) == 2
    assert reward._drop_total_cost.item() == 2
    reward.reset(inner, [0])
    assert not reward._harm_seen.any() and reward._harm_total.item() == 0 and reward._drop_total_cost.item() == 0


def test_v2_top_evidence_is_mandatory_for_completion_and_can_be_recovered(model):
    inner, reward = task(model, objective_version=2)
    pose(inner, contacts=(1, 1, 1))
    step(inner, reward, ticks=2)
    pose(inner, z=0.060)
    step(inner, reward, ticks=DWELL)
    for face in ("+x", "-x"):
        step(inner, reward, (face,), ticks=DWELL)
    release(inner, reward)
    second_pickup(inner, reward)
    for face in ("+y", "-y"):
        step(inner, reward, (face,), ticks=DWELL)
    inner.physics.object_poses[:, 0, :3] = reward.station
    pose(inner, axis="x")
    step(inner, reward, FACE_NAMES, ticks=20)
    assert reward.reacquired.all() and reward.face_mask[:, 1:].all()
    assert not reward.top_seen.any() and not reward.handoff.any()
    # Return safely to the actual plate, observe the missing top while open,
    # and physically pick up again. No history is fabricated or restarted.
    inner.physics.object_poses[:, 0, :2] = reward.plate_xy
    release(inner, reward, axis="x")
    outputs = step(inner, reward, ("+z",), ticks=DWELL)
    assert reward.top_seen.all() and sum(float(x[0]) for x in outputs) == 0
    second_pickup(inner, reward)
    inner.physics.object_poses[:, 0, :3] = reward.station
    pose(inner, axis="x")
    outputs = step(inner, reward, ticks=DWELL)
    assert outputs[-1][1].all() and outputs[-1][3]["milestone_event_reward"].item() == 10


def test_v2_delay_insertion_preserves_acquisition_return_and_finite_task_budget(model):
    totals = []
    for delay in (0, 20):
        inner, reward = task(model, objective_version=2)
        collected = []
        original = reward.step

        def record(*args, **kwargs):
            output = original(*args, **kwargs)
            collected.append(output)
            if delay and not output[1].any():
                for _ in range(delay):
                    collected.append(original(*args, **kwargs))
            return output

        reward.step = record
        first_inspection(inner, reward)
        release(inner, reward)
        second_pickup(inner, reward)
        for face in ("+y", "-y"):
            step(inner, reward, (face,), ticks=DWELL)
        inner.physics.object_poses[:, 0, :3] = reward.station
        pose(inner, axis="x")
        step(inner, reward, ticks=DWELL)
        assert reward.handoff.all()
        assert sum(float(x[3]["milestone_event_reward"]) for x in collected) == 24.5
        totals.append(sum(float(x[0]) for x in collected))
        assert 24.5 < totals[-1] <= 26.5
        assert (reward._approach_total <= 1.000001).all()
        assert not reward._pending_terms.any()
    assert totals[0] == pytest.approx(totals[1], abs=1e-6)


def test_v2_cpu_reward_examples(model):
    """Run with pytest -s -k cpu_reward_examples for concise numerical examples."""
    examples = {}
    inner, reward = task(model, objective_version=2)
    examples["static_top_300_decisions"] = sum(float(x[0]) for x in step(inner, reward, ("+z",), ticks=300))
    pose(inner, gap=0.06, offset=(0.060, 0, 0.075), contacts=(0, 0, 1))
    reward.reset(inner, [0])
    for name, state in (
        ("lateral_correction", dict(gap=0.060, offset=(0, 0, 0.075), contacts=(0, 0, 1))),
        ("descent_to_grasp", dict(gap=0.060, offset=(0, 0, -0.004), contacts=(0, 0, 1))),
        ("controlled_closure", dict(gap=0.0333, contacts=(0, 0, 1))),
    ):
        pose(inner, **state)
        examples[name] = step(inner, reward)[0][0].item()
    output = step(inner, reward, terminal=torch.tensor([True]))[0]
    examples["timeout_progress_rollback"] = -output[3]["milestone_terminal_rollback_cost"].item()
    assert sum(examples.values()) == pytest.approx(0, abs=1e-6)
    inner, reward = task(model, objective_version=2)
    examples["wrong_grip_and_lift_cost_300_decisions"] = sum(
        x[3]["milestone_harm_cost"].item() for x in step(inner, reward, ticks=300, wrong_grip=True, wrong_lift=True)
    )
    examples["additional_harm_cost_100_recontacts"] = 0.0
    for _ in range(100):
        step(inner, reward)
        examples["additional_harm_cost_100_recontacts"] += step(
            inner, reward, wrong_grip=True, wrong_lift=True,
        )[0][3]["milestone_harm_cost"].item()
    assert examples["wrong_grip_and_lift_cost_300_decisions"] == pytest.approx(1.05)
    assert examples["additional_harm_cost_100_recontacts"] == 0
    assert all(examples[name] > 0 for name in ("lateral_correction", "descent_to_grasp", "controlled_closure"))
    inner, reward = task(model, objective_version=2)
    collected = []
    original = reward.step

    def record(*args, **kwargs):
        output = original(*args, **kwargs)
        collected.append(output)
        return output

    reward.step = record
    first_inspection(inner, reward)
    release(inner, reward)
    second_pickup(inner, reward)
    for face in ("+y", "-y"):
        step(inner, reward, (face,), ticks=DWELL)
    inner.physics.object_poses[:, 0, :3] = reward.station
    pose(inner, axis="x")
    step(inner, reward, ticks=DWELL)
    assert reward.handoff.all()
    examples["full_task_events"] = sum(x[3]["milestone_event_reward"].item() for x in collected)
    examples["full_task_return"] = sum(x[0].item() for x in collected)
    assert examples["full_task_events"] == 24.5
    assert 24.5 < examples["full_task_return"] <= 26.5
    print("v2 CPU reward examples:", {key: round(value, 6) for key, value in examples.items()})


@pytest.mark.parametrize("objective_version", [1, 2, 3])
def test_real_certified_cpu_replay_can_complete_all_physical_milestones(objective_version):
    root = Path(__file__).resolve().parents[2]
    scene = root / "artifacts/duplo_inspection/twocam/plate_scene.xml"
    bank_path = root / "artifacts/duplo_inspection/twocam/bank/references.npz"
    if not scene.exists() or not bank_path.exists():
        pytest.skip("Optional local measured rig bank and visual scene are unavailable")
    from face_visibility import FaceVisibility

    actual = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(actual)
    inner, reward = task(actual, objective_version=objective_version)
    vision = [
        FaceVisibility(actual, camera, width=1920, height=1080, min_visible_pixels=1000)
        for camera in ("cam_high", "cam_low")
    ]
    bank = np.load(bank_path)
    # The measured geometric bottom is within .324 mm of the floor here, but
    # contact starts during the actual opening. Contact plus settled open dwell
    # is still necessary: a near-floor pose alone never earns a release.
    clip = 0
    recorded = {key: bank[key][clip] for key in ("qpos", "qvel", "contacts")}
    events = dict(top=0.0, pinch=0.0, lift=0.0, face=0.0, setdown=0.0, reacquire=0.0, handoff=0.0)
    for frame in range(0, int(bank["lengths"][clip]), 4):
        data.qpos[:] = inner.physics.qpos[0].numpy()
        data.qpos[:13] = recorded["qpos"][frame]
        mujoco.mj_forward(actual, data)
        inner.physics.qpos[0] = torch.tensor(data.qpos, dtype=torch.float32)
        inner.physics.qvel[0, :12] = torch.tensor(recorded["qvel"][frame])
        inner.physics.jaw_xyz[0] = torch.tensor(
            data.geom_xpos[[inner.physics.fixed_tip_geom_id, inner.physics.moving_tip_geom_id]], dtype=torch.float32
        )
        inner.physics.sim.data.geom_xmat[0] = torch.tensor(data.geom_xmat, dtype=torch.float32)
        inner.contacts[0] = torch.tensor(recorded["contacts"][frame])
        reports = [v.measure(data) for v in vision]
        visible = torch.tensor([
            [reports[0][f].passed if f == "+z" else any(r[f].passed for r in reports) for f in FACE_NAMES]
        ])
        output = reward.step(
            inner,
            visible_faces=visible,
            live=torch.tensor([True]),
            wrong_grip=torch.tensor([False]),
            wrong_lift=torch.tensor([False]),
            command=inner.physics.qpos[:, :6],
        )
        for key in events:
            events[key] += float(output[3][f"milestone_event_{key}"].sum())
        assert not output[2].any(), (frame, output[3])
    assert reward.handoff.all(), (events, reward.face_mask, reward._stage)
    assert events == dict(top=1.0, pinch=1.0, lift=1.0, face=4.0, setdown=1.0, reacquire=1.0, handoff=1.0)
    assert (reward._approach_total <= 1.000001).all()
