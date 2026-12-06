# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Device-free checks of the IK-plan controller: waiting, limits and the live loop."""

import time

import numpy as np
import pytest
from ikplan_controller import DONE, FAILED, LOOKING, PINCH, PLANNING, PLAY, SQUEEZE, IkPlanController, make_pool
from ikplan_limits import DECISION_S, JointLimits
from test_twocam_hardware import FakeArm, FakeCamera, measured_mapping
from twocam_hardware import CAMERA_NAMES, JointCalibration, run_live
from twocam_scene import YELLOW_CENTER

HOVER = np.array([0.244, -1.03, 0.785, 1.414, 1.536, 0.56])  # open jaws about 8 cm above the plate centre
TASK_LIMITS = JointLimits.from_degrees([-50, -100, -10, -90, -157, -5], [50, 90, 90, 95, 162, 90], 60.0)


class CentreBrick:
    """Stands in for the camera estimator: an upright brick at the plate centre."""

    def __init__(self, shift=(0.0, 0.0)):
        self.xy, self.calls = np.asarray(YELLOW_CENTER) + shift, 0

    def from_rgb(self, _top, _side, _joints):
        self.calls += 1
        return self.xy.copy(), 0.1


@pytest.fixture(scope="module")
def pool():
    with make_pool(1) as workers:
        yield workers


def drive(controller, decisions, *, real_time=True, jaw_stalls_on_brick=False):
    """Call step like the live loop does, feeding back each target as the applied command.

    ``jaw_stalls_on_brick``: the measured jaw stops at the brick width instead of
    following a tighter command, as it does with a brick between the jaws.
    """
    states, targets, slowest = [], [], 0.0
    for _ in range(decisions):
        measured = controller.applied.copy()
        if jaw_stalls_on_brick:
            measured[5] = max(measured[5], PINCH)
        began = time.monotonic()
        target = controller.step(None, None, None, measured, None)
        slowest = max(slowest, time.monotonic() - began)
        states.append(controller.state)
        targets.append(target)
        controller.set_applied(target)
        if controller.done:
            break
        if controller.state == PLANNING:
            time.sleep(DECISION_S) if real_time else controller.wait()
    return states, np.asarray(targets), slowest


def test_retime_keeps_the_path_and_obeys_the_speed_limit():
    limits = JointLimits.from_degrees([-90] * 6, [90] * 6, 20.0)
    targets = np.array([[0.0] * 6, [0.5, 0, 0, 0, -0.2, 0], [0.5, 0, 0, 0, -0.2, 0], [0.5, 0.01, 0, 0, -0.2, 0]])
    slow = limits.retime(targets, start=np.zeros(6))
    steps = np.abs(np.diff(np.vstack((np.zeros(6), slow)), axis=0))
    assert steps.max() <= np.radians(20.0) * DECISION_S + 1e-9
    assert all(np.any(np.all(np.isclose(slow, row), axis=1)) for row in targets)  # every waypoint is still visited
    assert len(slow) > len(targets) and np.allclose(slow[-1], targets[-1])
    assert limits.violations(slow)["shoulder_pan"]["samples_too_fast"] == 0


def test_servo_bound_matches_range_clip_then_speed():
    limits = JointLimits.from_degrees([-10] * 6, [10] * 6, 50.0)
    sent = limits.servo(np.full(6, 1.0), np.zeros(6))
    assert np.allclose(sent, np.radians(50.0) * DECISION_S)
    assert np.allclose(limits.servo(np.zeros(6), np.zeros(6)), 0)


def test_arm_stands_still_until_the_plan_arrives_then_plays_and_relooks(pool):
    estimator = CentreBrick()
    controller = IkPlanController(estimator, pool, look_frames=2, limits=TASK_LIMITS)
    controller.reset(HOVER)
    states, targets, slowest = drive(controller, 4000)
    planning = np.array([s in (LOOKING, PLANNING) for s in states])
    first_play = int(np.argmax(np.array(states) == PLAY))
    assert first_play > 2 and np.allclose(targets[:first_play], HOVER)  # no motion before the first plan
    assert slowest < 0.2  # a decision never blocks on the planner
    assert states[-1] == DONE and controller.failure is None
    assert [entry["stage"] for entry in controller.log] == ["inspection", "regrasp"]
    assert all(entry["usable"] and entry["waited_s"] > 0 for entry in controller.log)
    # The arm is also still while the second plan is made, at the withdrawn pose above the set-down.
    second = np.flatnonzero(planning[first_play:]) + first_play
    assert len(second) > 2 and np.allclose(targets[second], targets[second[0] - 1])
    assert estimator.calls == 4  # two looks per plan
    steps = np.abs(np.diff(targets, axis=0))
    assert steps.max() <= np.radians(60.0) * DECISION_S + 1e-6 and TASK_LIMITS.inside(targets)


def test_unplannable_estimate_or_rig_limits_fail_standing_still(pool):
    narrow = JointLimits.from_degrees([-50, -5, -10, -90, -110, -5], [50, 90, 90, 90, 110, 90], 20.0)
    for controller in (IkPlanController(CentreBrick((0.4, 0.0)), pool, look_frames=1),
                       IkPlanController(CentreBrick(), pool, look_frames=1, limits=narrow)):
        controller.reset(HOVER)
        states, targets, _ = drive(controller, 2000, real_time=False)
        assert states[-1] == FAILED and controller.failure and np.allclose(targets, HOVER)
        assert "failed" in controller.status


def test_grasp_check_continues_when_the_jaw_stalls_and_retries_when_it_closes(pool):
    held = IkPlanController(CentreBrick(), pool, look_frames=1, squeeze=SQUEEZE)
    held.reset(HOVER)
    states, targets, _ = drive(held, 4000, real_time=False, jaw_stalls_on_brick=True)
    checks = [entry["grasp_check"] for entry in held.log if "grasp_check" in entry]
    assert states[-1] == DONE and checks == ["held", "held"] and held.attempts == [0, 0]
    assert np.isclose(targets[:, 5].min(), PINCH - SQUEEZE)

    empty = IkPlanController(CentreBrick(), pool, look_frames=1, squeeze=SQUEEZE, retries=1)
    empty.reset(HOVER)
    states, targets, _ = drive(empty, 4000, real_time=False)
    checks = [entry["grasp_check"] for entry in empty.log if "grasp_check" in entry]
    assert states[-1] == FAILED and "no brick" in empty.failure and checks == ["empty", "empty"]
    plans = [entry for entry in empty.log if "imagined_ok" in entry]
    assert [entry["attempt"] for entry in plans] == [0, 1]  # looked and planned again after the empty lift
    assert empty.estimates[1].get("alternate_yaw")  # same estimate twice: try the other fourfold yaw
    assert np.allclose(targets[-1], targets[-2])  # it gave up standing still at the lifted pose


def test_plan_timeout_fails_standing_still(pool):
    controller = IkPlanController(CentreBrick(), pool, look_frames=1, plan_timeout_s=0.05)
    controller.reset(HOVER)
    states, targets, _ = drive(controller, 50)
    assert states[-1] == FAILED and "no plan" in controller.failure and np.allclose(targets, HOVER)
    controller.wait()


def test_live_loop_holds_through_planning_without_watchdog_faults(pool):
    mapping = measured_mapping()
    calibration = JointCalibration.from_dict(mapping)
    arm = FakeArm(calibration)
    arm.q = calibration.clamp_radians(HOVER)
    controller = IkPlanController(CentreBrick(), pool, relook=False)
    config = {"joint_calibration": mapping, "calibration_verified": True, "arm": {},
              "cameras": {name: {"width": 16, "height": 9} for name in CAMERA_NAMES},
              "timing": {"max_joint_age_s": 0.1, "max_servo_gap_s": 0.1}}
    report = run_live(controller, config, execute=True, seconds=1.2, arm_factory=lambda _: arm,
                      camera_factory=lambda _: FakeCamera())
    # Planning takes longer than this session: every command sent so far is the start pose.
    assert report["decisions"] >= 8 and controller.state == PLANNING
    assert arm.commands and all(np.allclose(q, arm.commands[0][1], atol=1e-6) for _, q in arm.commands)
    controller.wait()
