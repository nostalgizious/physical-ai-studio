# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Exercise the camera-only handoff using the standalone controller entry point."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def session_api(monkeypatch):
    """Import the scripts the same way as a camera driver launched from the example."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples/duplo_inspection"))
    import inspection_session

    return inspection_session


def controller(api, phases):
    """Build a known compact servo program to expose any unexpected advancement."""
    from student_distill import SensorActor

    n = len(phases) - 1
    programs = api.CommandProgram("example", np.zeros((n, 4, 6), np.float32), np.asarray(phases))
    return api.InspectionSession(
        SensorActor(272),
        programs,
        {"frames_per_action": 1, "residual_slew": 0.2, "residual_limits_rad": [0.01] * 6},
        1,
        np.zeros(6, np.float32),
    )


def exposure(usable=True):
    """Return a complete native camera packet or a synchronized optical outage."""
    return {
        "depth": np.full((2, 48, 64), 0.4 if usable else np.nan, np.float32),
        "wrist_rgb": np.zeros((64, 64, 3), np.uint8),
    }


def test_complete_motion_requires_optical_hover_and_every_face(session_api):
    session = controller(session_api, ["handoff", "handoff"])
    joints = np.zeros(6)
    faces = set(session_api.PHASE_FACES.values())
    session.observe(exposure(), 0.0)
    _, status = session.tick(0.0, joints, joints, faces, "grasp_confirmed")
    assert status == "hold_for_cameras"
    session.observe(exposure(), 0.02)
    session.tick(0.02, joints, joints, faces, "grasp_confirmed")
    target = session.last_target.copy()
    for time, observed, hover, expected in (
        (0.04, faces - {"-z"}, True, "await_hover_confirmation"),
        (0.06, faces, False, "await_hover_confirmation"),
        (0.08, faces, True, "holding_for_vla"),
    ):
        session.observe(exposure(), time)
        targets, status = session.tick(time, joints, joints, observed, "grasp_confirmed", hover_confirmed=hover)
        assert status == expected
        np.testing.assert_allclose(targets, np.tile(target, (4, 1)))


def test_failed_lift_waits_for_external_recovery_even_if_images_later_change(session_api):
    session = controller(session_api, ["lift_0", "handoff"])
    joints = np.zeros(6)
    for time in (0.0, 0.02):
        session.observe(exposure(), time)
        _, status = session.tick(time, joints, joints, set(), "failed_grasp")
    assert status == "request_grasp_recovery"
    session.observe(exposure(), 0.04)
    targets, status = session.tick(0.04, joints, joints, set(), "grasp_confirmed", hover_confirmed=True)
    assert status == "request_grasp_recovery"
    assert session.frame == 0
    np.testing.assert_array_equal(targets, np.zeros((4, 6)))


def test_outage_freezes_velocity_commands_until_two_fresh_packets(session_api):
    session = controller(session_api, ["approach"] * 9)
    joints = np.zeros(6)
    for time in (0.0, 0.02):
        session.observe(exposure(), time)
        session.tick(time, joints, joints, set(), "observe_again")
    before = session.frame
    for time, usable in ((0.08, False), (0.10, True)):
        session.observe(exposure(usable), time)
        targets, status = session.tick(time, joints, joints, set(), "observe_again")
        assert status == "hold_for_cameras"
        assert session.frame == before
        np.testing.assert_allclose(targets, np.tile(session.last_target, (4, 1)))
    session.observe(exposure(), 0.12)
    _, status = session.tick(0.12, joints, joints, set(), "observe_again")
    assert status == "inspection_active"
    assert session.frame == before + 1


def test_auxiliary_depth_fills_primary_holes_and_rejects_occlusions(session_api):
    from depth_geometry import DepthGeometry
    from inspection_sensors import DEPTH_CAMERAS

    geometry = DepthGeometry({
        name: {
            "position_world_m": [offset, 0, 0.20],
            "rotation_world_from_camera": np.eye(3),
            "intrinsics_fx_fy_cx_cy": [60, 60, 31.5, 23.5],
        }
        for name, offset in zip(DEPTH_CAMERAS, [0, 0.02], strict=True)
    })
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    rgb[20:28, 28:36, 0] = 210
    depths = np.full((2, 48, 64), np.nan, dtype=np.float32)
    depths[1, 22:26, 18:22] = 0.10
    tip = np.array([0.0, 0.0, 0.10])
    box = (25, 17, 39, 31)
    assert geometry.crop_at_gripper(box, rgb, depths, tip)
    depths[0] = 0.035
    assert not geometry.crop_at_gripper(box, rgb, depths, tip)


def test_exposure_bracket_requests_new_photos_and_preserves_direct_image(session_api):
    from inspection_images import capture_view

    captured = []
    red = np.full((64, 64, 3), 100, dtype=np.uint8)
    red[19:43, 18:46] = [200, 25, 10]

    def camera(diffuse, gain):
        captured.append((diffuse, gain))
        return red.copy() if diffuse and gain == 0.5 else np.full_like(red, 255)

    class RegisteredDepth:
        def crop_at_gripper(self, box, rgb, depth, tip):
            return np.array_equal(rgb, red)

        def held_part_bounds(self, box, rgb, tip):
            return box

    chosen = capture_view(camera, RegisteredDepth(), np.ones((2, 48, 64)), np.zeros(3), diffuse=True, bracket=True)
    assert captured == [(False, 1.0), (True, 1.0), (True, 0.5)]
    assert chosen.at_gripper and chosen.short_exposures == 1
    assert chosen.direct.min() == 255
    np.testing.assert_array_equal(chosen.selected, red)


def test_hover_requires_full_duration_at_a_coarse_recorder_cadence(session_api):
    from multiview_data import STATION, TARGET_QUAT, measure_hover

    time = np.arange(7) * 0.08
    qpos = np.zeros((len(time), 13))
    qpos[:, 6:9], qpos[:, 9:13] = STATION, TARGET_QUAT
    vel = np.zeros((len(time), 12))
    phase = np.full(len(time), "handoff")
    airborne = np.ones(len(time), dtype=bool)
    assert measure_hover(time, qpos, vel, phase, airborne)[1]
    assert not measure_hover(time[1:], qpos[1:], vel[1:], phase[1:], airborne[1:])[1]
    airborne[0] = False
    assert not measure_hover(time, qpos, vel, phase, airborne)[1]


def test_tapping_a_supported_brick_counts_only_once_before_actual_reacquisition(session_api):
    from multiview_data import regrasp_windows

    time = np.arange(39) * 0.08
    contacts = np.zeros((39, 3), dtype=bool)
    for held in (slice(0, 6), slice(20, 26), slice(33, 39)):
        contacts[held, :2] = True
    contacts[6:20, 2] = contacts[26:33, 2] = True
    contacts[[6, 13, 26], 0] = True
    airborne = contacts[:, :2].all(1) & ~contacts[:, 2]
    windows, reacquired = regrasp_windows(time, contacts, airborne)
    assert len(windows) == 2
    np.testing.assert_allclose(reacquired, time[[20, 33]])


def test_inspection_crop_includes_stud_rows_separated_by_reflections(session_api):
    from inspection_images import camera_crop

    image = np.full((128, 128, 3), 100, np.uint8)
    image[59:94, 39:90] = [180, 24, 18]
    for y in (30, 45):
        for x in (44, 68):
            image[y : y + 7, x : x + 10] = [180, 24, 18]
    crop = camera_crop(image)
    assert crop is not None
    x0, y0, x1, y1 = crop.box_xyxy
    assert y0 < 30 and y1 > 94 and x0 < 39 and x1 > 90
    np.testing.assert_array_equal(crop.pixels, image[y0:y1, x0:x1])


def test_detector_crop_contains_uncolored_half_of_a_held_sidewall(session_api):
    from depth_geometry import DepthGeometry
    from inspection_images import capture_view
    from inspection_sensors import DEPTH_CAMERAS

    geometry = DepthGeometry({
        name: {
            "position_world_m": [0.02, 0, 0.30],
            "rotation_world_from_camera": np.eye(3),
            "intrinsics_fx_fy_cx_cy": [60, 60, 31.5, 23.5],
        }
        for name in DEPTH_CAMERAS
    })
    tip = np.array([0.0, 0.0, 0.10])
    image = np.full((480, 640, 3), 100, dtype=np.uint8)
    # A sidewall extends down to row 286. Only its upper strip is red in this exposure.
    image[199:226, 218:300] = [180, 24, 18]
    image[226:287, 218:300] = 18
    depths = np.full((2, 48, 64), 0.20, dtype=np.float32)
    result = capture_view(lambda diffuse, gain: image, geometry, depths, tip, diffuse=False, bracket=False)
    assert result.at_gripper
    x0, y0, x1, y1 = result.crop.box_xyxy
    assert x0 < 218 and x1 >= 300 and y0 < 199 and y1 >= 287
    np.testing.assert_array_equal(result.crop.pixels, image[y0:y1, x0:x1])
