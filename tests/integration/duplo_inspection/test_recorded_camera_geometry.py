# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Recorded rig camera identity, aspect ratio, and fixed landmark framing."""

# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, assert]

from pathlib import Path

import mujoco
import numpy as np

from examples.duplo_inspection.plate_vision import PlateCameras
from examples.duplo_inspection.recorded_camera import resize_camera_packet

_ROOT = Path(__file__).resolve().parents[3]
_TWOCAM = _ROOT / "artifacts/duplo_inspection/twocam/plate_scene.xml"
_HISTORICAL = _ROOT / "artifacts/duplo_inspection/plate/scene.xml"


def _project(rig: PlateCameras, camera_name: str, point: np.ndarray) -> np.ndarray:
    values = rig.calibration()[camera_name]
    rotation = values["rotation_world_from_camera"]
    local = rotation.T @ (point - values["position_world_m"])
    fx, fy, cx, cy = values["intrinsics_fx_fy_cx_cy"]
    return np.array([cx + fx * local[0] / -local[2], cy - fy * local[1] / -local[2]])


def test_recorded_rig_maps_low_and_high_serial_views_and_plate_landmarks() -> None:
    """Fixed plate landmarks agree with the three recorded 640x480 views."""
    with PlateCameras(_TWOCAM, recorded=True) as rig:
        assert rig.depth_cameras == ("cam_low", "cam_high")
        assert rig.depth_size == (72, 96)
        assert rig.wrist_size == (48, 64)
        assert rig.make_extractor().recorded
        # Visible outer rims at frame 20. The foreground green and left-hand
        # orange plates are clipped in the low image. The floor is 22.6 mm
        # below the rim; its projected centre is biased in a grazing view.
        rims = {
            "plate_floor": ([0.1788, -0.028], (281, 305, 591), (274, 154, 455)),
            "plate_orange_floor": ([0.3458, -0.104], (0, 312, 281), (124, 84, 301)),
            "plate_green_floor": ([0.3278, 0.075], (12, 370, 589), (88, 220, 293)),
        }
        theta = np.linspace(0, 2 * np.pi, 100)
        for center, low, high in rims.values():
            xy = center + 0.090 * np.column_stack((np.cos(theta), np.sin(theta)))
            ring = np.column_stack((xy, np.full(len(theta), 0.0226)))
            for camera, expected in zip(rig.depth_cameras, (low, high), strict=True):
                uv = np.array([_project(rig, camera, point) for point in ring])
                uv = (uv + 0.5) * (640 / 96) - 0.5
                actual = (max(0, uv[:, 0].min()), uv[:, 1].min(), uv[:, 0].max())
                np.testing.assert_allclose(actual, expected, atol=14)


def test_historical_scene_keeps_legacy_camera_geometry_and_capture_size() -> None:
    """Optical calibration only changes on the private recorded rig model."""
    with PlateCameras(_HISTORICAL) as rig:
        assert rig.depth_cameras == ("inspection", "depth_aux")
        assert rig.depth_size == (64, 96)
        assert rig.wrist_size == (64, 64)
        assert not rig.make_extractor().recorded
    with PlateCameras(_TWOCAM) as rig:
        assert rig.depth_cameras == ("cam_low", "cam_high")
        assert rig.model.camera("cam_high").fovy[0] == 42
        np.testing.assert_allclose(rig.model.camera("wrist_rgb").pos, [0.003, -0.065, -0.045])


def test_recorded_profile_retargets_historical_plate_cameras_without_scene_edits() -> None:
    """The normal historical scene also receives the low/high recorded geometry."""
    with PlateCameras(_HISTORICAL, recorded=True) as rig:
        assert rig.depth_cameras == ("inspection", "depth_aux")
        assert rig.depth_size == (72, 96)
        assert rig.wrist_size == (48, 64)
        center = rig.model.geom("plate_floor").pos
        np.testing.assert_allclose(rig.model.camera("inspection").pos - center, [0.248, 0.275, 0.111])
        np.testing.assert_allclose(rig.model.camera("depth_aux").pos - center, [0.0425, 0.3255, 0.5294])
        np.testing.assert_allclose(rig.model.camera("inspection").fovy[0], 43.2)
        np.testing.assert_allclose(rig.model.camera("depth_aux").fovy[0], 43.3)
        packet = rig.capture(rig.model.qpos0)
        assert packet["depth"].shape == (2, 72, 96)
        assert packet["depth_rgb"].shape == (2, 72, 96, 3)
        assert packet["wrist_rgb"].shape == (48, 64, 3)


def test_recorded_wrist_mount_frames_open_jaw_tips() -> None:
    """The fixed right and moving left fingertips match the Innomaker view."""
    with PlateCameras(_TWOCAM, recorded=True) as rig:
        rig.data.qpos[:6] = [0.10940166, -0.92905451, 0.94979010, 0.83579908, 1.71876634, 0.56]
        mujoco.mj_forward(rig.model, rig.data)
        measured = {
            "fixed_jaw_sph_tip1": (545, 295),
            "moving_jaw_sph_tip1": (275, 305),
        }
        for geom, reference in measured.items():
            projected = _project(rig, "wrist_rgb", rig.data.geom_xpos[rig.model.geom(geom).id]) * 10
            assert np.linalg.norm(projected - reference) < 25


def test_native_metric_packet_and_resized_packet_produce_identical_student_features() -> None:
    """A hardware caller and simulation share the exact range/contour preprocessing."""
    with PlateCameras(_TWOCAM, recorded=True) as rig:
        packet = rig.capture(rig.model.qpos0)
        # Upsample all streams by whole pixels to make a known native test frame.
        native = {
            "depth": packet["depth"].repeat(2, -2).repeat(2, -1),
            "depth_rgb": packet["depth_rgb"].repeat(2, -3).repeat(2, -2),
            "wrist_rgb": packet["wrist_rgb"].repeat(2, -3).repeat(2, -2),
        }
        raw_extractor = rig.make_extractor()
        joints = rig.model.qpos0[:6]
        cue = raw_extractor.cue_from_joints(joints)
        native_features = raw_extractor.features(native, None, cue, joints)
        prepared = resize_camera_packet(native, rig.depth_size, rig.wrist_size)
        np.testing.assert_array_equal(native_features, rig.make_extractor().features(prepared, None, cue, joints))
