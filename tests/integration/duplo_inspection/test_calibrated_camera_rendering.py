# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Real MuJoCo camera capture, calibrated metric depth, and dynamics checks."""

# ruff: file-ignore[implicit-namespace-package, too-many-locals, assert]

import tempfile
from pathlib import Path

import mujoco
import numpy as np

from examples.duplo_inspection.inspection_sensors import DEPTH_CAMERAS, InspectionSensors, encode, write_sensor_scene

_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = _ROOT / "artifacts/duplo_inspection/multiview/scene.xml"


def test_derived_camera_scene_has_bitwise_identical_dynamics() -> None:
    """Adding the optical rig preserves every measured integration step."""
    with tempfile.TemporaryDirectory() as directory:
        derived = write_sensor_scene(_SOURCE, Path(directory) / "scene_sensors.xml")
        models = [mujoco.MjModel.from_xml_path(str(path)) for path in (_SOURCE, derived)]
        data = [mujoco.MjData(model) for model in models]
        for field in ("body_mass", "body_inertia", "geom_friction", "geom_contype", "qpos0", "actuator_gainprm"):
            np.testing.assert_array_equal(getattr(models[0], field), getattr(models[1], field))
        for _ in range(50):
            for model, state in zip(models, data, strict=True):
                mujoco.mj_step(model, state)
            np.testing.assert_array_equal(data[0].qpos, data[1].qpos)
            np.testing.assert_array_equal(data[0].qvel, data[1].qvel)
        assert models[1].ncam == models[0].ncam + 2


def test_real_depth_matches_analytic_table_range_and_camera_contract() -> None:
    """Rendered metres agree with an unoccluded table patch within 5 mm."""
    with tempfile.TemporaryDirectory() as directory:
        derived = write_sensor_scene(_SOURCE, Path(directory) / "scene_sensors.xml")
        with InspectionSensors(derived) as sensors:
            pose = sensors.model.qpos0.copy()
            raw = sensors.capture(pose)
            calibration = sensors.calibration(pose)
            assert raw["depth"].shape == (2, 48, 64)
            assert raw["wrist_rgb"].shape == (64, 64, 3)
            assert raw["depth"].dtype == np.float32
            assert raw["wrist_rgb"].dtype == np.uint8
            for index, name in enumerate(DEPTH_CAMERAS):
                camera = calibration[name]
                rotation = np.asarray(camera["rotation_world_from_camera"])
                position = np.asarray(camera["position_world_m"])
                focal, _, cx, cy = camera["intrinsics_fx_fy_cx_cy"]
                yy, xx = np.mgrid[:48, :64]
                rays = np.stack([(xx - cx) / focal, -(yy - cy) / focal, -np.ones_like(xx)], axis=-1)
                rays @= rotation.T
                expected = -position[2] / rays[..., 2]
                # Allow the low-resolution renderer's millimetre-scale plane
                # bias and avoid the arm's occluded lower image area.
                np.testing.assert_allclose(raw["depth"][index, -5:, -8:], expected[-5:, -8:], atol=0.005)
                assert position[1] < 0
            before = encode(raw)
            sensors.data.qpos[:] = sensors.model.qpos0 + 0.1
            np.testing.assert_array_equal(before, sensors.encode(raw))


def test_real_batch_capture_equals_repeated_single_capture() -> None:
    """Model/context reuse cannot mix one sample's rendered images into another."""
    with tempfile.TemporaryDirectory() as directory:
        derived = write_sensor_scene(_SOURCE, Path(directory) / "scene_sensors.xml")
        with InspectionSensors(derived) as sensors:
            first = sensors.model.qpos0.copy()
            second = first.copy()
            second[0] += 0.2
            batch = sensors.capture(np.stack([first, second]))
            for index, pose in enumerate((first, second)):
                single = sensors.capture(pose)
                for key in single:
                    np.testing.assert_array_equal(batch[key][index], single[key])
