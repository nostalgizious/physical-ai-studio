# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""CPU native-MuJoCo comparisons for the batched training visibility reward."""

from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import torch
import warp as wp

from face_visibility import FaceVisibility
from twocam_camera_rig import configure_cameras
from twocam_ppo_visibility import CAMERA_NAMES, FACE_NAMES, InspectionVisibility


def _model(*, cropped=False, calibrated=True, distance=0.5, mesh=False):
    root = ET.fromstring("""<mujoco><asset/><worldbody>
      <geom name="plate_floor" type="box" size=".078 .078 .001" pos="0 0 -.001"/>
      <body name="gripper" pos="2 2 2"><freejoint/>
        <geom name="jaw_visual" type="box" size=".035 .035 .035" group="1"/>
        <camera name="wrist_rgb"/>
      </body>
      <body name="duplo_brick" pos="0 0 .05"><freejoint/>
        <geom name="brick_collision" type="box" size=".0159 .0159 .0096" group="3"/>
        <geom name="brick_visual" type="box" size=".0159 .0159 .0096" group="1"/>
      </body>
      <body name="bystander" pos="3 3 3"><freejoint/>
        <geom name="bystander_visual" type="box" size=".035 .035 .035" group="1"/>
      </body>
    </worldbody></mujoco>""")
    target = root.find(".//body[@name='duplo_brick']")
    for i, (x, y) in enumerate(((-.00795, -.00795), (-.00795, .00795), (.00795, -.00795), (.00795, .00795))):
        ET.SubElement(target, "geom", name=f"stud_{i}", type="cylinder", size=".00477 .0022",
                      pos=f"{x} {y} .0118", group="1", mass="0")
    configure_cameras(root, depth_crops=cropped)
    if not calibrated:
        world = root.find("worldbody")
        world.remove(world.find("geom[@name='plate_floor']"))
        high = root.find(".//camera[@name='cam_high']")
        low = root.find(".//camera[@name='cam_low']")
        high.attrib.update(pos=f"0 0 {distance + .05}", xyaxes="1 0 0 0 1 0", fovy="45")
        low.attrib.update(pos=f"{distance} 0 .05", xyaxes="0 1 0 0 0 1", fovy="45")
    if mesh:
        # Triangle faces must be ray-tested, rather than using a mesh's bounds.
        # This closed wedge has an empty upper half of its bounding box.
        ET.SubElement(root.find("asset"), "mesh", name="jaw_wedge", vertex=(
            "-.035 -.035 -.035 .035 -.035 -.035 .035 .035 -.035 -.035 .035 -.035 "
            "-.035 -.035 .035 .035 -.035 .035"), face=(
            "0 2 1 0 3 2 0 1 5 0 5 4 0 4 3 1 2 5 3 4 5 3 5 2"))
        jaw = root.find(".//geom[@name='jaw_visual']")
        jaw.attrib.update(type="mesh", mesh="jaw_wedge")
        jaw.attrib.pop("size")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class _Batch:
    """CPU test fixture only: install native forward-kinematic states in Warp."""

    def __init__(self, model, poses, *, grippers=None, bystanders=None):
        self.model = model
        self.states = []
        for i, (position, quaternion) in enumerate(poses):
            state = mujoco.MjData(model)
            for body_name, point, quat in (
                ("duplo_brick", position, quaternion),
                ("gripper", [2, 2, 2] if grippers is None else grippers[i], [1, 0, 0, 0]),
                ("bystander", [3, 3, 3] if bystanders is None else bystanders[i], [1, 0, 0, 0]),
            ):
                body = model.body(body_name).id
                address = model.jnt_qposadr[model.body_jntadr[body]]
                state.qpos[address:address + 7] = [*point, *quat]
            mujoco.mj_forward(model, state)
            self.states.append(state)
        self._install()

    def _install(self):
        model = self.model
        with wp.ScopedDevice("cpu"):
            self.sim = SimpleNamespace(mj_model=model, wp_model=mjw.put_model(model),
                                       wp_data=mjw.put_data(model, self.states[0], nworld=len(self.states)))
        for field in ("xpos", "xmat", "cam_xpos", "cam_xmat", "geom_xpos", "geom_xmat"):
            destination = wp.to_torch(getattr(self.sim.wp_data, field))
            values = np.stack([getattr(state, field) for state in self.states])
            destination.copy_(torch.from_numpy(values).reshape(destination.shape))
        self.inner = SimpleNamespace(num_envs=len(self.states), physics=SimpleNamespace(sim=self.sim, device="cpu"))
        self.visibility = InspectionVisibility(self.inner)


def _native(batch):
    passed = np.zeros((len(batch.states), 2, 5), dtype=bool)
    fractions = np.zeros_like(passed, dtype=float)
    pixels = np.zeros_like(passed, dtype=float)
    dots = np.zeros_like(passed, dtype=float)
    for ci, camera in enumerate(CAMERA_NAMES):
        visibility = FaceVisibility(batch.model, camera, width=1920, height=1080, min_visible_pixels=1000)
        for i, state in enumerate(batch.states):
            measured = visibility.measure(state)
            for fi, face in enumerate(FACE_NAMES):
                obs = measured[face]
                passed[i, ci, fi] = obs.passed
                fractions[i, ci, fi] = obs.visible_fraction
                pixels[i, ci, fi] = obs.visible_pixels
                dots[i, ci, fi] = obs.normal_dot
    return passed, fractions, pixels, dots


def test_calibrated_batch_matches_native_face_certification():
    model = _model(mesh=True)
    high, low = (model.camera(name).id for name in CAMERA_NAMES)
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    center = np.array([0, 0, .05])
    high_block = (center + state.cam_xpos[high]) / 2
    low_block = (center + state.cam_xpos[low]) / 2
    poses = [
        (center, [1, 0, 0, 0]),
        (center, [np.sqrt(.5), 0, 0, np.sqrt(.5)]),
        (center, [np.cos(.4), np.sin(.4), 0, 0]),
        (center, [1, 0, 0, 0]),
        (center, [1, 0, 0, 0]),
        ([4, 4, .05], [1, 0, 0, 0]),
        ([0, 0, 2], [1, 0, 0, 0]),
        ([-.23, 0, .05], [1, 0, 0, 0]),
    ]
    batch = _Batch(model, poses, grippers=[[2, 2, 2]] * 3 + [high_block] + [[2, 2, 2]] * 4,
                   bystanders=[[3, 3, 3]] * 4 + [low_block] + [[3, 3, 3]] * 3)
    result = batch.visibility.measure()
    passed, fractions, pixels, dots = _native(batch)
    assert result.dtype == torch.bool and result.shape == (len(poses), 5)
    np.testing.assert_array_equal(batch.visibility.last_passed_by_camera, passed)
    np.testing.assert_array_equal(result, passed.any(axis=1))
    np.testing.assert_allclose(batch.visibility.last_visible_fraction, fractions, atol=1e-6)
    np.testing.assert_allclose(batch.visibility.last_visible_pixels, pixels, atol=.5)
    np.testing.assert_allclose(batch.visibility.last_normal_dot, dots, atol=1e-6)
    assert result[0, 0]  # Native top camera sees the real studs-up face.
    assert not result[3, 0]  # Jaw mesh intersects the top camera's sight line.
    assert not batch.visibility.last_passed_by_camera[4, 1].any()  # Other brick blocks the side camera.
    assert not result[5:7].any()  # Outside FOV / behind cameras.
    # Repeated measure reads current simulation state and does not accrue dwell.
    torch.testing.assert_close(batch.visibility.measure(), result)


def test_face_order_and_orientation_follow_the_brick_frame():
    root2 = np.sqrt(.5)
    batch = _Batch(_model(calibrated=False), [([0, 0, .05], [1, 0, 0, 0]),
                                            ([0, 0, .05], [root2, 0, 0, root2]),
                                            ([0, 0, .05], [0, 1, 0, 0])])
    result = batch.visibility.measure()
    assert FACE_NAMES == ("+z", "+x", "-x", "+y", "-y")
    torch.testing.assert_close(result, torch.tensor([[1, 1, 0, 0, 0], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0]], dtype=torch.bool))


def test_native_pixel_footprint_prevents_tiny_face_credit():
    batch = _Batch(_model(calibrated=False, distance=5), [([0, 0, .05], [1, 0, 0, 0])])
    assert not batch.visibility.measure().any()
    assert batch.visibility.last_visible_fraction[0, 0, 0] >= .70
    assert 0 < batch.visibility.last_visible_pixels[0, 0, 0] < 1000


def test_native_sensor_coverage_is_independent_of_student_crop():
    poses = [([0, 0, .05], [1, 0, 0, 0]), ([-.15, 0, .08], [1, 0, 0, 0])]
    full = _Batch(_model(), poses).visibility
    crop = _Batch(_model(cropped=True), poses).visibility
    torch.testing.assert_close(full.measure(), crop.measure())
    torch.testing.assert_close(full.last_normal_dot, crop.last_normal_dot)
    torch.testing.assert_close(full.last_visible_fraction, crop.last_visible_fraction)
    torch.testing.assert_close(full.last_visible_pixels, crop.last_visible_pixels)


def test_collision_only_proxy_cannot_hide_visible_geometry():
    model = _model(calibrated=False)
    model.geom_group[model.geom("jaw_visual").id] = 3
    # Collision proxy fully covers cam_high's target ray, but is not rendered.
    batch = _Batch(model, [([0, 0, .05], [1, 0, 0, 0])], grippers=[[0, 0, .30]])
    assert batch.visibility.measure()[0, 0]


def test_occlusion_requires_first_hit_on_the_target():
    model = _model(calibrated=False)
    batch = _Batch(model, [([0, 0, .05], [1, 0, 0, 0])], grippers=[[0, 0, .30]])
    assert not batch.visibility.measure()[0, 0]
    assert batch.visibility.last_visible_fraction[0, 0, 0] == 0
    # A gripper behind the face does not occlude its image.
    body = model.body("gripper").id
    destination = wp.to_torch(batch.sim.wp_data.geom_xpos)
    ids = np.flatnonzero(model.geom_bodyid == body)
    destination[:, ids, 2] -= 1
    assert batch.visibility.measure()[0, 0]


def test_actual_rig_visual_meshes_match_native_certification_when_assets_available():
    from twocam_camera_rig import native_camera_model

    scene = Path(__file__).resolve().parents[2] / "artifacts/duplo_inspection/twocam/plate_scene.xml"
    if not scene.exists():
        pytest.skip("Generated rig scene and robot mesh assets are optional test inputs")
    model = native_camera_model(scene)
    batch = _Batch.__new__(_Batch)
    batch.model, batch.states = model, []
    body = model.body("duplo_brick").id
    address = model.jnt_qposadr[model.body_jntadr[body]]
    for quaternion in ([1, 0, 0, 0], [np.sqrt(.5), 0, 0, np.sqrt(.5)], [np.cos(.4), np.sin(.4), 0, 0]):
        state = mujoco.MjData(model)
        state.qpos[address + 2] += .08
        state.qpos[address + 3:address + 7] = quaternion
        mujoco.mj_forward(model, state)
        batch.states.append(state)
    batch._install()
    actual = batch.visibility.measure()
    passed, fractions, pixels, dots = _native(batch)
    np.testing.assert_array_equal(actual, passed.any(axis=1))
    np.testing.assert_array_equal(batch.visibility.last_passed_by_camera, passed)
    np.testing.assert_allclose(batch.visibility.last_visible_fraction, fractions, atol=1e-6)
    np.testing.assert_allclose(batch.visibility.last_visible_pixels, pixels, atol=.5)
    np.testing.assert_allclose(batch.visibility.last_normal_dot, dots, atol=1e-6)
