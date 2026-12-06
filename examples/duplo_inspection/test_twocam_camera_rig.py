"""The heightmap must be a crop of the physical sensor and the wrist must follow the arm."""

from itertools import product
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from twocam_camera_rig import CELL_M, DEPTH_CAMERAS, GRID, HEIGHT_MAX_M, NATIVE_WH, configure_cameras
from twocam_wrist_calibration import WRIST_POS_M


def test_calibrated_rig_crops_and_wrist_mount():
    tree = ET.fromstring("""<mujoco><worldbody>
      <geom name="plate_floor" type="box" size=".1 .1 .001" pos=".18 -.03 0"/>
      <body name="gripper"><joint name="roll" axis="0 0 1"/><geom size=".02"/>
        <body name="camera_mount"><camera name="wrist_rgb"/></body>
      </body></worldbody></mujoco>""")
    configure_cameras(tree)
    full = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    configure_cameras(tree, depth_crops=True)
    cropped = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    assert cropped.ncam == full.ncam == 3
    assert len(tree.findall(".//geom[@name='wrist_cam_visual_lens']")) == 1
    data = mujoco.MjData(cropped)
    data.qpos[0] = 0.8
    mujoco.mj_forward(cropped, data)
    gripper = cropped.body("gripper").id
    wrist = cropped.camera("wrist_rgb").id
    np.testing.assert_allclose((data.cam_xpos[wrist] - data.xpos[gripper]) @ data.xmat[gripper].reshape(3, 3),
                               WRIST_POS_M, atol=1e-8)
    # A lens situated behind the camera pinhole in the external model would blind the sensor.
    lens_center = data.geom_xpos[cropped.geom("wrist_cam_visual_lens").id]
    assert (lens_center - data.cam_xpos[wrist]) @ data.cam_xmat[wrist].reshape(3, 3)[:, 2] > 0.007

    half = CELL_M * GRID / 2
    corners = np.array(list(product((-half, half), (-half, half), (-.01, HEIGHT_MAX_M)))) + [.18, -.03, 0]
    for name in DEPTH_CAMERAS:
        ci = cropped.camera(name).id
        fi = full.camera(name).id
        np.testing.assert_allclose(cropped.cam_pos[ci], full.cam_pos[fi])
        np.testing.assert_allclose(cropped.cam_quat[ci], full.cam_quat[fi])
        fx, fy, cx, cy = cropped.cam_intrinsic[ci]
        lo = (np.array([cx, cy]) - .5) / [fx, fy]
        hi = (np.array([cx, cy]) + .5) / [fx, fy]
        native = np.tan(np.deg2rad(full.cam_fovy[fi]) / 2) * np.array([NATIVE_WH[0] / NATIVE_WH[1], 1.])
        assert np.all(lo >= -native - 1e-6) and np.all(hi <= native + 1e-6)
        local = (corners - data.cam_xpos[ci]) @ data.cam_xmat[ci].reshape(3, 3)
        xy = local[:, :2] * [1, -1] / -local[:, 2:]
        # The crop covers the intersection of the projected grid envelope and sensor.
        assert np.all(lo <= np.maximum(-native, xy.min(axis=0)) + 1e-6)
        assert np.all(hi >= np.minimum(native, xy.max(axis=0)) - 1e-6)
