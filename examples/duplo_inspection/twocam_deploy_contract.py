# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Sensor and actuator conventions shared by the trained student and the follower."""

CAMERA_PROFILE = "studio-cad4bf20"
WRIST_SIZE = (48, 64)  # H, W
WRIST_RENDER_WH = (128, 72)
HEIGHT_CHANNELS = ("height_0_to_160mm", "seen", "confidence", "foreground", "top_luma", "side_luma")
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# Radians per unit network output, in SO-101 actuator order.
DELTA_SCALE = (0.1, 0.2, 0.4, 0.35, 0.35, 0.2)
ACTION_CLIP = 1.5
# Position actuator ctrlrange in the training plate_scene.xml. Physical limits
# can be narrower and are applied by the calibrated hardware adapter.
CTRL_LOW = (-1.91986, -1.74533, -1.69, -1.65806, -2.74385, -0.17453)
CTRL_HIGH = (1.91986, 1.74533, 1.69, 1.65806, 2.84121, 1.74533)
