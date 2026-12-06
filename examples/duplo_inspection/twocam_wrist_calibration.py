# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Studio wrist camera fit in the SO-101 gripper frame (metres).

The photo places the lens on positive Y, approximately level with the gripper
servo. This breaks the focal-length / distance ambiguity of the jaw outlines.
Axes are image right and up; the fixed optical direction is local camera -Z.
Fit at native 16:9 and reduce the entire image to the student's tensor size.
The 20 supplied episodes show hover approaches; they do not measure where a
held brick lands in a real closed grasp.
"""

WRIST_PARENT_BODY = "gripper"
WRIST_POS_M = (0.008468461, 0.059578902, -0.025000000)
WRIST_XYAXES = (0.997666339, -0.040447188, -0.055008186, 0.017845473, 0.932115523, -0.361721151)
WRIST_FOVY_DEG = 62.22446282
WRIST_NATIVE_SIZE_WH = (1920, 1080)
