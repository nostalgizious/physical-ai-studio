# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Physical fixed-camera RGB calibration for the 20-episode deployment capture.

Fits the 180 mm flared plates in the native 1920x1080 top/side RGB recordings;
see ``twocam_fixed_fit.py`` and deployment_camera_fit/fixed/report.json. This
calibration describes the recorded RGB optical centres and axes, before any
virtual ROI. It does not claim to recover the separate D415 IR optical centre.

Contract: positions are metres relative to the yellow plate FLOOR centre in the
existing robot frame (+X forward, +Y left, +Z up). Add the scene's current yellow
floor position once. Camera axes are MuJoCo: +X image right, +Y image up, -Z
forward. Right and up are orthonormal; back = cross(right, up). Native images
have square pixels and a centred principal point (960,540), with distortion
unidentified from these partial, uncalibrated RGB views. Use SDK intrinsics for
physical unprojection when available; these pinhole parameters are a measured
simulation approximation, conditional on twocam_scene's approximate triangle.

The back-rim-only fit was rejected after front-rim validation exposed a focal /
height ambiguity. The selected fit uses both top rim and lower flared silhouette.
Residuals at plate contours are measured in pixels, not a metric pose guarantee.
Plate layout, rim dimensions and robot yaw were not surveyed; allow roughly
2-3 cm position and 3 deg orientation/FOV systematic error. RGB alone cannot
separate a common plate/robot yaw error or establish IR-to-RGB registration.
"""

from __future__ import annotations

NATIVE_SIZE_WH = (1920, 1080)
FIXED_NATIVE_SIZE = NATIVE_SIZE_WH
PRINCIPAL_POINT_PX = (960.0, 540.0)
STREAM_TO_CAMERA = {"top": "cam_high", "side": "cam_low"}
# position relative yellow floor, camera right, camera up, vertical FOV (degrees).
FIXED_CAMERAS = {
    "cam_high": (
        (0.0336155139, 0.3172053685, 0.5105382198),
        (-0.9934459251, -0.1044514822, 0.0464228573),
        (0.1134043890, -0.8498560620, 0.5146689406),
        44.0208214786,
    ),
    "cam_low": (
        (0.2409593039, 0.2681185481, 0.1082507447),
        (-0.8621535602, 0.5066195866, -0.0052757002),
        (-0.0446537221, -0.0656099907, 0.9968457123),
        44.8027917667,
    ),
}
# The scene triangle is a frame anchor, not a new survey of the real robot base.
FIT_PLATE_CENTERS_RELATIVE_YELLOW_M = {
    "yellow": (0.0, 0.0),
    "orange": (0.167, -0.076),
    "green": (0.149, 0.103),
}
FIT_RIM_RADIUS_M = 0.090
FIT_FLOOR_RADIUS_M = 0.078
FIT_RIM_HEIGHT_M = 0.0226
