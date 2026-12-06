# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Camera-only estimate of the brick the gripper hovers over.

Inputs are the public deployment sensors: the calibrated RGB height map built
from the top and side cameras (``twocam_rgb_height.RGBHeightMap``) and the six
joint encoders. Forward kinematics gives the jaw midpoint; a small network
(``visual_pickup_probe_dec06/handoff_localizer.ts``) reads the map around it and
returns the lateral offset to the brick; a second one
(``staged_inspection_dec06/jaw_orientation.ts``) returns the upright brick's
fourfold yaw. Both were fitted on train-split layouts only.

The estimate is the target's XY in the robot base frame and its yaw modulo 90
degrees. Looking again from a hover that is already close to the brick
(``refine``) reduces the tail of the first look.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch
from twocam_scene import YELLOW_CENTER

ROOT = Path(__file__).resolve().parents[2]
RIG = ROOT / "artifacts/duplo_inspection/twocam"
LOCALIZER = RIG / "visual_pickup_probe_dec06/handoff_localizer.ts"
YAW_MODEL = RIG / "staged_inspection_dec06/jaw_orientation.ts"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class ArmKinematics:
    """Forward kinematics of the jaw tips from six encoder angles (static model)."""

    def __init__(self, model: mujoco.MjModel):
        self.model, self.data = model, mujoco.MjData(model)
        self.qadr = [int(model.jnt_qposadr[model.joint(name).id]) for name in JOINTS]
        self.fixed = model.geom("fixed_jaw_sph_tip1").id
        self.moving = model.geom("moving_jaw_sph_tip1").id

    def tips(self, joints) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qadr] = np.asarray(joints, dtype=float)
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.geom_xpos[self.fixed].copy(), self.data.geom_xpos[self.moving].copy()

    def midpoint(self, joints) -> np.ndarray:
        fixed, moving = self.tips(joints)
        return (fixed + moving) * 0.5

    def jaw_axis(self, joints) -> np.ndarray:
        """Unit fixed-to-moving jaw direction in the base frame."""
        fixed, moving = self.tips(joints)
        return (moving - fixed) / np.linalg.norm(moving - fixed)


def full_frame(rgb: np.ndarray) -> np.ndarray:
    """A fixed-camera frame as the calibrated full 16:9 view.

    The D415 colour stream's 4:3 modes (640x480, as the VLA data was recorded) show
    the middle of the full 16:9 frame at the same vertical field of view. Such a
    frame is padded left and right with black, which the estimator reads as unseen.
    """
    rgb = np.asarray(rgb)
    h, w = rgb.shape[:2]
    if abs(w / h - 16 / 9) <= 0.02:
        return rgb
    if w / h > 16 / 9:
        raise ValueError("Fixed-camera frames must be 16:9 or a narrower crop of it")
    pad = round(h * 16 / 9) - w
    return np.pad(rgb, ((0, 0), (pad // 2, pad - pad // 2), (0, 0)))


def yellow_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels with the yellow plate's colour (rim and floor, lit or shaded)."""
    value = rgb.astype(np.float32) / 255
    red, green, blue = value[..., 0], value[..., 1], value[..., 2]
    chroma = value.max(-1) - value.min(-1)
    return (chroma > 0.25) & (red > 0.5) & (green > 0.55 * red + 0.12) & (blue < 0.5 * green)


class PlateAlignment:
    """Image shift that puts the yellow plate where the camera calibration expects it.

    The fixed cameras' calibration was fitted to one recording. A bumped tripod or a
    4:3 stream that is not the exact middle of the full frame moves the whole scene
    in the image by some pixels, which the height map would turn into a position
    error of the same size on the plate (about 1 mm per pixel at 480 lines). The
    yellow plate is always in view: the shift that best overlays its yellow pixels on
    the plate's calibrated outline is measured per camera and undone before the
    estimate. Bricks and the arm hide parts of the plate; they cost the overlay the
    same for every candidate shift.
    """

    HEIGHT = 240  # working resolution: 1 px is about 2 mm on the plate
    SEARCH = 30  # px at the working resolution, each way

    def __init__(self):
        from twocam_fixed_calibration import FIT_FLOOR_RADIUS_M, FIT_RIM_HEIGHT_M, FIT_RIM_RADIUS_M
        from twocam_rgb_height import project_points

        self.width = round(self.HEIGHT * 16 / 9)
        angle = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        rings = np.concatenate([np.c_[r * np.cos(angle), r * np.sin(angle), np.full(180, z)]
                                for r, z in ((FIT_FLOOR_RADIUS_M, 0.0), (FIT_RIM_RADIUS_M, FIT_RIM_HEIGHT_M))])
        yy, xx = np.mgrid[: self.HEIGHT, : self.width]
        self.expected = {}
        for camera in ("cam_high", "cam_low"):
            uv = project_points(rings, camera, (self.width, self.HEIGHT))
            self.expected[camera] = self._inside_hull(uv, xx + 0.5, yy + 0.5)
        self.last = {}

    @staticmethod
    def _inside_hull(points: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ordered = sorted(map(tuple, points.tolist()))

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        hull = []
        for sequence in (ordered, ordered[::-1]):
            half = []
            for point in sequence:
                while len(half) >= 2 and cross(half[-2], half[-1], point) <= 0:
                    half.pop()
                half.append(point)
            hull.extend(half[:-1])
        hull = np.asarray(hull)
        inside = np.ones(x.shape, dtype=bool)
        for a, b in zip(hull, np.roll(hull, -1, axis=0), strict=True):
            inside &= ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) >= 0
        return inside

    def measure(self, rgb: np.ndarray, camera: str) -> tuple[float, float] | None:
        """Observed-minus-calibrated plate position in pixels of ``rgb`` (x right, y down)."""
        frame = full_frame(rgb)
        h, w = frame.shape[:2]
        rows = (np.arange(self.HEIGHT) * h / self.HEIGHT).astype(int)
        cols = (np.arange(self.width) * w / self.width).astype(int)
        yellow = yellow_mask(frame[rows][:, cols])
        expected = self.expected[camera]
        if yellow.sum() < 0.25 * expected.sum():
            return None  # the plate is not visible as yellow: leave the frame alone
        n = self.SEARCH
        padded = np.pad(yellow, n)
        area = expected.sum()

        def score(dx: int, dy: int) -> float:
            moved = padded[n + dy: n + dy + self.HEIGHT, n + dx: n + dx + self.width]
            overlap = int((moved & expected).sum())
            return overlap / (area + int(moved.sum()) - overlap)

        # Coarse grid, then every pixel around its best cell.
        best = max((score(dx, dy), dx, dy) for dy in range(-n, n + 1, 4) for dx in range(-n, n + 1, 4))
        best = max((score(dx, dy), dx, dy)
                   for dy in range(max(-n, best[2] - 3), min(n, best[2] + 3) + 1)
                   for dx in range(max(-n, best[1] - 3), min(n, best[1] + 3) + 1))
        shift = (best[1] * h / self.HEIGHT, best[2] * h / self.HEIGHT)
        self.last[camera] = {"shift_px": [round(v, 1) for v in shift], "overlap": round(best[0], 3), "frame_height": h}
        return shift

    def apply(self, rgb: np.ndarray, camera: str, *, remeasure: bool = True) -> np.ndarray:
        """The full 16:9 frame, moved so the plate sits on its calibrated outline.

        ``remeasure=False`` reuses this camera's last measured shift (same frame size).
        """
        frame = full_frame(rgb)
        known = self.last.get(camera)
        if not remeasure and known is not None and known["frame_height"] == frame.shape[0]:
            shift = known["shift_px"]
        else:
            shift = self.measure(frame, camera)
        if shift is None:
            return frame
        dx, dy = round(shift[0]), round(shift[1])
        moved = np.zeros_like(frame)
        h, w = frame.shape[:2]
        moved[max(0, -dy): h - max(0, dy), max(0, -dx): w - max(0, dx)] = \
            frame[max(0, dy): h - max(0, -dy), max(0, dx): w - max(0, -dx)]
        return moved


class SceneEstimator:
    """Target XY and fourfold yaw from the RGB height map and the encoders."""

    def __init__(self, model: mujoco.MjModel, *, localizer: Path = LOCALIZER, yaw_model: Path = YAW_MODEL,
                 device: str = "cpu", align_plates: bool = False, save_looks: Path | None = None):
        self.alignment = PlateAlignment() if align_plates else None
        self.save_looks, self.looks_saved = save_looks, 0
        self.device = torch.device(device)
        self.kinematics = ArmKinematics(model)
        self.localizer = torch.jit.load(str(localizer), map_location=self.device).eval()
        self.yaw_model = torch.jit.load(str(yaw_model), map_location=self.device).eval()
        self.center = torch.tensor(YELLOW_CENTER, dtype=torch.float32, device=self.device)
        self._height_map = None

    @torch.no_grad()
    def estimate(self, heightmap: torch.Tensor, joints) -> tuple[np.ndarray, np.ndarray]:
        """``heightmap`` uint8 [N,6,64,64], ``joints`` [N,6] rad -> XY [N,2] m, yaw [N] rad."""
        joints = np.asarray(torch.as_tensor(joints).detach().cpu(), dtype=float).reshape(-1, 6)
        heightmap = torch.as_tensor(heightmap, device=self.device)
        if heightmap.ndim == 3:
            heightmap = heightmap[None]
        hover = torch.tensor(np.stack([self.kinematics.midpoint(q)[:2] for q in joints]), dtype=torch.float32,
                             device=self.device)
        target = hover + self.localizer(heightmap, hover - self.center)
        axes = self.yaw_model(heightmap, target - self.center)
        yaw = torch.atan2(axes[:, 1], axes[:, 0]) * 0.25
        return target.cpu().numpy().astype(float), yaw.cpu().numpy().astype(float)

    def from_rgb(self, top_rgb, side_rgb, joints) -> tuple[np.ndarray, float]:
        """One synchronized top/side pair from the calibrated mounts (hardware).

        With ``align_plates`` the frames may be 16:9 or the 4:3 middle of it, and are
        first moved so the yellow plate sits on its calibrated outline.
        """
        if self._height_map is None:
            from twocam_rgb_height import RGBHeightMap

            self._height_map = RGBHeightMap(device=self.device)
        if self.alignment is not None:
            top_rgb = self.alignment.apply(np.asarray(top_rgb), "cam_high")
            side_rgb = self.alignment.apply(np.asarray(side_rgb), "cam_low")
        xy, yaw = self.estimate(self._height_map.from_rgb(top_rgb, side_rgb), np.asarray(joints)[None])
        if self.save_looks is not None:
            self._save_look(top_rgb, side_rgb, np.asarray(joints), xy[0], float(yaw[0]))
        return xy[0], float(yaw[0])

    def _save_look(self, top_rgb, side_rgb, joints, xy, yaw) -> None:
        """Both aligned frames with the estimate and the jaw tips, for a person to check."""
        import cv2

        tips = self.kinematics.tips(joints)
        views = [draw_estimate(frame, camera, None, xy, yaw, tips)  # frames are already aligned: no shift
                 for camera, frame in (("cam_high", top_rgb), ("cam_low", side_rgb))]
        self.save_looks.mkdir(parents=True, exist_ok=True)
        self.looks_saved += 1
        cv2.imwrite(str(self.save_looks / f"look_{self.looks_saved:03d}.jpg"), np.concatenate(views, 1))


def draw_estimate(rgb: np.ndarray, camera: str, shift, xy, yaw: float, tips, colour=(0, 255, 0)) -> np.ndarray:
    """BGR copy of a fixed-camera frame with the estimate and the encoders' jaw tips drawn in.

    White: the yellow plate's rim. Square: the estimated brick's top face. Circles:
    the jaw tips by forward kinematics (magenta fixed, cyan moving). When cameras,
    joint calibration and arm position agree, the circles sit on the real jaw tips.
    ``shift`` is the plate alignment's measured image shift for this frame, if any.
    """
    import cv2
    from twocam_rgb_height import project_points
    from twocam_scene import LAYOUT, PLATE_FLOOR_Z

    image = np.ascontiguousarray(full_frame(rgb)[..., ::-1])
    h, w = image.shape[:2]
    origin = np.r_[YELLOW_CENTER, PLATE_FLOOR_Z]
    offset = np.zeros(2) if shift is None else np.asarray(shift, dtype=float)

    def pixels(points):
        return project_points(np.atleast_2d(points) - origin, camera, (w, h)) + offset

    angle = np.linspace(0, 2 * np.pi, 90)
    rim = np.c_[YELLOW_CENTER[0] + LAYOUT["plate_radius"] * np.cos(angle),
                YELLOW_CENTER[1] + LAYOUT["plate_radius"] * np.sin(angle), np.full(90, LAYOUT["plate_rim_height"])]
    cv2.polylines(image, [pixels(rim).round().astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * 0.0159 @ np.array([[c, s], [-s, c]])
    square = np.c_[np.asarray(xy) + corners, np.full(4, 0.0192)]
    cv2.polylines(image, [pixels(square).round().astype(np.int32)], True, colour, max(1, h // 240), cv2.LINE_AA)
    for tip, tint in zip(tips, ((255, 0, 255), (255, 255, 0)), strict=True):
        u, v = pixels(tip)[0]
        if np.isfinite(u + v):
            cv2.circle(image, (round(u), round(v)), max(3, h // 96), tint, max(1, h // 240), cv2.LINE_AA)
    return image


def yaw_error_deg(estimate, truth) -> np.ndarray:
    """Error between fourfold-symmetric yaws, degrees in [0, 45]."""
    difference = 4 * (np.asarray(estimate) - np.asarray(truth))
    return np.degrees(np.abs(np.arctan2(np.sin(difference), np.cos(difference))) / 4)
