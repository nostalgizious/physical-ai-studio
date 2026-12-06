# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Two-camera, one-set-down SO-101 inspection with a direct VLA handoff.

Sequence (all motion is contact-executed in MuJoCo; the brick is never teleported):

0. ``view_top_prepick``: open-jaw hover above the brick; the wrist camera and
   ``cam_high`` see the studded top before it is hidden by the palm.
1. Grasp 1 (side pinch, palm over the studs). Two held views, each showing one
   free side face to ``cam_low`` and, when reachable, the fingertip-end face
   (underside) or the same side face to ``cam_high``.
2. One supported set-down that tips the brick a quarter turn
   (``MultiViewTrial.place_and_release``), then grasp 2 on the other face pair.
3. Grasp 2: two held views of the remaining side faces (+ underside again).
4. Directly to the handoff hover at the station, still holding the brick. No
   reseat: the VLA takes over from this stopped, closed-jaw hover.

Poses are chosen by ``ViewPlanner``: it searches the five arm joints for the
measured brick-in-gripper transform so that requested faces point at requested
cameras, keeps the brick inside a workspace box above the plate rim, prefers
short joint moves, and verifies the winner with ray-tested face visibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
from face_visibility import FACE_NAMES, FaceVisibility
from regrasp_planner import _MIN_LIFT_HEIGHT, MultiViewTrial
from scipy.optimize import least_squares, minimize
from twocam_scene import INSPECT_POINT, PLATE_FLOOR_Z, YELLOW_CENTER

# Every held view and the handoff hover happen 12 cm above the yellow plate centre,
# where both rig cameras are aimed (twocam_scene.LAYOUT).
STATION = INSPECT_POINT

CAMERAS = ("cam_high", "cam_low")
FACE_AXES = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1), "+z": (2, 1), "-z": (2, -1)}
OPPOSITE = {"+x": "-x", "-x": "+x", "+y": "-y", "-y": "+y", "+z": "-z", "-z": "+z"}
RENDER_WIDTH, RENDER_HEIGHT = 1920, 1080
# A face is credited when >=70 % of it is unoccluded at >= 0.55 normal cosine and
# covers >= 1000 px in a 1920x1080 frame (the 640x480 audit used 250 px).
MIN_VISIBLE_PIXELS = 1000.0
# Held views stay within +-1.5 cm (xy) and +-1 cm (z) of the inspection point.
VIEW_TOLERANCE = np.array([0.015, 0.015, 0.010])
BOX_LO = INSPECT_POINT - VIEW_TOLERANCE
BOX_HI = INSPECT_POINT + VIEW_TOLERANCE
MIN_BOTTOM_Z = 0.065
_MIN_GRASPS = 2
_MIN_RELEASES = 1
_MIN_SUPPORTED_RELEASE = 0.24
_MAX_STATION_ERROR = 0.03
_MAX_HANDOFF_TILT_DEG = 20.0
_MAX_HANDOFF_DRIFT = 0.004
HANDOFF_MAX_REPITCH = 0.12
HANDOFF_FULL_FIT_DEG = 8.0  # above this tilt, refit all joints for studs-up
# Near the base (yellow plate 14 cm from the pan axis) the wrist-flex limit stops a
# vertical gripper at 12 cm; the closest studs-up hover sits ~6 mm off the point.
HANDOFF_FIT_POSITION_TOL = 0.012
# Close the jaws this far below the brick centre (fingertip midpoint), so the brick
# sits deeper in the jaws. At 0 mm it creeps ~8 mm toward the tips over four
# reorientations and the pinch fades to <1 N; 4-7 mm deeper holds 19-21 N with no slip.
GRASP_DEPTH = 0.006
# Lowest hover/approach/lift height above the grasp centre that highest_ik falls back to.
MIN_HOVER_HEIGHT = 0.035
# Bricks farther than this from the plate centre are pinched with the moving jaw opening
# toward the centre (it otherwise swings into the rim on the +y side) and with
# JAW_CLEARANCE between the fixed jaw and the brick face on the way down (at zero
# clearance it lands on the studs); the closing jaw pushes the brick onto the fixed one.
# On the robot-base side (130-180 deg from +x) the unsigned pinch works better: the
# bank generator re-plans a failed signed clip once with allow_signed_jaw=False.
SIGNED_JAW_RADIUS = 0.025
JAW_CLEARANCE = 0.003
NEUTRAL = INSPECT_POINT + np.array([0.0, 0.0, 0.02])


def make_visibility(model: mujoco.MjModel, camera: str) -> FaceVisibility:
    """Face visibility at D415 colour resolution (wrist camera keeps its 640x480 audit)."""
    if camera == "wrist_rgb":
        return FaceVisibility(model, camera)
    return FaceVisibility(model, camera, width=RENDER_WIDTH, height=RENDER_HEIGHT, min_visible_pixels=MIN_VISIBLE_PIXELS)


@dataclass
class ViewRequest:
    """Faces that should point at cameras in one held pose: (camera, face, weight)."""

    name: str
    targets: list[tuple[str, str, float]]
    required: list[tuple[str, str]] = field(default_factory=list)
    anchor: np.ndarray | None = None  # joints the pose should stay close to (e.g. the handoff)
    anchor_weight: float = 0.0


class ViewPlanner:
    """Choose arm joints that present requested brick faces to fixed cameras."""

    def __init__(self, trial: MultiViewTrial, rng: np.random.Generator) -> None:
        self.trial, self.model, self.rng = trial, trial.model, rng
        self.vd = mujoco.MjData(self.model)
        self.arm_qadr = trial.qadr[:5]
        self.grip_qadr = trial.qadr[5]
        self.grip_bid = self.model.body("gripper").id
        brick_joint = self.model.body_jntadr[trial.brick_bid]
        self.brick_qadr = int(self.model.jnt_qposadr[brick_joint])
        self.half = np.asarray(self.model.geom_size[trial.brick_gid], dtype=float)
        mujoco.mj_kinematics(self.model, self.vd)
        mujoco.mj_comPos(self.model, self.vd)
        mujoco.mj_camlight(self.model, self.vd)
        self.cam_pos = {name: self.vd.cam_xpos[self.model.camera(name).id].copy() for name in CAMERAS}
        self.visibility = {name: make_visibility(self.model, name) for name in CAMERAS}
        lo = self.model.jnt_range[trial.jids[:5], 0] + 0.04
        hi = self.model.jnt_range[trial.jids[:5], 1] - 0.04
        lo[0], hi[0] = -0.6, 0.6
        lo[2] = max(lo[2], 0.20)  # keep the above-table elbow branch used by the planner
        hi[1] = min(hi[1], -0.025)
        self.lo, self.hi = lo, hi
        self.p_rel = np.zeros(3)
        self.r_rel = np.eye(3)
        self.opening = 0.16

    # ----- grasp model -------------------------------------------------------------
    def set_grasp(self) -> dict:
        """Freeze the measured brick-in-gripper transform after a lift."""
        data = self.trial.data
        rg = data.xmat[self.grip_bid].reshape(3, 3)
        pg = data.xpos[self.grip_bid]
        rb = data.xmat[self.trial.brick_bid].reshape(3, 3)
        self.p_rel = rg.T @ (data.xpos[self.trial.brick_bid] - pg)
        self.r_rel = rg.T @ rb
        self.opening = float(data.qpos[self.grip_qadr])
        jaw = data.geom_xpos[self.trial.moving_id] - data.geom_xpos[self.trial.fixed_id]
        jaw /= np.linalg.norm(jaw)
        clamped = int(np.argmax(np.abs(rb.T @ jaw)))
        toward_wrist = rg[:, 2]
        free = [f for f in FACE_NAMES if FACE_AXES[f][0] != clamped]
        palm = max(free, key=lambda f: FACE_AXES[f][1] * rb[:, FACE_AXES[f][0]] @ toward_wrist)
        tip = OPPOSITE[palm]
        sides = [f for f in free if f not in (palm, tip)]
        return {"clamped_axis": "xyz"[clamped], "palm_face": palm, "fingertip_face": tip, "side_faces": sides}

    def brick_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.vd.qpos[self.arm_qadr] = q
        self.vd.qpos[self.grip_qadr] = self.opening
        mujoco.mj_kinematics(self.model, self.vd)
        rg = self.vd.xmat[self.grip_bid].reshape(3, 3)
        return self.vd.xpos[self.grip_bid] + rg @ self.p_rel, rg @ self.r_rel

    def _place_brick(self, q: np.ndarray) -> None:
        position, rotation = self.brick_pose(q)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        self.vd.qpos[self.brick_qadr : self.brick_qadr + 3] = position
        self.vd.qpos[self.brick_qadr + 3 : self.brick_qadr + 7] = quat
        mujoco.mj_kinematics(self.model, self.vd)
        mujoco.mj_comPos(self.model, self.vd)
        mujoco.mj_camlight(self.model, self.vd)

    # ----- analytic objective ------------------------------------------------------
    def face_dot(self, position: np.ndarray, rotation: np.ndarray, camera: str, face: str) -> float:
        axis, sign = FACE_AXES[face]
        normal = sign * rotation[:, axis]
        center = position + normal * self.half[axis]
        direction = self.cam_pos[camera] - center
        return float(normal @ direction / np.linalg.norm(direction))

    def bottom_z(self, position: np.ndarray, rotation: np.ndarray) -> float:
        return float(position[2] - np.abs(rotation[2]) @ self.half)

    def cost(self, q: np.ndarray, request: ViewRequest, previous: np.ndarray) -> float:
        position, rotation = self.brick_pose(np.clip(q, self.lo, self.hi))
        value = 0.0
        for camera, face, weight in request.targets:
            value += weight * (1.0 - self.face_dot(position, rotation, camera, face)) ** 2
        value += 3e4 * float(np.sum(np.maximum(0, BOX_LO - position) ** 2 + np.maximum(0, position - BOX_HI) ** 2))
        value += 3e4 * max(0.0, MIN_BOTTOM_Z - self.bottom_z(position, rotation)) ** 2
        value += 300.0 * float(np.sum((position - STATION) ** 2))
        value += 0.01 * float(np.sum((q - previous) ** 2))
        if request.anchor is not None:
            value += request.anchor_weight * float(np.sum((q - request.anchor) ** 2))
        value += 1e3 * float(np.sum(np.maximum(0, self.lo - q) ** 2 + np.maximum(0, q - self.hi) ** 2))
        return value

    # ----- search ------------------------------------------------------------------
    def path_clear(self, start: np.ndarray, goal: np.ndarray, steps: int = 16) -> bool:
        """Joint-space min-jerk path keeps the held brick above the plate rim."""
        for u in np.linspace(0, 1, steps):
            position, rotation = self.brick_pose(start + u * (goal - start))
            if self.bottom_z(position, rotation) < 0.04:
                return False
        return True

    def verify(self, q: np.ndarray, request: ViewRequest) -> dict:
        self._place_brick(q)
        report = {}
        for camera in CAMERAS:
            measured = self.visibility[camera].measure(self.vd)
            report[camera] = {
                face: {
                    "passed": obs.passed,
                    "normal_dot": round(obs.normal_dot, 3),
                    "visible_fraction": round(obs.visible_fraction, 3),
                    "visible_pixels": round(obs.visible_pixels, 1),
                }
                for face, obs in measured.items()
                if obs.passed or any(face == f and camera == c for c, f, _ in request.targets)
            }
        return report

    def plan(self, request: ViewRequest, previous: np.ndarray, samples: int = 3000) -> tuple[np.ndarray, dict]:
        """Return five arm joints and the ray-tested visibility for a view request."""
        candidates = self.rng.uniform(self.lo, self.hi, size=(samples, 5))
        scores = np.array([self.cost(q, request, previous) for q in candidates])
        seeds = [previous, *candidates[np.argsort(scores)[:6]]]
        refined = []
        for seed in seeds:
            result = minimize(
                self.cost,
                np.clip(seed, self.lo, self.hi),
                args=(request, previous),
                method="Powell",
                bounds=list(zip(self.lo, self.hi, strict=True)),
                options={"maxiter": 3000, "xtol": 1e-4, "ftol": 1e-7},
            )
            refined.append((float(result.fun), np.clip(result.x, self.lo, self.hi)))
        refined.sort(key=lambda item: item[0])
        ranked = []
        for value, q in refined:
            report = self.verify(q, request)
            required_ok = all(report[c].get(f, {}).get("passed", False) for c, f in request.required)
            achieved = sum(
                weight * report[c].get(f, {}).get("visible_fraction", 0.0) for c, f, weight in request.targets
            )
            ranked.append(((required_ok, self.path_clear(previous, q), achieved, -value), q, report))
        key, q, report = max(ranked, key=lambda item: item[0])
        return q, {"request": request.name, "required_ok": key[0], "path_clear": key[1], "visibility": report}

    def plan_upright(self, center: np.ndarray, seeds: list[np.ndarray], previous: np.ndarray) -> np.ndarray:
        """Joints that hold the brick at ``center`` with its studs pointing straight up."""

        def cost(q: np.ndarray) -> float:
            position, rotation = self.brick_pose(np.clip(q, self.lo, self.hi))
            return (
                1e4 * float(np.sum((position - center) ** 2))
                + 100.0 * (1.0 - float(rotation[2, 2]))
                + 0.002 * float(np.sum((q - previous) ** 2))
                + 1e3 * float(np.sum(np.maximum(0, self.lo - q) ** 2 + np.maximum(0, q - self.hi) ** 2))
            )

        starts = [*seeds, *self.rng.uniform(self.lo, self.hi, size=(4, 5))]
        results = [
            minimize(
                cost,
                np.clip(seed, self.lo, self.hi),
                method="Powell",
                bounds=list(zip(self.lo, self.hi, strict=True)),
                options={"maxiter": 4000, "xtol": 1e-5, "ftol": 1e-9},
            )
            for seed in starts
        ]
        return np.clip(min(results, key=lambda r: r.fun).x, self.lo, self.hi)


class TwoCamTrial(MultiViewTrial):
    """Measured two-camera inspection rollout ending in a held VLA handoff."""

    def __init__(self, model: mujoco.MjModel, seed: int = 0) -> None:
        super().__init__(model)
        self.planner = ViewPlanner(self, np.random.default_rng(seed))
        self.plan_log: list[dict] = []

    # World-xy direction the grasp IK closes the jaws along (None: world Y, as in Trial.ik).
    jaw_target: np.ndarray | None = None
    # True: jaw_target is the signed fixed->moving jaw direction, not just an axis.
    jaw_signed: bool = False
    # False: never sign the pinch (re-plan fallback); signed_grasps counts signed acquires.
    allow_signed_jaw: bool = True
    signed_grasps: int = 0

    def ik(self, center: np.ndarray, opening: float, seed: np.ndarray | None = None) -> np.ndarray:
        """``Trial.ik`` with the jaw axis along ``jaw_target`` instead of world Y.

        The base IK keeps the jaws across world Y, which only admits small spawn yaw:
        at 35-45 deg they pinch near the brick diagonal and the lift or the first wrist
        rotation drops it. Squaring the pinch to the brick faces removes that limit.
        """
        if self.jaw_target is None:
            return super().ik(center, opening, seed)
        try:
            return self._square_ik(center, opening, seed, weight=2.0)
        except ValueError:
            # Jaws rolled far off the radial plane cannot stay level while the gripper
            # is pitched 8-10 cm above a brick near the base (approach and lift poses):
            # let the position win. The pinch pose itself, at the plate, stays exact.
            return self._square_ik(center, opening, seed, weight=0.3)

    def highest_ik(self, center: np.ndarray, height: float, opening: float) -> tuple[np.ndarray, float]:
        """``ik`` at ``height`` above ``center``, lowered in 5 mm steps (to 3.5 cm) where unreachable.

        Next to the robot base the wrist-flex limit caps the jaw midpoint's height
        above the plate (about 5.5 cm at 125 mm from the base, 4 cm at 105 mm), while
        the brick itself stays reachable over the whole yellow plate. Central bricks
        keep the nominal heights, so their clips are unchanged.
        """
        while True:
            try:
                return self.ik(center + np.array([0.0, 0.0, height]), opening), height
            except ValueError:
                height -= 0.005
                if height < MIN_HOVER_HEIGHT - 1e-9:
                    raise

    def hover_ik(self, center: np.ndarray, opening: float) -> np.ndarray:
        q, self.hover_height = self.highest_ik(center, 0.075, opening)
        return q

    def _square_ik(self, center: np.ndarray, opening: float, seed: np.ndarray | None, weight: float) -> np.ndarray:
        target = self.jaw_target
        lo = self.model.jnt_range[self.jids[:5], 0] + 0.035
        hi = self.model.jnt_range[self.jids[:5], 1] - 0.035
        hi[1] = min(hi[1], -0.05)
        lo[2] = max(lo[2], 0.25)
        start = np.clip(self._ik_cache if seed is None else seed, lo, hi)
        preferred = np.clip(np.array([0.0, -0.5, 0.95, 0.8, 1.55]), lo, hi)
        weights = np.array([0.09, 0.09, 0.09, 0.09, 0.02])  # roll is set by the alignment term

        signed = self.jaw_signed

        def residual(q: np.ndarray) -> np.ndarray:
            fixed, moving = self._tip_geometry(q, opening)
            axis = (moving - fixed) / np.linalg.norm(moving - fixed)
            if signed:
                align = weight * (axis[:2] - target[:2])
            else:
                align = [weight * (axis[0] * target[1] - axis[1] * target[0])]  # sign-agnostic misalignment
            return np.r_[30 * ((fixed + moving) / 2 - center), weight * axis[2], align, weights * (q - preferred)]

        seeds = [start, preferred]
        if signed:  # the requested sign may be half a wrist turn from both seeds
            for seed_q in (start, preferred):
                flipped = seed_q.copy()
                flipped[4] += np.pi if flipped[4] + np.pi <= hi[4] else -np.pi
                seeds.append(np.clip(flipped, lo, hi))
        candidates = [least_squares(residual, c, bounds=(lo, hi), max_nfev=80, ftol=2e-5, xtol=2e-5, gtol=2e-5)
                      for c in seeds]
        q = min(candidates, key=lambda candidate: np.linalg.norm(candidate.fun)).x
        fixed, moving = self._tip_geometry(q, opening)
        error = np.linalg.norm((fixed + moving) / 2 - center)
        if error > 0.004:
            raise ValueError(f"IK target unreachable, position error {error:.3f} m")
        self._ik_cache = q.copy()
        return np.r_[q, opening]

    def _square_jaw_target(self, index: int) -> np.ndarray:
        """Brick face normal (world xy) to pinch along: the horizontal brick axis nearest
        world Y for the first grasp; for the regrasp, the axis the first grasp did not
        clamp, so the two grasps expose all four side faces."""
        rotation = self.data.body(self.brick_bid).xmat.reshape(3, 3)
        local = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]
        if index > 0 and self.grasp_events:
            first = np.abs(np.asarray(self.grasp_events[0]["brick_local_jaw_axis"]))
            local = [local[int(first[0] > first[1])]]  # the axis grasp 0 did not clamp
        candidates = [rotation @ axis for axis in local]
        best = max(candidates, key=lambda world: abs(world[1]) / max(1e-9, np.linalg.norm(world[:2])))
        target = np.r_[best[:2], 0.0] / np.linalg.norm(best[:2])
        inward = np.r_[YELLOW_CENTER - self.pose()[:2], 0.0]
        self.jaw_signed = bool(self.allow_signed_jaw and np.linalg.norm(inward) > SIGNED_JAW_RADIUS)
        if self.jaw_signed and target @ inward < 0:
            target = -target  # moving jaw opens toward the plate centre, away from the rim
        return target

    def acquire(self, index: int, clearance: float = 0.095, depth: float = GRASP_DEPTH) -> bool:
        """``MultiViewTrial.acquire`` with the fingertips ``depth`` below the brick centre."""
        self.jaw_target = self._square_jaw_target(index)
        if self.jaw_signed and not self._signed_reachable(depth):
            self.jaw_signed = False  # wrist roll cannot give that sign here: pinch as before
        self.signed_grasps += self.jaw_signed
        try:
            return self._acquire(index, clearance, depth)
        finally:
            self.jaw_target = None
            self.jaw_signed = False

    def _grasp_center(self, depth: float) -> np.ndarray:
        center = self.pose().copy()
        center[2] += 0.002 - depth
        return center

    def _signed_reachable(self, depth: float) -> bool:
        """Probe (IK only, no motion) the signed, offset descend and approach poses."""
        cache = self._ik_cache.copy()
        center = self._grasp_center(depth) - JAW_CLEARANCE * self.jaw_target
        try:
            self.highest_ik(center, 0.075 + depth, self.pinch)
            self.ik(center, self.pinch)
            return True
        except ValueError:
            return False
        finally:
            self._ik_cache = cache

    def _acquire(self, index: int, clearance: float, depth: float) -> bool:
        center = self._grasp_center(depth)
        # Signed pinch: fixed jaw JAW_CLEARANCE off its face until the moving jaw closes.
        target = center - JAW_CLEARANCE * self.jaw_target if self.jaw_signed else center
        above, approach_height = self.highest_ik(target, 0.075 + depth, self.pinch)
        above[-1] = self.opening
        self.advance(above, 1.20, f"approach_{index}")
        down = self.ik(target, self.pinch)
        down[-1] = self.opening
        self.advance(down, 1.20, f"descend_{index}")
        closed = down.copy()
        closed[-1] = self.pinch
        self.advance(closed, 0.80, f"pinch_{index}")
        self.advance(closed, 0.40, f"settle_grasp_{index}")
        lifted, lift_height = self.highest_ik(center, clearance + depth, self.pinch)
        self.advance(lifted, 1.40, f"lift_{index}")
        contacts = self.frames[-1]["contacts"]
        success = bool(
            self.pose()[2] > _MIN_LIFT_HEIGHT
            and contacts["fixed_jaw"] > 0
            and contacts["moving_jaw"] > 0
            and contacts["table"] == 0,
        )
        span = self.data.geom(self.moving_id).xpos - self.data.geom(self.fixed_id).xpos
        axis = self.data.body(self.brick_bid).xmat.reshape(3, 3).T @ (span / np.linalg.norm(span))
        self.grasp_events.append({
            "index": index,
            "lifted": success,
            "time": float(self.data.time),
            "depth_m": depth,
            "approach_height_m": approach_height,
            "signed_jaw": self.jaw_signed,
            "lift_height_m": lift_height,
            "brick_local_jaw_axis": axis.tolist(),
        })
        return success

    def transit(self, goal: np.ndarray, phase: str) -> None:
        """Move to ``goal``; detour through the neutral hover if the straight joint
        path would bring the held brick below the plate rim."""
        if not self.planner.path_clear(self.command[:5].copy(), goal[:5]):
            neutral = self.ik(NEUTRAL, self.pinch)
            self.advance(neutral, self.move_time(neutral), f"via_{phase}")
        self.advance(goal, self.move_time(goal), phase)

    def move_time(self, goal: np.ndarray) -> float:
        return float(np.clip(0.6 + 0.55 * np.abs(goal[:5] - self.command[:5]).max(), 0.8, 1.8))

    def present(self, request: ViewRequest, hold: float = 0.45) -> None:
        # The brick can pivot slowly about the jaw axis during reorientation; plan
        # every view from the grasp as it is measured now, not as it was at lift-off.
        self.planner.set_grasp()
        q, report = self.planner.plan(request, self.command[:5].copy())
        target = np.r_[q, self.pinch]
        self.transit(target, f"orient_{request.name}")
        self.advance(target, hold, f"view_{request.name}")
        report["joints"] = q.tolist()
        self.plan_log.append(report)

    def plan_handoff(self, lift: np.ndarray) -> np.ndarray:
        """Studs-up hover at the station on the lift's arm branch and wrist roll.

        Only a small re-pitch (<= ``HANDOFF_MAX_REPITCH``) is allowed: a gripper
        pointing further down lets the brick slide toward the fingertips and the
        side pinch loses its normal force (measured 1-3 N vs 7-12 N).
        """
        base_pitch = self.gripper_pitch(lift)
        best: tuple[float, np.ndarray] | None = None
        for delta in np.linspace(-HANDOFF_MAX_REPITCH, 0.04, 9):
            try:
                q = self.oriented_ik(STATION, float(base_pitch + delta), float(lift[4]), seed=lift, position_tolerance=0.004)
            except ValueError:
                continue
            _, rotation = self.planner.brick_pose(q[:5])
            tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1))))
            score = tilt + 15.0 * abs(delta)
            if best is None or score < best[0]:
                best = (score, q)
        # The brick can pivot ~30 deg in the jaws over the views; when the limited
        # re-pitch cannot cancel it, fit all five joints for studs-up at the station.
        # Grip retention is then measured in physics (two-jaw fraction, drift).
        if best is None or best[0] > HANDOFF_FULL_FIT_DEG:
            upright = self.planner.plan_upright(STATION, [lift[:5], self.command[:5]], self.command[:5])
            position, rotation = self.planner.brick_pose(upright)
            tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1))))
            if np.linalg.norm(position - STATION) <= HANDOFF_FIT_POSITION_TOL and (best is None or tilt < best[0]):
                return np.r_[upright, self.pinch]
        if best is None:
            return self.ik(STATION, self.pinch, seed=lift[:5])
        return best[1]

    def gripper_pitch(self, q: np.ndarray) -> float:
        """Radial pitch convention of ``oriented_ik`` for arm joints ``q``."""
        self._tip_geometry(np.asarray(q[:5]), self.pinch)
        matrix = self.kin_data.body("gripper").xmat.reshape(3, 3)
        radial = np.array([np.cos(q[0]), -np.sin(q[0]), 0.0])
        return float(np.arctan2(-np.dot(matrix[:, 2], radial), matrix[2, 2]))

    def grasp_views(self, grasp: int, last: bool, anchor: np.ndarray | None = None) -> dict:
        faces = self.planner.set_grasp()
        side_a, side_b = faces["side_faces"]
        tip = faces["fingertip_face"]
        first = ViewRequest(
            f"g{grasp}_{side_a}_and_{tip}",
            [("cam_low", side_a, 1.0), ("cam_high", tip, 0.8)],
            required=[("cam_low", side_a)],
        )
        # The final view keeps the side face to both cameras and is planned near the
        # handoff pose; the earlier one also offers the underside to cam_high again.
        second_targets = [("cam_low", side_b, 1.0), ("cam_high", side_b, 0.5)]
        if not last:
            second_targets.append(("cam_high", tip, 0.4))
        second = ViewRequest(
            f"g{grasp}_{side_b}",
            second_targets,
            required=[("cam_low", side_b)],
            anchor=anchor,
            anchor_weight=0.08 if anchor is not None else 0.0,
        )
        self.present(first)
        self.present(second)
        return faces

    def _contact(self, sample: mujoco.MjData) -> dict:
        """``Trial._contact`` with the plates as supports (the brick rests on a plate
        floor, not the table, so the table-only check missed every set-down)."""
        if not hasattr(self, "_support_geoms"):
            self._support_geoms = {self.model.geom("table").id} | {
                i for i in range(self.model.ngeom) if (self.model.geom(i).name or "").startswith("plate_")}
        left = right = table = 0
        force = 0.0
        wrench = np.zeros(6)
        for i in range(sample.ncon):
            contact = sample.contact[i]
            if self.brick_gid not in (contact.geom1, contact.geom2):
                continue
            other = int(contact.geom2 if contact.geom1 == self.brick_gid else contact.geom1)
            if other in self._support_geoms:
                table += 1
            elif other in self.fixed_geoms:
                left += 1
            elif other in self.moving_geoms:
                right += 1
            if other in self.fixed_geoms or other in self.moving_geoms:
                mujoco.mj_contactForce(self.model, sample, i, wrench)
                force += max(0.0, float(wrench[0]))
        return {"fixed_jaw": left, "moving_jaw": right, "table": table, "jaw_normal_force_N": force}

    def place_and_release(self) -> None:
        """``MultiViewTrial.place_and_release`` moved onto the yellow plate floor.

        Same quarter-turn edge place (pitch 0.6, roll 0), offsets kept relative to
        the plate centre: place 1 cm short of it, 1.6 cm above the floor.
        """
        center = np.r_[YELLOW_CENTER, PLATE_FLOOR_Z]
        self.view("place_alignment", 0.6, 0.0, STATION)
        place = self.oriented_ik(center + np.array([-0.010, 0.0, 0.016]), 0.6, 0.0)
        self.advance(place, 1.80, "place_0")
        self.advance(place, 0.40, "support_0")
        opened = place.copy()
        opened[-1] = 0.60
        self.advance(opened, 0.80, "open_release_0")
        self.advance(opened, 0.60, "release_0")
        withdraw = self.oriented_ik(center + np.array([-0.005, 0.0, 0.090]), 0.6, 0.0)
        withdraw[-1] = 0.60
        self.advance(withdraw, 1.40, "withdraw_0")
        self.advance(withdraw, 0.40, "table_settle_0")

    def run(self) -> dict:
        self.advance(self.command, 0.40, "pregrasp")
        self.advance(self.command, 0.50, "view_top_prepick")
        self.acquire(0)
        self.grasp_faces = [self.grasp_views(0, last=False)]
        # Quarter-turn set-down (team's place_and_release): wrist roll 0, edge place,
        # free settle upright, so grasp 2 clamps the other pair of faces.
        self.planner.set_grasp()
        try:
            align = self.oriented_ik(np.asarray(STATION), 0.6, 0.0)
        except ValueError:
            align = self.oriented_ik(np.asarray(STATION), 0.6, 0.0, seed=self.ik(NEUTRAL, self.pinch))
        self.transit(align, "orient_place_alignment")
        self.place_and_release()
        self.acquire(1)
        lift = self.command.copy()
        # Hand off on the pickup's own arm branch (which holds the brick reliably) and
        # only re-pitch the gripper so the measured pivot in the jaws is cancelled.
        # Plan it from the measured second grasp first, so the last inspection view
        # can be chosen close to it (shorter final move).
        self.planner.set_grasp()
        handoff = self.plan_handoff(lift)
        self.grasp_faces.append(self.grasp_views(1, last=True, anchor=handoff[:5]))
        # Direct handoff: no reseat, no set-down after the last inspection view.
        self.planner.set_grasp()
        handoff = self.plan_handoff(lift)
        self.transit(handoff, "move_to_handoff")
        self.advance(handoff, 1.00, "handoff")
        return self.metrics()

    def metrics(self) -> dict:
        hold = [frame for frame in self.frames if frame["phase"] == "handoff"]
        final = self.frames[-1]
        held = [frame["contacts"]["fixed_jaw"] > 0 and frame["contacts"]["moving_jaw"] > 0 for frame in hold]
        drift = float(np.linalg.norm(np.asarray(hold[-1]["brick_pos"]) - hold[0]["brick_pos"])) if hold else None
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(final["brick_quat"]))
        tilt = float(np.degrees(np.arccos(np.clip(rotation.reshape(3, 3)[2, 2], -1, 1))))
        release_phases = sorted({f["phase"] for f in self.frames if f["phase"].startswith("release_")})
        durations = {}
        for phase in release_phases:
            supported = sum(
                f["contacts"]["table"] > 0 and f["contacts"]["fixed_jaw"] == 0 and f["contacts"]["moving_jaw"] == 0
                for f in self.frames
                if f["phase"] == phase
            )
            durations[phase] = float(supported * 4 * self.model.opt.timestep)
        releases = sum(d >= _MIN_SUPPORTED_RELEASE for d in durations.values())
        station_error = float(np.linalg.norm(np.asarray(final["brick_pos"]) - STATION))
        acquired = sum(event["lifted"] for event in self.grasp_events)
        success = bool(
            acquired >= _MIN_GRASPS
            and releases >= _MIN_RELEASES
            and station_error <= _MAX_STATION_ERROR
            and tilt <= _MAX_HANDOFF_TILT_DEG
            and held
            and all(held)
            and drift is not None
            and drift <= _MAX_HANDOFF_DRIFT
        )
        return {
            "success": success,
            "acquired_grasps": acquired,
            "grasp_events": self.grasp_events,
            "grasp_faces": getattr(self, "grasp_faces", []),
            "supported_release_durations_s": durations,
            "supported_release_count": releases,
            "final_station_error_m": station_error,
            "handoff_studs_tilt_deg": tilt,
            "handoff_two_jaw_fraction": sum(held) / len(held) if held else 0.0,
            "handoff_drift_m": drift,
            "handoff_brick_quat_wxyz": list(final["brick_quat"]),
            "handoff_joints": list(final["measured_joints"]),
            "plans": self.plan_log,
            "duration_s": float(self.data.time),
        }
