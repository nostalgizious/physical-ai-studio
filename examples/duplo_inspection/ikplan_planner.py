# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Plan an SO-101 inspection trajectory with IK from a camera estimate of the target.

The reference bank (``twocam_data.py``) plans every clip from the simulator's
brick pose. This module runs the same scripted IK planner (``TwoCamTrial``) on an
*imagined* single-brick scene: the brick sits where the cameras estimated it and
the arm starts at the measured handoff joints. The result has the bank's clip
layout (50 Hz states, 200 Hz joint targets, phases, planned contacts), so it can
be replayed as joint targets or given to a plan-conditioned tracker.

Two entry points:

* ``plan_clip``: the whole inspection (pick, two views, set-down, regrasp, two
  views, handoff) from one estimate.
* ``plan_regrasp``: only the second half, from a fresh estimate of the brick after
  the set-down. A tracker that looks again before the regrasp does not inherit the
  first half's physical drift.

Nothing here reads simulator state of the real (or evaluated) scene.
"""

from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from ikplan_limits import JointLimits
from twocam_planner import JAW_CLEARANCE, TwoCamTrial
from twocam_scene import BRICK_HALF_Z, LAYOUT, PLATE_FLOOR_Z, YELLOW_CENTER

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "artifacts/duplo_inspection/twocam/scene.xml"
FRAMES_PER_DECISION = 4  # 50 Hz frames per 80 ms policy decision (16 servo ticks)
CLIP_KEYS = ("qpos", "qvel", "contacts", "tip_midpoint", "controls", "phase")


# The set-down counts only with the brick's footprint on the plate floor; keep this margin
# to the floor radius when a brick picked near the rim is put back.
PLACE_MARGIN = 0.006
BRICK_HALF_DIAGONAL = 0.0225
RELEASE_CLEARANCE = 0.004
# Lowest hover/lift height above the grasp centre accepted to keep the jaws level: the
# held brick's underside still clears the 24 mm bystanders and the 22.6 mm rim.
LEVEL_MIN_HEIGHT = 0.045


def place_xy(xy: np.ndarray) -> np.ndarray:
    """The pick spot, pulled toward the plate centre until the footprint is on the floor."""
    offset = np.asarray(xy, dtype=float) - YELLOW_CENTER
    limit = LAYOUT["plate_floor_radius"] - PLACE_MARGIN
    lo, hi = 0.0, 1.0
    if np.linalg.norm(np.abs(offset) + BRICK_HALF_DIAGONAL) <= limit:
        return YELLOW_CENTER + offset
    for _ in range(30):
        mid = (lo + hi) / 2
        if np.linalg.norm(np.abs(offset * mid) + BRICK_HALF_DIAGONAL) <= limit:
            lo = mid
        else:
            hi = mid
    return YELLOW_CENTER + offset * lo


class FlatTrial(TwoCamTrial):
    """``TwoCamTrial`` with a flat set-down instead of the quarter-turn edge place.

    The brick goes back to its (known free) pick spot with the gripper as at the
    pick, studs up, and is released on the floor. The arm withdraws straight up to
    the pick's open hover, which is also the pose the camera estimator was fitted
    in, and the regrasp clamps the other face pair with the jaws turned a quarter
    turn. Replayed open loop in the six-brick physics, the edge place left the brick
    tilted or uncredited; the flat place does not depend on how the brick tips.

    Three details make the turned regrasp work on this one-moving-jaw gripper:

    * every descent keeps ``JAW_CLEARANCE`` between the fixed jaw and its brick face
      (the closing jaw pushes the brick over), also where the bank's planner uses the
      unsigned pinch; at zero clearance the fixed jaw lands on the studs
    * after opening, the gripper steps ``RELEASE_CLEARANCE`` sideways, because the
      fixed jaw otherwise stays in contact with the released brick
    * hover and lift heights are lowered until the jaws stay level; the planner's
      fallback instead tilts them, which drops a brick held across the radial plane
    """

    clear_fixed_jaw = True

    def highest_ik(self, center: np.ndarray, height: float, opening: float) -> tuple[np.ndarray, float]:
        if self.jaw_target is not None:
            for level in np.arange(height, LEVEL_MIN_HEIGHT - 1e-9, -0.005):
                try:
                    return self._square_ik(center + np.array([0.0, 0.0, level]), opening, None, weight=2.0), float(level)
                except ValueError:
                    continue
        return super().highest_ik(center, height, opening)

    def _natural_axis(self, center: np.ndarray) -> np.ndarray:
        """Signed fixed-to-moving jaw direction the unsigned IK chooses at ``center``."""
        cache = self._ik_cache.copy()
        try:
            q = self.ik(center, self.pinch)
        finally:
            self._ik_cache = cache
        fixed, moving = self._tip_geometry(q[:5], self.pinch)
        axis = np.r_[(moving - fixed)[:2], 0.0]
        return axis / np.linalg.norm(axis)

    def _acquire(self, index: int, clearance: float, depth: float) -> bool:
        center = self._grasp_center(depth)
        if self.clear_fixed_jaw and not self.jaw_signed:
            self.jaw_target, self.jaw_signed = self._natural_axis(center), True
        if index == 0:
            target = center - JAW_CLEARANCE * self.jaw_target if self.jaw_signed else center
            self._first = {"target": target, "jaw_target": self.jaw_target.copy(), "signed": self.jaw_signed,
                           "depth": depth}
        return super()._acquire(index, clearance, depth)

    def place_and_release(self) -> None:
        first = self._first
        target = first["target"].copy()
        target[:2] = place_xy(target[:2])
        self.jaw_target, self.jaw_signed = first["jaw_target"], first["signed"]
        try:
            above, _ = self.highest_ik(target, 0.075 + first["depth"], self.pinch)
            down = self.ik(target, self.pinch)
            fixed, moving = self._tip_geometry(down[:5], self.pinch)
            axis = np.r_[(moving - fixed)[:2], 0.0]
            clear = self.ik(target - RELEASE_CLEARANCE * axis / np.linalg.norm(axis), self.pinch, seed=down[:5])
            cache = self._ik_cache.copy()
            hover, _ = self.highest_ik(target - RELEASE_CLEARANCE * axis / np.linalg.norm(axis), 0.075 + first["depth"],
                                       self.pinch)
            self._ik_cache = cache
        finally:
            self.jaw_target, self.jaw_signed = None, False
        self.planner.set_grasp()
        self.transit(above, "orient_place_alignment")
        self.advance(above, 0.40, "view_place_alignment")
        self.advance(down, 1.40, "place_0")
        self.advance(down, 0.40, "support_0")
        # Open within half a second (the release is judged over the next 0.64 s) while
        # the fixed jaw steps off its face.
        clear[-1] = self.opening
        self.advance(clear, 0.48, "open_release_0")
        self.advance(clear, 0.56, "release_0")
        hover[-1] = self.opening
        self.advance(hover, 1.20, "withdraw_0")
        self.advance(hover, 0.40, "table_settle_0")

    def run(self) -> dict:
        self.advance(self.command, 0.40, "pregrasp")
        self.advance(self.command, 0.50, "view_top_prepick")
        self.acquire(0)
        self.grasp_faces = [self.grasp_views(0, last=False)]
        self.place_and_release()
        return self.finish_after_setdown()

    def finish_after_setdown(self) -> dict:
        self.acquire(1)
        lift = self.command.copy()
        self.planner.set_grasp()
        handoff = self.plan_handoff(lift)
        self.grasp_faces.append(self.grasp_views(1, last=True, anchor=handoff[:5]))
        self.planner.set_grasp()
        handoff = self.plan_handoff(lift)
        self.transit(handoff, "move_to_handoff")
        self.advance(handoff, 1.00, "handoff")
        return self.metrics()


TRIALS = {"flat": FlatTrial, "tip": TwoCamTrial}


def _yaw_quat(yaw: float) -> list[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def registered_offset(config: dict) -> list[float] | None:
    """The measured plate offset stored in a rig config by ``rig_register_arm.py``."""
    fitted = config.get("arm_registration", {}).get("parameters")
    return None if fitted is None else [float(fitted[key]) for key in ("plate_dx_m", "plate_dy_m", "base_dz_m")]


def rig_model(scene: Path = SCENE, plate_offset=None) -> mujoco.MjModel:
    """The rig scene with the arm where it really stands relative to the yellow plate.

    The scene, the cameras and every estimate use the plate as their origin (its
    centre is ``YELLOW_CENTER`` in the simulator's base frame). ``plate_offset`` is
    the real plate centre minus that, in the base frame (``rig_register_arm.py``
    measures it). The arm's base is moved the other way, so kinematics and IK in
    this model are those of the real arm in the plate's frame.
    """
    model = mujoco.MjModel.from_xml_path(str(scene))
    if plate_offset is not None:
        model.body_pos[model.body("base").id] -= np.asarray(plate_offset, dtype=float)
    return model


def imagined_model(scene: Path, xy, yaw: float, limits: dict | None = None, plate_offset=None) -> mujoco.MjModel:
    """Single-brick rig scene with the upright target at the estimated pose.

    ``limits`` (``JointLimits.to_payload``) narrows the arm's joint ranges to the
    physical rig's, so the IK and the imagined rollout cannot leave them.
    ``plate_offset``: see ``rig_model``.
    """
    model = rig_model(scene, plate_offset)
    model.qpos0[6:9] = [xy[0], xy[1], PLATE_FLOOR_Z + BRICK_HALF_Z]
    model.qpos0[9:13] = _yaw_quat(yaw)
    if limits is not None:
        JointLimits.from_payload(limits).narrow(model)
    return model


def _start_from(trial: TwoCamTrial, measured_q: np.ndarray) -> None:
    """Replace the planner's ideal hover with the measured handoff joints."""
    q = np.asarray(measured_q, dtype=float)
    trial.data.qpos[trial.qadr] = q
    trial.data.qvel[:] = 0
    trial.data.ctrl[trial.aids] = q
    trial.command = q.copy()
    mujoco.mj_forward(trial.model, trial.data)
    trial.initial_qpos = trial.data.qpos.tolist()
    trial.initial_qvel = trial.data.qvel.tolist()
    lo = trial.model.jnt_range[trial.jids[:5], 0] + 0.035
    hi = trial.model.jnt_range[trial.jids[:5], 1] - 0.035
    trial._ik_cache = np.clip(q[:5], lo, hi)


def _clip_arrays(trial: TwoCamTrial) -> dict:
    """The measured imagined rollout in the reference bank's clip layout."""
    from twocam_data import RigContacts

    frames, model = trial.frames, trial.model
    qpos = np.array([trial.initial_qpos] + [f["qpos"] for f in frames], dtype=np.float32)
    qvel = np.array([trial.initial_qvel] + [f["qvel"] for f in frames], dtype=np.float32)
    phase = np.array(["pregrasp"] + [f["phase"] for f in frames])
    controls = np.asarray(trial.controls_rad, dtype=np.float32)[: 4 * len(frames)].reshape(-1, 4, 6)
    data, groups = mujoco.MjData(model), RigContacts(model)
    contacts, tips = [], []
    for i in range(len(qpos)):
        data.qpos[:], data.qvel[:] = qpos[i], qvel[i]
        data.ctrl[:] = controls[max(0, i - 1), -1] if i else qpos[0, :6]
        mujoco.mj_forward(model, data)
        contacts.append(groups.read(model, data))
        tips.append((data.geom_xpos[trial.fixed_id] + data.geom_xpos[trial.moving_id]) * 0.5)
    return {"qpos": qpos, "qvel": qvel, "contacts": np.array(contacts), "tip_midpoint": np.asarray(tips, dtype=np.float32),
            "controls": controls, "phase": phase}


def _setdown(trial: TwoCamTrial) -> dict | None:
    """Where the imagined plan leaves the brick, and when a tracker can look again.

    ``decisions``: 80 ms decisions until the arm has withdrawn and the brick has
    settled. ``first_axis_world``: the brick axis the first grasp clamped, as it
    points after the set-down (the regrasp must not clamp along it).
    """
    settled = [i for i, frame in enumerate(trial.frames) if frame["phase"] == "table_settle_0"]
    if not settled or not trial.grasp_events:
        return None
    frame = trial.frames[settled[-1]]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(frame["brick_quat"]))
    rotation = rotation.reshape(3, 3)
    axis = rotation @ np.asarray(trial.grasp_events[0]["brick_local_jaw_axis"])
    return {"decisions": -(-(settled[-1] + 1) // FRAMES_PER_DECISION), "first_axis_world": axis.tolist(),
            "brick_xy": list(frame["brick_pos"][:2]), "brick_up_z": float(rotation[2, 2]),
            "brick_yaw": float(np.arctan2(rotation[1, 0], rotation[0, 0]))}


def _run(body) -> tuple[dict | None, str | None]:
    try:
        return body(), None
    except Exception as error:  # an IK failure is an unplannable estimate, not a crash
        return None, repr(error)


def plan_clip(measured_q, xy, yaw: float, *, scene: Path = SCENE, seed: int = 0, setdown: str = "flat",
              limits: dict | None = None, plate_offset=None) -> dict:
    """Full inspection plan from the measured handoff joints and the estimated target.

    Returns:
        ``ok`` (the imagined rollout met the planner's physical success test),
        the bank-layout arrays when a rollout exists, and timing/diagnostics.
        A signed-jaw plan that fails is planned once more unsigned, as in the bank.
    """
    started = time.time()
    model = imagined_model(scene, xy, yaw, limits, plate_offset)
    result = {"ok": False, "error": None, "signed": True}
    for allow_signed in (True, False):
        try:
            trial = TRIALS[setdown](model, seed=seed)
        except ValueError as error:
            result["error"] = "setup: " + repr(error)
            break
        trial.allow_signed_jaw = allow_signed
        trial.clear_fixed_jaw = allow_signed
        if measured_q is not None:  # None: the planner's own ideal hover (preflight checks)
            _start_from(trial, measured_q)
        metrics, error = _run(trial.run)
        result.update(error=error, signed=allow_signed and trial.signed_grasps > 0)
        if trial.frames:
            result.update(_clip_arrays(trial))
        if metrics is not None:
            result["ok"] = bool(metrics["success"])
            result["metrics"] = {k: metrics[k] for k in ("acquired_grasps", "supported_release_count",
                                                         "final_station_error_m", "handoff_studs_tilt_deg",
                                                         "handoff_two_jaw_fraction", "duration_s")}
            result["setdown"] = _setdown(trial)
        if result["ok"]:
            break
    result["wall_s"] = round(time.time() - started, 2)
    return result


class _RegraspTrial(FlatTrial):
    """Second half of the inspection for a brick already inspected on one face pair."""

    def run_regrasp(self, first_jaw_axis_world: np.ndarray) -> dict:
        # The first grasp's jaw axis, expressed in the estimated brick frame, tells the
        # planner which face pair is still uninspected.
        rotation = self.data.body(self.brick_bid).xmat.reshape(3, 3)
        self.grasp_events = [{"index": 0, "lifted": True,
                              "brick_local_jaw_axis": (rotation.T @ first_jaw_axis_world).tolist()}]
        self.grasp_faces = []
        self.advance(self.command, 0.24, "table_settle_0")
        return self.finish_after_setdown()


def plan_regrasp(measured_q, xy, yaw: float, first_jaw_axis_world, *, scene: Path = SCENE, seed: int = 0,
                 limits: dict | None = None, plate_offset=None) -> dict:
    """Regrasp, last two views and handoff from a fresh estimate after the set-down."""
    started = time.time()
    model = imagined_model(scene, xy, yaw, limits, plate_offset)
    result = {"ok": False, "error": None}
    for allow_signed in (True, False):
        try:
            trial = _RegraspTrial(model, seed=seed)
        except ValueError as error:
            result["error"] = "setup: " + repr(error)
            break
        trial.allow_signed_jaw = allow_signed
        trial.clear_fixed_jaw = allow_signed
        _start_from(trial, measured_q)
        axis = np.asarray(first_jaw_axis_world, dtype=float)
        metrics, error = _run(lambda t=trial, a=axis: t.run_regrasp(a))
        result["error"] = error
        if trial.frames:
            result.update(_clip_arrays(trial))
        if metrics is not None:
            # metrics() counts two grasps and a release for the full task; here one
            # lifted regrasp and a still, upright station hover are the whole plan.
            lifted = bool(trial.grasp_events[-1]["lifted"]) and len(trial.grasp_events) == 2
            result["ok"] = bool(lifted and metrics["final_station_error_m"] <= 0.03
                                and metrics["handoff_studs_tilt_deg"] <= 20.0 and metrics["handoff_two_jaw_fraction"] == 1.0)
        if result["ok"]:
            break
    result["wall_s"] = round(time.time() - started, 2)
    return result


def decision_targets(controls: np.ndarray) -> np.ndarray:
    """200 Hz planned joint targets ``[F,4,6]`` -> one endpoint per 80 ms decision ``[D,6]``."""
    frames = len(controls) - len(controls) % FRAMES_PER_DECISION
    return controls[:frames].reshape(-1, FRAMES_PER_DECISION, 4, 6)[:, -1, -1]


def warm() -> bool:
    """Import the planner's dependencies in a worker before the first real plan."""
    mujoco.MjModel.from_xml_path(str(SCENE))
    return True


def _job(args):
    kind, payload = args
    return (plan_clip if kind == "clip" else plan_regrasp)(**payload)


def plan_many(jobs: list[tuple[str, dict]], workers: int = 6) -> list[dict]:
    """Plan independent worlds in parallel processes (evaluation batches)."""
    if not jobs:
        return []
    # Spawned workers: the caller may hold a GPU simulator and camera threads.
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_job, jobs))
