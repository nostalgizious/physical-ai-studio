# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Camera-estimate, IK-plan, joint-target controller for the SO-101 DUPLO inspection.

A drop-in for the learned actor in ``twocam_hardware.run_live``: ``reset`` with the
measured joints, then one ``step`` per 80 ms decision with the synchronized top,
side and wrist RGB frames and the encoders. It returns six absolute joint targets.

1. Look: estimate the brick under the gripper from the two fixed cameras and the
   encoders over ``look_frames`` decisions (``ikplan_scene``), then plan the
   inspection with IK in an imagined scene (``ikplan_planner``).
2. Wait: planning runs in a worker process (about 6 to 10 s for the inspection,
   3 to 4 s for a regrasp, on a laptop CPU). Until the plan is back every decision
   returns the last applied command, so the arm stands still. A plan that does not
   arrive within ``plan_timeout_s`` or cannot be made ends in ``failed``, also
   standing still.
3. Play the plan: pick, two views, set-down.
4. Optional grasp check (``squeeze`` > 0, off by default). The closed jaw is
   commanded ``squeeze`` tighter than the brick, so a rigid brick stalls it short of
   the command while an empty jaw reaches it: the gripper encoder tells the two
   apart. After an empty lift the arm opens, returns to its hover, looks again and
   plans again (``retries`` times per grasp). When the second look agrees with the
   first, the brick is assumed to sit at the other fourfold yaw, half a quarter turn
   away. This is for the physical arm and is NOT validated in simulation: the
   simulated servo presses into the soft contact model until the encoder gap is
   about 0.001 rad, and a harder squeeze ejects the brick.
5. With ``relook`` (default): stop above the set-down, look again and plan the
   regrasp, the last two views and the handoff from what the cameras see now, again
   waiting in place. Without a usable second plan the first one is completed.
6. Hold the final handoff pose. ``done`` turns true.

With ``limits`` (the rig's ``ikplan_limits.JointLimits``) the plan is made inside
the rig's joint ranges, checked against them before the first target is sent, and
slowed wherever it would exceed the rig's joint speeds.

The controller reads no simulator state. ``wait`` blocks until a pending plan is
ready; batched simulation uses it so a planning pause costs no simulated time.
``status`` is a one-line description for an operator display.
"""

from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ikplan_limits import JointLimits
from ikplan_planner import FRAMES_PER_DECISION, SCENE, decision_targets, plan_clip, plan_regrasp, warm

LOOKING, PLANNING, PLAY, SETTLE, CHECK, DONE, FAILED = (
    "looking", "planning", "playing", "settling", "checking grasp", "done", "failed")
SETDOWN = "set down"  # event only: settle, then look for the regrasp
PINCH = 0.16  # the planner's closed-jaw command: the jaw opening that just spans a brick
SQUEEZE = 0.05  # a grasp check's closed-jaw command is this much tighter than the brick (rad)
HELD_MARGIN = 0.025  # jaw at least this far from the tightened command: something is between the jaws
OPEN = 0.56


def make_pool(workers: int = 1) -> ProcessPoolExecutor:
    """Planning workers. Spawned: the parent may hold GPU and camera threads."""
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
    pool.submit(warm)  # pay the worker's start-up and imports before the first plan is needed
    return pool


def usable(plan: dict | None) -> bool:
    """An estimate the IK cannot reach yields no targets; a partial imagined rollout does."""
    return plan is not None and "controls" in plan and len(plan["controls"]) >= 8


def phase_end(phases, name: str) -> int | None:
    """Decisions after which the planned phase ``name`` is complete."""
    frames = np.flatnonzero(np.asarray(phases) == name)
    return None if not len(frames) else -(-int(frames[-1]) // FRAMES_PER_DECISION)


def min_jerk(start: np.ndarray, goal: np.ndarray, decisions: int) -> np.ndarray:
    u = np.arange(1, decisions + 1)[:, None] / decisions
    return start + (u**3 * (10 + u * (-15 + 6 * u))) * (goal - start)


class IkPlanController:
    def __init__(self, estimator, pool: ProcessPoolExecutor, *, scene: Path = SCENE, relook: bool = True,
                 look_dwell: int = 6, look_frames: int = 3, seed: int = 0, setdown: str = "flat",
                 limits: JointLimits | None = None, plan_timeout_s: float = 60.0, retries: int = 2,
                 squeeze: float = 0.0, plate_offset=None):
        self.estimator, self.pool, self.scene = estimator, pool, Path(scene)
        # Measured plate position relative to the arm (rig_register_arm.py); the estimator's
        # model must be built with the same offset (ikplan_planner.rig_model).
        self.plate_offset = None if plate_offset is None else [float(v) for v in plate_offset]
        self.relook, self.look_dwell, self.look_frames = relook, look_dwell, max(1, look_frames)
        self.seed, self.setdown, self.limits = seed, setdown, limits
        self.plan_timeout_s, self.retries, self.squeeze = plan_timeout_s, retries, squeeze
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------ live-loop interface
    def reset(self, q_rad) -> None:
        self.applied = np.asarray(q_rad, dtype=float).copy()
        self.state, self.pending, self.submitted = LOOKING, None, 0.0
        self.targets, self.index, self.events = None, 0, {}
        self.first_tail, self.first_axis, self.hover, self.dwell, self.second = None, None, None, 0, False
        self.attempts = [0, 0]  # empty lifts so far, per grasp
        self.last_estimate = None  # the estimate behind the grasp now being attempted
        self.looks: list[tuple[np.ndarray, float]] = []
        self.failure = None
        self.log: list[dict] = []
        self.estimates: list[dict] = []

    def set_applied(self, applied) -> None:
        self.applied = np.asarray(applied, dtype=float).copy()

    @property
    def done(self) -> bool:
        return self.state in (DONE, FAILED)

    @property
    def status(self) -> str:
        stage = "regrasp" if self.second else "inspection"
        if self.state == PLANNING:
            return f"planning {stage}, waiting {time.monotonic() - self.submitted:.1f} s"
        if self.state == PLAY:
            return f"playing {stage} {self.index}/{len(self.targets)}"
        if self.state == FAILED:
            return f"failed, holding still: {self.failure}"
        return self.state

    def wait(self) -> None:
        if self.pending is not None:
            self.pending.result()

    def step(self, top_rgb, side_rgb, wrist_rgb, q_rad, qdot_rad_s) -> np.ndarray:
        del wrist_rgb, qdot_rad_s  # the plan needs the two fixed cameras and the encoders only
        q = np.asarray(q_rad, dtype=float)
        if self.state == CHECK:
            self.dwell += 1
            if self.dwell > 3:  # the jaw has had 0.24 s to reach its command or stall on a brick
                self._checked(float(q[5] - self.applied[5]))
        if self.state == SETTLE:
            self.dwell += 1
            if self.dwell > self.look_dwell:  # the arm has been still for look_dwell decisions
                self.state, self.looks = LOOKING, []
        if self.state == LOOKING:
            self.looks.append(self.estimator.from_rgb(top_rgb, side_rgb, q))
            if len(self.looks) >= self.look_frames:
                self._submit()
        elif self.state == PLANNING:
            if self.pending.done():
                self._adopt(self.pending.result())
            elif time.monotonic() - self.submitted > self.plan_timeout_s:
                self._fail(f"no plan after {self.plan_timeout_s:.0f} s")
        if self.state == PLAY:
            target = self.targets[self.index]
            self.index += 1
            event = self.events.get(self.index)
            if event == SETDOWN:  # the first grasp is done: the next look and plan are for the regrasp
                self.second, self.last_estimate, event = True, None, SETTLE
            if event is not None:
                self.state, self.dwell = event, 0
            elif self.index >= len(self.targets):
                self.state = DONE
            return target.copy()
        return self.applied.copy()  # looking, waiting for a plan, checking, settled or finished: stand still

    # ----------------------------------------------------------------------------- planning
    def _submit(self) -> None:
        # The median of a few consecutive looks ignores a single bad camera frame.
        xy = np.median(np.stack([look[0] for look in self.looks]), axis=0)
        yaws = np.array([look[1] for look in self.looks])
        yaw = float(np.arctan2(np.sin(4 * yaws).mean(), np.cos(4 * yaws).mean()) / 4)
        entry = {"xy": [float(v) for v in xy], "yaw": yaw, "regrasp": self.second,
                 "attempt": self.attempts[self.second]}
        previous = self.last_estimate
        if self.attempts[self.second] and previous is not None:
            turn = 4 * (yaw - previous["yaw"])
            same_yaw = abs(np.arctan2(np.sin(turn), np.cos(turn))) / 4 < np.radians(10)
            if same_yaw and np.linalg.norm(xy - previous["xy"]) < 0.004:
                # The same estimate failed once: try the brick's other fourfold orientation.
                yaw, entry["alternate_yaw"] = yaw + np.pi / 4, True
        self.last_estimate = {"xy": xy.copy(), "yaw": yaw}
        entry["planned_yaw"] = yaw
        self.estimates.append(entry)
        common = {"measured_q": self.applied.copy(), "xy": [float(v) for v in xy], "yaw": yaw, "scene": self.scene,
                  "seed": self.seed, "limits": None if self.limits is None else self.limits.to_payload(),
                  "plate_offset": self.plate_offset}
        if self.second:
            self.pending = self.pool.submit(plan_regrasp, first_jaw_axis_world=self.first_axis, **common)
        else:
            self.pending = self.pool.submit(plan_clip, setdown=self.setdown, **common)
        self.state, self.submitted = PLANNING, time.monotonic()

    def _fail(self, reason: str) -> None:
        self.state, self.failure, self.pending = FAILED, reason, None
        self.log.append({"stage": "regrasp" if self.second else "inspection", "failed": reason})

    def _load(self, pieces: list[tuple[np.ndarray, str | None]], start: np.ndarray) -> bool:
        """Queue target pieces, each followed by an event; False if they leave the rig's ranges.

        Every piece is slowed to the rig's joint speeds on its own, so the events keep
        their place on the path.
        """
        rows, events, count = [], {}, 0
        for targets, event in pieces:
            if not len(targets):
                continue
            if self.limits is not None:
                if not self.limits.inside(targets):
                    return False
                targets = self.limits.retime(targets, start)
            rows.append(targets)
            count += len(targets)
            start = targets[-1]
            if event is not None:
                events[count] = event
        if not rows:
            return False
        self.targets, self.index, self.events = np.concatenate(rows), 0, events
        return True

    def _tighten(self, targets: np.ndarray) -> np.ndarray:
        if self.squeeze <= 0:
            return targets
        targets = targets.copy()
        closed = targets[:, 5] <= PINCH + 0.004
        targets[closed, 5] = PINCH - self.squeeze
        return targets

    def _adopt(self, plan: dict) -> None:
        self.pending = None
        entry = {"stage": "regrasp" if self.second else "inspection", "imagined_ok": bool(plan.get("ok")),
                 "usable": usable(plan), "error": plan.get("error"), "wall_s": plan.get("wall_s"),
                 "waited_s": round(time.monotonic() - self.submitted, 2), "attempt": self.attempts[self.second]}
        self.log.append(entry)
        if not usable(plan):
            if self.second and self.first_tail is not None and self.attempts[1] == 0:
                # No fresh regrasp plan: finish the first plan from where it stopped.
                entry["fallback"] = "first_plan"
                if self._load([(self.first_tail, None)], self.applied):
                    self.state = PLAY
                    return
            return self._fail("the estimated brick cannot be planned" + (f" ({plan.get('error')})" if plan.get("error") else ""))
        raw = self._tighten(decision_targets(plan["controls"]))
        phases = plan["phase"]
        grasp = "1" if self.second else "0"
        lifted, approached = phase_end(phases, f"lift_{grasp}"), phase_end(phases, f"approach_{grasp}")
        if approached is not None and 0 < approached <= len(raw):
            self.hover = raw[approached - 1].copy()  # open jaws above the estimate: where a retry looks from
        cut = None
        if not self.second:
            setdown = plan.get("setdown")
            if self.relook and setdown is not None and 0 < setdown["decisions"] < len(raw):
                cut, self.first_axis = int(setdown["decisions"]), list(setdown["first_axis_world"])
        end = len(raw) if cut is None else cut
        pieces = []
        after = SETDOWN if cut is not None else None
        if lifted is not None and 0 < lifted < end and self.squeeze > 0:
            pieces += [(raw[:lifted], CHECK), (raw[lifted:end], after)]
        else:
            pieces += [(raw[:end], after)]
        if not self._load(pieces, self.applied):
            return self._fail("the plan leaves the rig's joint ranges")
        if cut is not None:
            self.first_tail = raw[cut:]
        entry["decisions"] = int(len(self.targets))
        self.state = PLAY

    # ------------------------------------------------------------------------------- grasps
    def _checked(self, jaw_short_of_command: float) -> None:
        stage = "regrasp" if self.second else "inspection"
        holding = jaw_short_of_command > HELD_MARGIN
        self.log.append({"stage": stage, "grasp_check": "held" if holding else "empty",
                         "jaw_short_of_command_rad": round(jaw_short_of_command, 4),
                         "attempt": self.attempts[self.second]})
        if holding:
            self.state = PLAY if self.index < len(self.targets) else DONE
            return
        self.attempts[self.second] += 1
        if self.attempts[self.second] > self.retries or self.hover is None:
            return self._fail(f"no brick in the jaws after {self.attempts[self.second]} {stage} attempts")
        # Open where the arm is, return to the hover above the last estimate, then look again.
        opened = self.applied.copy()
        opened[5] = OPEN
        back = [(min_jerk(self.applied, opened, 5), None), (min_jerk(opened, self.hover, 15), SETTLE)]
        if not self._load(back, self.applied):
            return self._fail("the retry leaves the rig's joint ranges")
        self.state = PLAY
