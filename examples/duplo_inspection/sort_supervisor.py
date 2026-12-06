# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Sort DUPLO bricks: SmolVLA approach, IK inspection, anomaly verdict, SmolVLA place.

One controller for ``twocam_hardware.run_live`` that hands the arm between three
parts, once per brick:

1. ``approach``: the fine-tuned SmolVLA (Studio OpenVINO export, loaded with
   Runtime's ``InferenceModel``) moves the open gripper over a brick on the yellow
   plate, with the task it was recorded with.
2. ``inspect``: when the arm has stopped over the plate, ``IkPlanController`` takes
   over: camera estimate, IK plan (the arm waits in place for it), pick, two views,
   set-down, second look, regrasp, two views, studs-up hover. While the jaws are
   closed, wrist/side frame pairs go to the held-brick anomaly inspector
   (``sort_anomaly``; started automatically from ``Tom/`` with ``.venv-detector``)
   in a background thread.
3. ``place``: after a short dwell the verdict picks the VLA task: the orange tray
   for a defect, the green tray for a good brick. The VLA places the brick and
   returns to standby; then the next brick starts.

Units: the VLA reads and writes the robot's normalized joint units; everything
else here is radians. The rig config's joint calibration converts both ways and its
ranges and speeds bound every command in the servo loop.

Cameras: run them as the VLA was recorded (640x480). The inspection estimator pads
the fixed cameras' 4:3 frames to the calibrated 16:9 view and shifts them onto the
yellow plate's calibrated outline (``ikplan_scene.PlateAlignment``).

    py=.venv-duplo/bin/python; ex=examples/duplo_inspection
    $py $ex/sort_supervisor.py --config RIG.json --vla SMOLVLA_EXPORT_DIR --vla-device GPU \\
        --bricks 3 --seconds 400                                            # shadow: no motion
    ... add --execute to move the arm

Timing is counted in 80 ms decisions, so the sequence is the same in tests.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from pathlib import Path

import numpy as np
from ikplan_controller import DONE, FAILED, PLAY, IkPlanController, make_pool
from ikplan_limits import DECISION_S, JointLimits
from sort_anomaly import AsyncScorer, VerdictTracker, make_inspector
from twocam_scene import LAYOUT, YELLOW_CENTER

LOG = logging.getLogger(__name__)
APPROACH, INSPECT, HANDOFF, PLACE, FINISHED, STOPPED = "approach", "inspect", "handoff", "place", "finished", "stopped"
# The task strings of the recorded skills (data/fullpipe/meta/tasks.parquet), verbatim.
TASKS = {
    "approach": "position the gripper above the closest block",
    "good": "put the grasped object down on an empty spot on the green tray. return then to standby",
    "defect": "put the grasped object down on an empty spot on the orange tray. return then to standby",
}
VLA_IMAGE_WH = (640, 480)
JAW_CLOSED_BELOW = 0.30  # rad: the planner pinches at 0.16 and opens to 0.56


def vla_view(rgb: np.ndarray) -> np.ndarray:
    """A camera frame as the VLA was recorded: the 4:3 middle, 640x480."""
    rgb = np.asarray(rgb)
    h, w = rgb.shape[:2]
    if w * 3 > h * 4:  # wider than 4:3: keep the middle
        keep = round(h * 4 / 3)
        rgb = rgb[:, (w - keep) // 2: (w - keep) // 2 + keep]
    if rgb.shape[1::-1] != VLA_IMAGE_WH:
        import cv2

        rgb = cv2.resize(rgb, VLA_IMAGE_WH, interpolation=cv2.INTER_AREA if rgb.shape[0] > VLA_IMAGE_WH[1] else cv2.INTER_LINEAR)
    return np.ascontiguousarray(rgb)


class VlaRunner:
    """Asynchronous action chunks from the VLA, read out once per 80 ms decision.

    The model predicts a chunk of ``fps``-spaced actions from one observation. A
    worker thread asks for the next chunk while the current one is executed, so a
    slow inference never blocks the control loop; if it runs dry the last action is
    held. ``model`` needs ``predict_action_chunk(observation) -> [T, 6]`` and
    ``reset()`` (Runtime's ``InferenceModel``).
    """

    def __init__(self, model, calibration, *, fps: float = 30.0, refill_s: float = 0.7,
                 image_keys: dict[str, str] | None = None):
        self.model, self.calibration, self.fps, self.refill_s = model, calibration, fps, refill_s
        self.image_keys = image_keys or {"top": "images.top", "side": "images.side", "wrist": "images.wrist"}
        self.task = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._generation = 0
        self._clear()

    def _clear(self) -> None:
        self.chunk, self.chunk_decision, self._arrived, self.requests = None, 0, None, 0

    def to_normalized(self, q_rad: np.ndarray) -> np.ndarray:
        c = self.calibration
        return c.normalized_origin + (np.asarray(q_rad, dtype=float) - c.radian_origin) / c.radians_per_normalized

    def to_radians(self, normalized: np.ndarray) -> np.ndarray:
        c = self.calibration
        return c.radian_origin + (np.asarray(normalized, dtype=float) - c.normalized_origin) * c.radians_per_normalized

    def start(self, task: str) -> None:
        """Begin a skill: new task, empty action queue, fresh model state."""
        with self._lock:
            self._generation += 1  # a chunk still being computed for the previous skill is discarded
            self.task = task
            self._clear()
        self.model.reset()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def _infer(self, observation: dict, decision: int, generation: int) -> None:
        try:
            chunk = np.asarray(self.model.predict_action_chunk(observation), dtype=float).reshape(-1, 6)
        except Exception:
            LOG.exception("VLA inference failed; holding the last action")
            return
        with self._lock:
            if generation == self._generation:
                self._arrived = (decision, chunk)

    def step(self, decision: int, q_rad: np.ndarray, top: np.ndarray, side: np.ndarray, wrist: np.ndarray):
        """Joint target in radians for this decision, or ``None`` before the first chunk."""
        with self._lock:
            if self._arrived is not None:
                self.chunk_decision, self.chunk = self._arrived
                self._arrived = None
        index, remaining = 0, 0.0
        if self.chunk is not None:
            index = round((decision - self.chunk_decision) * DECISION_S * self.fps)
            remaining = (len(self.chunk) - index) / self.fps
        if remaining < self.refill_s and (self._thread is None or not self._thread.is_alive()):
            observation = {"state": self.to_normalized(q_rad).astype(np.float32)[None], "task": [self.task]}
            for name, frame in (("top", top), ("side", side), ("wrist", wrist)):
                observation[self.image_keys[name]] = vla_view(frame)[None]
            self.requests += 1
            self._thread = threading.Thread(target=self._infer, args=(observation, decision, self._generation), daemon=True)
            self._thread.start()
        if self.chunk is None:
            return None
        return self.to_radians(self.chunk[min(index, len(self.chunk) - 1)])


class SortSupervisor:
    def __init__(self, vla: VlaRunner, inspection: IkPlanController, kinematics, *, inspector=None,
                 tracker: VerdictTracker | None = None, bricks: int = 1, uncertain_as: str = "defect",
                 approach_min_s: float = 2.0, approach_timeout_s: float = 25.0, place_min_s: float = 4.0,
                 place_timeout_s: float = 40.0, still_s: float = 0.5, still_rad_s: float = 0.06,
                 handoff_dwell_s: float = 0.8, approach_retries: int = 2, tasks: dict[str, str] | None = None):
        if uncertain_as not in ("defect", "good"):
            raise ValueError("uncertain_as must be 'defect' or 'good'")
        self.vla, self.inspection, self.kinematics = vla, inspection, kinematics
        self.tracker = tracker or VerdictTracker()
        self.scorer = AsyncScorer(inspector, self.tracker)
        self.bricks, self.uncertain_as, self.tasks = bricks, uncertain_as, {**TASKS, **(tasks or {})}
        self.approach_retries, self.still_rad_s = approach_retries, still_rad_s
        to_decisions = lambda seconds: max(1, round(seconds / DECISION_S))  # noqa: E731
        self.approach_min, self.approach_timeout = to_decisions(approach_min_s), to_decisions(approach_timeout_s)
        self.place_min, self.place_timeout = to_decisions(place_min_s), to_decisions(place_timeout_s)
        self.still_needed, self.handoff_dwell = to_decisions(still_s), to_decisions(handoff_dwell_s)
        self.reset(np.zeros(6))

    # ------------------------------------------------------------------ live-loop interface
    def reset(self, q_rad) -> None:
        self.applied = np.asarray(q_rad, dtype=float).copy()
        self.decision, self.phase, self.brick, self.retries = 0, None, 0, 0
        self.events: list[dict] = []
        self.verdicts: list[dict] = []
        self.failure = None
        self._enter(APPROACH)

    def set_applied(self, applied) -> None:
        self.applied = np.asarray(applied, dtype=float).copy()
        self.inspection.set_applied(applied)

    @property
    def done(self) -> bool:
        return self.phase in (FINISHED, STOPPED)

    @property
    def status(self) -> str:
        detail = {APPROACH: "VLA", PLACE: f"VLA -> {self.verdicts[-1]['tray'] if self.verdicts else '?'} tray",
                  INSPECT: self.inspection.status, STOPPED: f"holding still: {self.failure}"}.get(self.phase, "")
        return f"brick {self.brick + 1}/{self.bricks} {self.phase}" + (f" ({detail})" if detail else "")

    def wait(self) -> None:
        """Tests and batched runs: let every background worker finish its current job."""
        self.vla.wait()
        self.inspection.wait()
        self.scorer.wait()

    def step(self, top_rgb, side_rgb, wrist_rgb, q_rad, qdot_rad_s) -> np.ndarray:
        q = np.asarray(q_rad, dtype=float)
        speed = float(np.abs(np.asarray(qdot_rad_s, dtype=float)[:5]).max()) if qdot_rad_s is not None else 0.0
        self.decision += 1
        self.elapsed += 1
        self.still = self.still + 1 if speed < self.still_rad_s else 0
        if self.phase in (APPROACH, PLACE):
            target = self.vla.step(self.decision, q, top_rgb, side_rgb, wrist_rgb)
            if self.phase == APPROACH:
                self._approach_progress(q)
            else:
                self._place_progress()
            return self.applied.copy() if target is None else target
        if self.phase == INSPECT:
            target = self.inspection.step(top_rgb, side_rgb, wrist_rgb, q, qdot_rad_s)
            if self.inspection.state == PLAY and self.applied[5] < JAW_CLOSED_BELOW:
                self.scorer.offer(wrist_rgb, side_rgb, {"decision": self.decision})
            if self.inspection.state == DONE:
                self._enter(HANDOFF)
            elif self.inspection.state == FAILED:
                self._inspection_failed()
            return target
        if self.phase == HANDOFF:
            # The brick can still be settling in the jaws; the last views are still being scored.
            self.scorer.offer(wrist_rgb, side_rgb, {"decision": self.decision})
            if self.elapsed >= self.handoff_dwell and not self.scorer.busy:
                self._decide()
        return self.applied.copy()

    # ------------------------------------------------------------------------------- phases
    def _enter(self, phase: str, **detail) -> None:
        self.phase, self.elapsed, self.still = phase, 0, 0
        self.events.append({"decision": self.decision, "brick": self.brick, "phase": phase, **detail})
        LOG.info("supervisor: brick %d %s %s", self.brick + 1, phase, detail or "")
        if phase == APPROACH:
            self.vla.start(self.tasks["approach"])
        elif phase == INSPECT:
            self.tracker.reset()
            self.inspection.reset(self.applied)

    def _stop(self, reason: str) -> None:
        self.failure = reason
        self._enter(STOPPED, reason=reason)

    def _over_plate(self, q: np.ndarray) -> bool:
        tip = self.kinematics.midpoint(q)
        return bool(np.linalg.norm(tip[:2] - YELLOW_CENTER) < LAYOUT["plate_radius"] and 0.025 < tip[2] < 0.17
                    and q[5] > JAW_CLOSED_BELOW)

    def _approach_progress(self, q: np.ndarray) -> None:
        if self.vla.chunk is None:
            self.elapsed = 0  # the clock starts with the VLA's first action
            return
        if self.elapsed >= self.approach_min and self.still >= self.still_needed and self._over_plate(q):
            self._enter(INSPECT)
        elif self.elapsed >= self.approach_timeout:
            self._stop("the VLA did not stop with the open gripper over the yellow plate")

    def _inspection_failed(self) -> None:
        reason = self.inspection.failure
        if self.applied[5] > JAW_CLOSED_BELOW and self.retries < self.approach_retries:
            # Nothing is in the jaws: let the VLA choose a hover again.
            self.retries += 1
            self._enter(APPROACH, after=f"inspection failed: {reason}")
        else:
            self._stop(f"inspection failed: {reason}")

    def _decide(self) -> None:
        summary = self.tracker.summary()
        verdict = summary["verdict"]
        decided = self.uncertain_as if verdict == "uncertain" else verdict
        summary.update(brick=self.brick, decided=decided, tray="orange" if decided == "defect" else "green")
        self.verdicts.append(summary)
        self.vla.start(self.tasks[decided])
        self._enter(PLACE, **{k: summary[k] for k in ("verdict", "tray", "scored", "alerts")})

    def _place_progress(self) -> None:
        if self.vla.chunk is None:
            self.elapsed = 0
            return
        placed = self.elapsed >= self.place_min and self.still >= self.still_needed and self.applied[5] > JAW_CLOSED_BELOW
        if placed or self.elapsed >= self.place_timeout:
            self.events[-1]["ended"] = "arm still with open jaws" if placed else "timeout"
            self.brick += 1
            self.retries = 0
            if self.brick >= self.bricks:
                self.brick = self.bricks - 1
                self._enter(FINISHED)
            else:
                self._enter(APPROACH)


class Narrated:
    def __init__(self, supervisor: SortSupervisor):
        self.supervisor, self.last = supervisor, None

    def __getattr__(self, name):
        return getattr(self.supervisor, name)

    def step(self, *observation) -> np.ndarray:
        target = self.supervisor.step(*observation)
        status = self.supervisor.status.split(",")[0]
        if status != self.last:
            LOG.info("status: %s", self.supervisor.status)
            self.last = status
        return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Rig config (twocam_hardware)")
    parser.add_argument("--vla", type=Path, required=True, help="SmolVLA export directory (manifest.json, OpenVINO IR)")
    parser.add_argument("--vla-backend", default="openvino")
    parser.add_argument("--vla-device", default="GPU", help="OpenVINO device for the VLA: GPU (integrated Arc), CPU, NPU")
    parser.add_argument("--anomaly", default="auto",
                        help="auto (the repository's Tom/ detector, started here), none, a Tom/ folder, or the "
                             "http://host:port of a running 'sort_anomaly.py serve'")
    parser.add_argument("--anomaly-python", help="Python of the detector's environment (default .venv-detector)")
    parser.add_argument("--uncertain-as", choices=("defect", "good"), default="defect",
                        help="Tray for a brick the inspector could not score")
    parser.add_argument("--bricks", type=int, default=1)
    parser.add_argument("--no-relook", action="store_true")
    parser.add_argument("--save-looks", type=Path, help="Folder for one checked overlay image per inspection camera look")
    parser.add_argument("--execute", action="store_true", help="Explicitly enable position commands and torque")
    parser.add_argument("--seconds", type=float, default=300.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import torch
    from ikplan_planner import registered_offset, rig_model
    from ikplan_scene import ArmKinematics, SceneEstimator
    from physicalai.inference import InferenceModel
    from twocam_hardware import JointCalibration, load_config, run_live

    torch.set_num_threads(2)
    config = load_config(args.config, require_16x9=False)
    calibration = JointCalibration.from_dict(config["joint_calibration"])
    plate_offset = registered_offset(config)
    if plate_offset is None:
        logging.warning("This rig config has no arm registration: jaw positions may be centimetres off the cameras")
    model = rig_model(plate_offset=plate_offset)
    vla = VlaRunner(InferenceModel(args.vla, backend=args.vla_backend, device=args.vla_device), calibration)
    estimator = SceneEstimator(model, device="cpu", align_plates=True, save_looks=args.save_looks)
    with make_pool(1) as pool:
        inspection = IkPlanController(estimator, pool, relook=not args.no_relook, limits=JointLimits.from_rig(args.config),
                                      plate_offset=plate_offset)
        inspector = make_inspector(args.anomaly, args.anomaly_python)
        if inspector is None:
            logging.warning("No anomaly detector: every brick goes to the %s tray",
                            "orange" if args.uncertain_as == "defect" else "green")
        supervisor = SortSupervisor(vla, inspection, ArmKinematics(model), inspector=inspector,
                                    bricks=args.bricks, uncertain_as=args.uncertain_as)
        report = run_live(Narrated(supervisor), config, execute=args.execute, seconds=args.seconds, require_16x9=False)
    report["supervisor"] = {"final": supervisor.status, "events": supervisor.events, "verdicts": supervisor.verdicts,
                            "inspection_plans": inspection.log, "plate_alignment": estimator.alignment.last}
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
