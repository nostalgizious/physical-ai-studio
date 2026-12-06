# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Device-free tests of the sort supervisor: VLA hand-offs, verdict routing, safe stops."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import HTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
from ikplan_controller import DONE, FAILED, PLAY
from sort_anomaly import AsyncScorer, HttpInspector, VerdictTracker
from sort_supervisor import APPROACH, FINISHED, INSPECT, PLACE, STOPPED, TASKS, SortSupervisor, VlaRunner, vla_view

OVER_PLATE = np.array([0.18, -0.03, 0.08])
HOME = np.array([0.0, -1.2, 1.2, 0.6, 0.0, 0.5])
FRAME = np.zeros((480, 640, 3), np.uint8)


class Calibration(SimpleNamespace):
    def __init__(self):
        super().__init__(normalized_origin=np.array([0.0, 1.0, 9.0, 3.0, 0.0, 2.0]), radian_origin=np.zeros(6),
                         radians_per_normalized=np.array([0.02, 0.018, 0.017, 0.0175, 0.03, 0.012]))


class FakeVla:
    """Chunks that hold a per-task pose: hover with open jaws, or standby with open jaws."""

    def __init__(self, calibration):
        self.calibration, self.calls, self.resets = calibration, [], 0
        self.hover = np.array([0.1, 0.3, 0.9, 1.2, 0.0, 0.56])

    def predict_action_chunk(self, observation):
        task = observation["task"][0]
        self.calls.append((task, observation["state"].copy(), {k: v.shape for k, v in observation.items() if k.startswith("images")}))
        pose = self.hover if task == TASKS["approach"] else HOME
        c = self.calibration
        return np.tile(c.normalized_origin + (pose - c.radian_origin) / c.radians_per_normalized, (50, 1))

    def reset(self):
        self.resets += 1


class FakeInspection:
    """Stands in for IkPlanController: plays with closed jaws for a while, then done or failed."""

    def __init__(self, outcomes=("done",), play=20):
        self.outcomes, self.play, self.runs = list(outcomes), play, 0
        self.state, self.failure, self.status, self.log = PLAY, None, "playing", []

    def reset(self, q):
        self.outcome = self.outcomes[min(self.runs, len(self.outcomes) - 1)]
        self.runs += 1
        self.steps, self.state, self.failure, self.start = 0, PLAY, None, np.asarray(q, dtype=float).copy()

    def set_applied(self, applied):
        pass

    def wait(self):
        pass

    def step(self, top, side, wrist, q, qdot):
        self.steps += 1
        target = self.start.copy()
        if self.outcome == "done":
            target[5] = 0.16  # holding the brick
            if self.steps >= self.play:
                self.state = DONE
        elif self.steps >= 3:
            self.state, self.failure = FAILED, "no usable plan"
        return target


class FakeInspector:
    def __init__(self, margins):
        self.margins, self.count = margins, 0

    def score(self, wrist, side):
        self.count += 1
        margin = self.margins[min(self.count - 1, len(self.margins) - 1)]
        return {"fused": margin, "wrist": margin, "side": None, "color": "Red"}


def make(vla_model=None, inspection=None, inspector=None, over_plate=True, **kwargs):
    calibration = Calibration()
    vla_model = vla_model or FakeVla(calibration)
    kinematics = SimpleNamespace(midpoint=lambda q: OVER_PLATE if over_plate else np.array([0.0, 0.25, 0.1]))
    supervisor = SortSupervisor(VlaRunner(vla_model, calibration), inspection or FakeInspection(), kinematics,
                                inspector=inspector, approach_min_s=0.4, place_min_s=0.4, still_s=0.24,
                                handoff_dwell_s=0.24, **kwargs)
    return supervisor, vla_model


def run(supervisor, decisions=400):
    """Closed loop with an ideal arm: the measured pose follows the target after one decision."""
    q = HOME.copy()
    supervisor.reset(q)
    phases, previous = [], q.copy()
    for _ in range(decisions):
        target = supervisor.step(FRAME, FRAME, FRAME, q, (q - previous) / 0.08)
        supervisor.wait()
        supervisor.set_applied(target)
        previous, q = q, np.asarray(target, dtype=float).copy()
        if not phases or phases[-1] != supervisor.phase:
            phases.append(supervisor.phase)
        if supervisor.done:
            break
    return phases


def test_vla_view_crops_wide_frames_to_the_recorded_format():
    wide = np.zeros((720, 1280, 3), np.uint8)
    wide[:, 160:1120] = 200  # the 4:3 middle
    view = vla_view(wide)
    assert view.shape == (480, 640, 3) and view.min() == 200
    assert vla_view(FRAME) is not None and vla_view(FRAME).shape == (480, 640, 3)


def test_vla_units_round_trip_and_observation_format():
    calibration = Calibration()
    model = FakeVla(calibration)
    runner = VlaRunner(model, calibration)
    q = np.array([0.2, -0.4, 0.7, 0.1, -1.0, 0.3])
    assert np.allclose(runner.to_radians(runner.to_normalized(q)), q)
    runner.start(TASKS["approach"])
    assert runner.step(1, q, FRAME, FRAME, FRAME) is None  # first chunk not there yet: caller holds
    runner.wait()
    target = runner.step(2, q, FRAME, FRAME, FRAME)
    assert np.allclose(target, model.hover)
    task, state, images = model.calls[0]
    assert task == TASKS["approach"] and state.shape == (1, 6) and state.dtype == np.float32
    assert np.allclose(state[0], runner.to_normalized(q), atol=1e-4)
    assert images == {"images.top": (1, 480, 640, 3), "images.side": (1, 480, 640, 3), "images.wrist": (1, 480, 640, 3)}


def test_a_chunk_for_the_previous_skill_is_discarded():
    calibration = Calibration()
    release = threading.Event()

    class Slow(FakeVla):
        def predict_action_chunk(self, observation):
            release.wait(2)
            return super().predict_action_chunk(observation)

    runner = VlaRunner(Slow(calibration), calibration)
    runner.start(TASKS["approach"])
    runner.step(1, HOME, FRAME, FRAME, FRAME)
    runner.start(TASKS["defect"])  # the skill changes while the approach chunk is still being computed
    release.set()
    runner.wait()
    assert runner.step(2, HOME, FRAME, FRAME, FRAME) is None  # the stale hover chunk was dropped
    runner.wait()
    assert np.allclose(runner.step(3, HOME, FRAME, FRAME, FRAME), HOME)


@pytest.mark.parametrize(("margins", "verdict", "tray"), [([-1.0] * 30, "good", "green"), ([0.8] * 30, "defect", "orange")])
def test_verdict_picks_the_place_task(margins, verdict, tray):
    supervisor, model = make(inspector=FakeInspector(margins))
    phases = run(supervisor)
    assert phases == [APPROACH, INSPECT, "handoff", PLACE, FINISHED]
    assert supervisor.verdicts[0]["verdict"] == verdict and supervisor.verdicts[0]["tray"] == tray
    assert supervisor.verdicts[0]["color"] == "Red"
    tasks = [call[0] for call in model.calls]
    assert tasks[0] == TASKS["approach"] and tasks[-1] == TASKS[verdict]
    assert TASKS["good" if verdict == "defect" else "defect"] not in tasks


def test_unscored_brick_goes_to_the_configured_tray():
    supervisor, _ = make(inspector=None)
    run(supervisor)
    assert supervisor.verdicts[0]["verdict"] == "uncertain" and supervisor.verdicts[0]["tray"] == "orange"
    supervisor, _ = make(inspector=None, uncertain_as="good")
    run(supervisor)
    assert supervisor.verdicts[0]["tray"] == "green"


def test_a_detector_fault_does_not_stop_the_arm():
    class Broken:
        def score(self, wrist, side):
            raise ConnectionError("inspector offline")

    supervisor, _ = make(inspector=Broken())
    assert run(supervisor)[-1] == FINISHED
    assert supervisor.verdicts[0]["verdict"] == "uncertain" and supervisor.verdicts[0]["errors"] > 0


def test_several_bricks_loop_back_to_the_approach():
    supervisor, model = make(inspector=FakeInspector([-1.0]), bricks=2)
    phases = run(supervisor, 800)
    assert phases == [APPROACH, INSPECT, "handoff", PLACE] * 2 + [FINISHED]
    assert len(supervisor.verdicts) == 2
    assert model.resets == 5  # construction, start, and one per later skill: place, approach, place


def test_failed_inspection_with_open_jaws_retries_the_approach_then_stops_still():
    supervisor, _ = make(inspection=FakeInspection(outcomes=("failed", "done")))
    assert run(supervisor) == [APPROACH, INSPECT, APPROACH, INSPECT, "handoff", PLACE, FINISHED]
    supervisor, _ = make(inspection=FakeInspection(outcomes=("failed",)), approach_retries=1)
    phases = run(supervisor)
    assert phases[-1] == STOPPED and "inspection failed" in supervisor.failure
    held = supervisor.applied.copy()
    assert np.allclose(supervisor.step(FRAME, FRAME, FRAME, held, np.zeros(6)), held)


def test_approach_that_never_reaches_the_plate_stops_still():
    supervisor, _ = make(over_plate=False, approach_timeout_s=2.0)
    assert run(supervisor) == [APPROACH, STOPPED]
    assert "over the yellow plate" in supervisor.failure


def test_verdict_tracker_ignores_weak_and_single_alerts():
    tracker = VerdictTracker()
    for margin in [-1.0] * 20 + [0.1] * 6 + [0.5]:  # weak alerts and one strong frame: still a healthy brick
        tracker.add({"fused": margin})
    summary = tracker.summary()
    assert summary["verdict"] == "good" and summary["weak_alerts"] == 6 and summary["alerts"] == 1
    tracker.add({"fused": 0.3})
    assert tracker.summary()["verdict"] == "defect"
    tracker.reset()
    tracker.add({"fused": None})
    assert tracker.summary()["verdict"] == "uncertain"


def test_http_inspector_round_trip():
    import cv2
    import sort_anomaly

    seen = {}

    class Handler(sort_anomaly.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            import base64

            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            for name in ("wrist", "side"):
                seen[name] = cv2.imdecode(np.frombuffer(base64.b64decode(body[name]), np.uint8), cv2.IMREAD_COLOR).shape
            payload = json.dumps({"fused": 0.25, "wrist": 0.25, "side": None}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        tracker = VerdictTracker()
        scorer = AsyncScorer(HttpInspector(f"http://127.0.0.1:{server.server_address[1]}"), tracker)
        assert scorer.offer(FRAME, np.zeros((1080, 1920, 3), np.uint8))
        scorer.wait(5)
    finally:
        server.shutdown()
    assert seen == {"wrist": (480, 640, 3), "side": (1080, 1920, 3)}
    assert tracker.samples[0]["fused"] == 0.25
    assert urllib.request is not None
