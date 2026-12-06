"""Regression tests for recording clocks, unsynchronized gaps and full-run review."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from Tom.held_inspection.process_run import analyze
from Tom.held_inspection.sources import record_streams


class Stream:
    def __init__(self, times: list[float], stop: Event | None = None) -> None:
        self.times = iter(enumerate(times))
        self.stop = stop

    def latest(self) -> tuple:
        index, t = next(self.times)
        if self.stop and index == 5:
            self.stop.set()
        return SimpleNamespace(
            color=np.full((64, 96, 3), 80, np.uint8), device="test", number=index, received=t
        ), "Live"


class AlwaysAlerts:
    settings = dict.fromkeys(("wrist", "side"), {"heat_low": 0, "heat_high": 1}) | {"threshold": 0.0}

    def inspect(self, wrist: np.ndarray, side: np.ndarray) -> tuple:
        view = dict(box=(0, 0, 1, 1), patch=wrist, heat=np.ones((32, 32)), margin=1.0, color="Red")
        return {"wrist": view, "side": None}, 1.0


class ProcessRunTest(unittest.TestCase):
    def test_capture_and_report_handle_camera_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stop = Event()
            streams = (Stream([5, 5.1, 5.1, 5.9, 6.0, 6.2]), Stream([5.1, 5.1, 5.2, 5.9, 6.0, 6.0], stop))
            record_streams(streams, root, stop)
            meta = json.loads((root / "capture.json").read_text())
            self.assertEqual(meta["frames"], {"wrist": 5, "side": 4})
            output = root / "review"
            output.mkdir()
            paths = [root / "wrist.mp4", root / "side.mp4"]
            result = analyze(paths, output, AlwaysAlerts(), Event(), lambda *_: None, "test")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["sync"], "Rig timestamps")
            self.assertEqual(len(result["alerts"]), 2)
            with (output / "scores.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["state"], "sync_gap")
            self.assertEqual(rows[-1]["state"], "sync_gap")
            self.assertTrue(all(not r["paired_margin"] for r in rows if r["state"] == "sync_gap"))
            self.assertTrue(all(not r["smoothed_margin"] for r in rows if r["state"] == "sync_gap"))
            alert_row = next(r for r in rows if r["state"] == "alert")
            self.assertEqual(alert_row["frame_state"], "alert")
            self.assertEqual(float(alert_row["smoothed_margin"]), float(alert_row["paired_margin"]))
            whole_gap = next(r for r in rows if float(r["time_s"]) == 0.5)
            self.assertEqual(whole_gap["state"], "sync_gap")
            for alert in result["alerts"]:
                self.assertTrue((output / alert["image"]).is_file())
            cap = cv.VideoCapture(str(output / result["video"]))
            try:
                self.assertEqual(round(cap.get(cv.CAP_PROP_FRAME_COUNT)), len(rows))
            finally:
                cap.release()

            partial = root / "partial"
            partial.mkdir()
            interrupt = Event()
            result = analyze(paths, partial, AlwaysAlerts(), interrupt, lambda *_: interrupt.set(), "test")
            self.assertEqual((result["status"], result["samples"]), ("interrupted", 1))
