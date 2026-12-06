# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""The held-brick anomaly inspector for the sort supervisor and the IK inspection.

The inspector is Tom's ``held_inspection.model.HeldInspector`` (``Tom/held_inspection``
with its weights in ``data/teleop_capture/held_inspection_v1``): YOLO finds the
brick in the jaws in the wrist and side views, PatchCore plus a surface classifier
score it, and ``inspect(wrist_bgr, side_bgr)`` returns a fused margin: >= 0 its own
alert, < 0 clear, ``None`` no scored target.

Its packages (anomalib, ultralytics) live in their own environment,
``.venv-detector`` (``setup_rig_env.sh`` creates it), so they cannot disturb the
arm's. ``make_inspector`` therefore starts this file's small server with that
environment's Python and talks to it over localhost; the controllers do that
themselves, nothing has to be started by hand. Other ways in:

    # one pair of images, or a live server for something else to call
    .venv-detector/bin/python examples/duplo_inspection/sort_anomaly.py check WRIST.png SIDE.png
    .venv-detector/bin/python examples/duplo_inspection/sort_anomaly.py serve --port 8765

``VerdictTracker`` turns the per-frame margins collected while the brick is held
into one verdict for the brick: ``defect``, ``good`` or ``uncertain``.
``AsyncScorer`` runs the inspector off the control loop on the newest frame pair.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOM = ROOT / "Tom"
DETECTOR_PYTHON = ROOT / ".venv-detector/bin/python"


def _margin(value) -> float | None:
    return None if value is None or not np.isfinite(value) else float(value)


class TomInspector:
    """``HeldInspector`` in this process; frames are RGB as the control loop has them."""

    def __init__(self, tom_folder: Path, deployment: Path | None = None):
        sys.path.insert(0, str(Path(tom_folder).resolve()))
        from held_inspection.model import HeldInspector

        self.inspector = HeldInspector(deployment)

    def score(self, wrist_rgb: np.ndarray, side_rgb: np.ndarray) -> dict:
        views, fused = self.inspector.inspect(np.ascontiguousarray(wrist_rgb[..., ::-1]),
                                              np.ascontiguousarray(side_rgb[..., ::-1]))
        result: dict = {"fused": _margin(fused)}
        for role, view in views.items():
            result[role] = None if view is None else _margin(view["margin"])
            if view is not None and view.get("color") is not None:
                result.setdefault("color", str(view["color"]))
        return result


class HttpInspector:
    """The same call against ``sort_anomaly.py serve`` in the inspector's own environment."""

    def __init__(self, url: str, timeout_s: float = 3.0):
        self.url, self.timeout_s = url.rstrip("/") + "/inspect", timeout_s

    def score(self, wrist_rgb: np.ndarray, side_rgb: np.ndarray) -> dict:
        import cv2

        body = {}
        for name, frame in (("wrist", wrist_rgb), ("side", side_rgb)):
            ok, encoded = cv2.imencode(".png", np.ascontiguousarray(frame[..., ::-1]))  # lossless: the score reads texture
            if not ok:
                raise ValueError(f"{name}: frame could not be encoded")
            body[name] = base64.b64encode(encoded.tobytes()).decode()
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310 - operator-given rig URL
            return json.loads(response.read())


class DetectorServer:
    """``sort_anomaly.py serve`` as a child process in the detector's environment."""

    def __init__(self, tom_folder: Path = TOM, python: Path = DETECTOR_PYTHON, startup_s: float = 120.0):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.process = subprocess.Popen(  # noqa: S603 - our own script with the operator's paths
            [str(python), str(Path(__file__).resolve()), "serve", "--tom", str(tom_folder), "--port", str(port)])
        atexit.register(self.close)
        deadline = time.monotonic() + startup_s
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"The detector server exited with code {self.process.returncode}; run "
                                   f"'{python} {Path(__file__).name} check WRIST.png SIDE.png' to see why")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=1.0):  # noqa: S310 - localhost
                    return
            except OSError:
                if time.monotonic() > deadline:
                    self.close()
                    raise RuntimeError("The detector server did not come up in time") from None
                time.sleep(0.3)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()


def make_inspector(spec: str | None = "auto", python: str | Path | None = None):
    """The inspector a controller should use.

    ``auto``: the repository's ``Tom`` folder, if it and the detector environment
    exist, else none. ``none``: no detector. ``http(s)://...``: a server that is
    already running. A folder: that ``Tom`` folder, served by ``python`` (default
    ``.venv-detector``), or loaded in this process when ``python`` is ``here``.
    """
    python = DETECTOR_PYTHON if python is None else python
    if spec in (None, "", "none"):
        return None
    if spec == "auto":
        if not ((TOM / "held_inspection/model.py").is_file() and Path(python).is_file()):
            return None
        spec = str(TOM)
    if spec.startswith(("http://", "https://")):
        return HttpInspector(spec)
    if str(python) == "here":
        return TomInspector(Path(spec))
    server = DetectorServer(Path(spec), Path(python))
    inspector = HttpInspector(server.url)
    inspector.server = server
    return inspector


class VerdictTracker:
    """One verdict per brick from the margins seen while it was held.

    The inspector's own cutoff (margin 0) is tuned per pose: on its 129 held-out
    poses it alerted on 40 of 40 defective and 8 of 80 healthy ones. Over the many
    frames of one inspection that would flag most healthy bricks. On those poses
    every healthy alert stayed below 0.16 and every defective pose reached 0.24, so
    a frame counts as an alert from ``alert_margin`` 0.2, and a brick is a defect
    after ``min_alerts`` such frames. ``good`` needs ``min_scored`` scored frames;
    with fewer the brick was not inspected and the verdict is ``uncertain``.
    """

    def __init__(self, *, alert_margin: float = 0.2, min_alerts: int = 2, min_scored: int = 5):
        self.alert_margin, self.min_alerts, self.min_scored = alert_margin, min_alerts, min_scored
        self.reset()

    def reset(self) -> None:
        self.samples: list[dict] = []

    def add(self, sample: dict) -> None:
        self.samples.append(sample)

    def summary(self) -> dict:
        margins = [s.get("fused") for s in self.samples]
        scored = [m for m in margins if m is not None]
        alerts = sum(m >= self.alert_margin for m in scored)
        if alerts >= self.min_alerts:
            verdict = "defect"
        elif len(scored) >= self.min_scored:
            verdict = "good"
        else:
            verdict = "uncertain"
        colors = [s["color"] for s in self.samples if s.get("color")]
        return {"verdict": verdict, "samples": len(margins), "scored": len(scored), "alerts": alerts,
                "weak_alerts": sum(0 <= m < self.alert_margin for m in scored),
                "strongest_margin": max(scored) if scored else None,
                "color": max(set(colors), key=colors.count) if colors else None,
                "errors": sum("error" in s for s in self.samples)}


class AsyncScorer:
    """Score the newest frame pair in a worker thread; frames offered meanwhile are dropped."""

    def __init__(self, inspector, tracker: VerdictTracker):
        self.inspector, self.tracker = inspector, tracker
        self._thread: threading.Thread | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def offer(self, wrist_rgb: np.ndarray, side_rgb: np.ndarray, tag: dict | None = None) -> bool:
        if self.inspector is None or self.busy:
            return False
        self._thread = threading.Thread(target=self._run, args=(wrist_rgb.copy(), side_rgb.copy(), tag or {}), daemon=True)
        self._thread.start()
        return True

    def _run(self, wrist: np.ndarray, side: np.ndarray, tag: dict) -> None:
        try:
            sample = dict(self.inspector.score(wrist, side))
        except Exception as error:  # a detector fault must not stop the arm; it shows up as "uncertain"
            sample = {"fused": None, "error": repr(error)}
        self.tracker.add({**sample, **tag})

    def wait(self, timeout_s: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout_s)


def serve(tom_folder: Path, host: str, port: int, deployment: Path | None) -> None:
    import cv2

    inspector = TomInspector(tom_folder, deployment)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            self.send_response(200 if self.path.rstrip("/") == "/health" else 404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path.rstrip("/") != "/inspect":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            frames = [cv2.imdecode(np.frombuffer(base64.b64decode(body[name]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
                      for name in ("wrist", "side")]
            with lock:
                payload = json.dumps(inspector.score(*frames)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args) -> None:
            return

    print(f"held-brick inspector on http://{host}:{port}/inspect", flush=True)
    HTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--tom", type=Path, default=TOM, help="Folder that holds held_inspection/")
    server.add_argument("--deployment", type=Path, help="Another deployment.json or model folder")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8765)
    check = commands.add_parser("check", help="Score wrist/side image pairs and print the per-brick verdict")
    check.add_argument("images", type=Path, nargs="+", help="WRIST SIDE [WRIST SIDE ...]: frames of one held brick")
    check.add_argument("--tom", type=Path, default=TOM)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.tom, args.host, args.port, args.deployment)
    else:
        import cv2

        if len(args.images) % 2:
            parser.error("Give the images in wrist, side pairs")
        local, tracker = TomInspector(args.tom), VerdictTracker(min_scored=1)
        for wrist, side in zip(args.images[::2], args.images[1::2], strict=True):
            sample = local.score(cv2.imread(str(wrist))[..., ::-1], cv2.imread(str(side))[..., ::-1])
            tracker.add(sample)
            print(wrist.name, json.dumps(sample))
        print(json.dumps(tracker.summary()))
