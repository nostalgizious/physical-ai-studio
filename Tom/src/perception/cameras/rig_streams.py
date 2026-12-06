"""Independent color streams for the teleoperation capture station on Windows."""

from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import monotonic

import cv2 as cv
import numpy as np
import pyrealsense2 as rs
from cv2_enumerate_cameras import enumerate_cameras


TOP_SERIAL = "243722064948"
SIDE_SERIAL = "409522061795"
WRIST = "Innomaker-U20CAM"


@dataclass(frozen=True)
class Frame:
    color: np.ndarray
    received: float
    device: str
    number: int
    depth: np.ndarray | None = None
    scale: float | None = None
    device_ms: float | None = None


class RigStream:
    """A failed or disconnected camera retries without interrupting the other previews."""

    def __init__(self, device):
        self.device = device
        self.stop = Event()
        self.lock = Lock()
        self.frame = None
        self.message = "Connecting…"
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def latest(self):
        with self.lock:
            return self.frame, self.message

    def _publish(self, frame):
        with self.lock:
            self.frame = frame
            self.message = "Live"

    def _run(self):
        while not self.stop.is_set():
            try:
                if self.device == WRIST:
                    self._webcam()
                else:
                    self._realsense()
            except (RuntimeError, OSError, cv.error) as exc:
                with self.lock:
                    self.frame = None
                    self.message = str(exc).splitlines()[0]
                self.stop.wait(2)

    def _webcam(self):
        device = next((d for d in enumerate_cameras(cv.CAP_DSHOW)
                       if WRIST.lower() in d.name.lower()), None)
        if device is None:
            raise OSError("Wrist camera disconnected")
        cap = cv.VideoCapture(device.index, device.backend)
        try:
            if not cap.isOpened():
                raise OSError("Wrist camera busy or disconnected")
            cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)
            number = 0
            while not self.stop.is_set():
                ok, image = cap.read()
                if not ok:
                    raise OSError("Wrist camera returned no image")
                number += 1
                # This U20 can return a completely black image while exposure starts.
                if not image[::8, ::8].any():
                    with self.lock:
                        self.frame = None
                        self.message = "Waiting for an exposed wrist image"
                    continue
                self._publish(Frame(image, monotonic(), device.name, number))
        finally:
            cap.release()

    def _realsense(self):
        pipeline = rs.pipeline()
        for width, height in ((1920, 1080), (1280, 720), (640, 480)):
            config = rs.config()
            config.enable_device(self.device)
            config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 15)
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
            try:
                pipeline.start(config)
                break
            except RuntimeError as exc:
                if width == 640:
                    raise OSError(f"D415 {self.device}: {exc}") from exc
        try:
            align = rs.align(rs.stream.color)
            while not self.stop.is_set():
                frames = pipeline.wait_for_frames(3000)
                received = monotonic()
                aligned = align.process(frames)
                color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
                if color and depth:
                    self._publish(Frame(np.asanyarray(color.get_data()).copy(), received, self.device,
                                        color.get_frame_number(), np.asanyarray(depth.get_data()).copy(),
                                        depth.get_units(), color.get_timestamp()))
        finally:
            pipeline.stop()

