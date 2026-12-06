"""Keep live capture current while a background worker runs inspection on the latest frame."""

import threading
import time
from pathlib import Path

import cv2 as cv

from .pipeline import MODEL, WEIGHTS, DuploInspector
from .view import render

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class Stream:
    """Each source has a generation number so slow results from previous feeds are discarded."""

    def __init__(self, detector: Path = WEIGHTS, model: Path = MODEL):
        self.lock = threading.Condition()
        self.source = None
        self.generation = 0
        self.closed = False
        self.pending = self.result = None
        self.info = "Choose an image, video or camera"
        self.error = ""
        self.model_error = ""
        self.detector, self.model = detector, model
        self.capture_thread = threading.Thread(target=self._capture, daemon=True)
        self.inference_thread = threading.Thread(target=self._inspect, daemon=True)
        self.capture_thread.start()
        self.inference_thread.start()

    def open(self, source: str | int | Path) -> None:
        with self.lock:
            self.generation += 1
            self.pending = self.result = None
            self.source = source
            self.error = self.model_error
            self.info = "Opening source"
            self.lock.notify_all()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.lock.notify_all()

    def wait(self) -> None:
        """Finish the current inference and give the camera driver time to release its device."""
        self.inference_thread.join()
        self.capture_thread.join(timeout=3)

    def _publish(self, gen: int, frame, index: int) -> None:
        with self.lock:
            if gen == self.generation:
                self.pending = (gen, frame, index)
                self.lock.notify_all()

    def _read(self, source, gen: int) -> None:
        if isinstance(source, Path) and source.suffix.lower() in IMAGES:
            frame = cv.imread(str(source))
            if frame is None:
                raise OSError(f"Could not open {source.name}")
            self._publish(gen, frame, 0)
            return
        video = isinstance(source, Path)
        if video and "_depth" in source.stem.lower():
            raise ValueError("Select a color recording. This model expects RGB images.")
        if isinstance(source, str) and source.startswith("D415/"):
            from perception.cameras.realsense import RealSenseRGB

            cap = RealSenseRGB(source.partition("/")[2])
        else:
            cap = cv.VideoCapture(str(source) if video else source)
        try:
            if hasattr(cap, "isOpened") and not cap.isOpened():
                raise OSError(f"Cannot open {source}. Check the camera index, file or codec.")
            if video:
                from perception.inspection.held_views import FrameClock

                clock = FrameClock(source, cap.get(cv.CAP_PROP_FPS))
                baseline = None
            index = 0
            started = time.monotonic()
            while gen == self.generation and not self.closed:
                ok, frame = cap.read()
                if not ok:
                    if not video or index == 0:
                        raise OSError("The source returned no image")
                    with self.lock:
                        if gen == self.generation:
                            self.info = "End of recording"
                    break
                if video:
                    timestamp = clock.at(index, cap.get(cv.CAP_PROP_POS_MSEC))
                    if baseline is None:
                        baseline = timestamp
                    with self.lock:
                        if self.lock.wait_for(
                            lambda: gen != self.generation or self.closed,
                            max(0, started + timestamp - baseline - time.monotonic()),
                        ):
                            break
                self._publish(gen, frame, index)
                index += 1
        finally:
            cap.release()

    def _capture(self) -> None:
        previous = 0
        while True:
            with self.lock:
                self.lock.wait_for(lambda current=previous: self.closed or self.generation != current)
                if self.closed:
                    return
                previous, source = self.generation, self.source
            try:
                self._read(source, previous)
            except Exception as exc:
                with self.lock:
                    if self.generation == previous:
                        self.error = str(exc)

    def _inspect(self) -> None:
        try:
            engine = DuploInspector(self.detector, self.model)
        except Exception as exc:
            with self.lock:
                self.error = self.model_error = f"Model could not load. {exc}"
            return
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                gen, frame, index = self.pending
                self.pending = None
            try:
                start = time.perf_counter()
                result = engine.inspect(frame)
                scene, tiles = render(frame, result, engine.heat_low, engine.heat_high)
                elapsed = time.perf_counter() - start
                with self.lock:
                    if gen == self.generation:
                        self.result = (index, result.status, result.count, result.threshold, scene, tiles, elapsed)
                        if self.info != "End of recording":
                            self.info = "Live" if not isinstance(self.source, Path) else self.source.name
            except Exception as exc:
                with self.lock:
                    if self.generation == gen:
                        self.error = f"Could not inspect frame {index}. {exc}"
