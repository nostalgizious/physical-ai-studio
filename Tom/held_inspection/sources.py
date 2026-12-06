"""Time-matched wrist and side RGB sources for the inspection viewer."""

import csv
import json
import math
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from threading import Event
from time import monotonic

import cv2 as cv
import numpy as np

from .dataset import ROLES

MAX_SKEW = 0.15


def timestamps(path: str | Path, count: int) -> list[float] | None:
    """Read a recorder's frame timestamps and verify their count and order."""
    companion = Path(path).with_suffix(".csv")
    if not companion.exists():
        return None
    with companion.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if "host_time_s" not in (rows.fieldnames or []):
            return None
        times = [float(r["host_time_s"]) for r in rows]
    if len(times) != count or any(not math.isfinite(t) for t in times) or any(b < a for a, b in pairwise(times)):
        raise ValueError(f"Invalid frame timestamps in {companion.name}.")
    return times


class PairedVideos:
    """Match nearest camera frames on the common timeline or across the full recording span."""

    def __init__(self, wrist: str | Path, side: str | Path, *, full_span: bool = False) -> None:
        if Path(wrist).resolve() == Path(side).resolve():
            raise ValueError("Choose two different files for wrist and side.")
        paths = (wrist, side)
        self.caps = [cv.VideoCapture(str(p)) for p in paths]
        try:
            if not all(c.isOpened() for c in self.caps):
                raise OSError("Could not open both video files.")
            counts = [round(c.get(cv.CAP_PROP_FRAME_COUNT)) for c in self.caps]
            fps = [c.get(cv.CAP_PROP_FPS) for c in self.caps]
            if min(counts) < 1 or not all(math.isfinite(f) and f > 0 for f in fps):
                raise ValueError("The video container did not provide a frame count or frame rate.")
            self.clocks = list(map(timestamps, paths, counts))
            if all(t is not None for t in self.clocks):
                self.sync = "Rig timestamps"
            else:
                self.clocks = [[i / f for i in range(n)] for f, n in zip(fps, counts)]
                self.sync = "Aligned at first frame"
            self.common_start = max(t[0] for t in self.clocks)
            self.common_end = min(t[-1] for t in self.clocks)
            if self.common_end < self.common_start:
                raise ValueError("The two recordings have no overlapping time.")
            self.start = min(t[0] for t in self.clocks) if full_span else self.common_start
            self.duration = (max(t[-1] for t in self.clocks) if full_span else self.common_end) - self.start
            self.indices = [-1, -1]
            self.images = [None, None]
        except Exception:
            self.close()
            raise

    def read(self, seconds: float) -> tuple[tuple, float]:
        """Fetch the nearest pair and its host-time separation in seconds."""
        if seconds > self.duration:
            raise StopIteration
        target = self.start + max(0, seconds)
        picked = []
        for i, (cap, clock) in enumerate(zip(self.caps, self.clocks)):
            j = min(bisect_left(clock, target), len(clock) - 1)
            if j > 0 and target - clock[j - 1] < clock[j] - target:
                j -= 1
            picked.append(clock[j])
            if j == self.indices[i]:
                continue
            if j < self.indices[i] or j - self.indices[i] > 24:
                cap.set(cv.CAP_PROP_POS_FRAMES, j)
            else:
                for _ in range(self.indices[i] + 1, j):
                    if not cap.grab():
                        raise OSError("A video stopped decoding before its declared end.")
            ok, frame = cap.read()
            if not ok:
                raise OSError("Could not decode a paired video frame.")
            self.images[i], self.indices[i] = frame, j
        return tuple(self.images), abs(picked[0] - picked[1])

    def close(self) -> None:
        """Release both video decoders."""
        for cap in self.caps:
            cap.release()

    def age(self, seconds: float) -> float:
        """Largest distance between the selected frames and the requested source time."""
        return max(abs(clock[i] - (self.start + seconds)) for i, clock in zip(self.indices, self.clocks, strict=True))


def video_writer(path: Path, fps: float, size: tuple[int, int]) -> cv.VideoWriter:
    """Open a native-resolution RGB track for replay using its timestamp sidecar."""
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Could not create video at {path}")
    return writer


def record_streams(streams: Sequence, folder: Path, stop: Event) -> None:
    """Write the latest unique frames at their native sizes, independently of inference."""
    counts = dict.fromkeys(ROLES, 0)
    previous = dict.fromkeys(ROLES)
    sizes, devices, writers, tables = {}, {}, {}, {}
    error = None
    try:
        with ExitStack() as stack:
            while not stop.is_set():
                for role, stream in zip(ROLES, streams, strict=True):
                    frame, _ = stream.latest()
                    if frame is None or previous[role] == frame.received:
                        continue
                    size = frame.color.shape[1::-1]
                    if role not in writers:
                        writers[role] = video_writer(folder / f"{role}.mp4", 15, size)
                        stack.callback(writers[role].release)
                        file = stack.enter_context((folder / f"{role}.csv").open("x", newline=""))
                        tables[role] = csv.writer(file)
                        tables[role].writerow(("frame", "host_time_s", "device_frame"))
                        sizes[role], devices[role] = size, frame.device
                    if sizes[role] != size:
                        raise ValueError(f"The {role} camera changed resolution during the recording.")
                    writers[role].write(frame.color)
                    tables[role].writerow((counts[role], frame.received, frame.number))
                    counts[role] += 1
                    previous[role] = frame.received
                stop.wait(0.005)
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        (folder / "capture.json").write_text(
            json.dumps(dict(frames=counts, sizes=sizes, devices=devices, error=error), indent=2)
        )


def live_pairs(stop: Event, record_to: Path | None = None) -> Iterator[tuple[tuple[np.ndarray, ...] | None, str]]:
    """Yield fresh paired camera frames or connection status until stopped."""
    import pyrealsense2 as rs
    from cv2_enumerate_cameras import enumerate_cameras
    from perception.cameras.rig_streams import SIDE_SERIAL, TOP_SERIAL, WRIST, RigStream

    prefs = Path.home() / ".duplo-capture.json"
    settings = json.loads(prefs.read_text()) if prefs.exists() else {}
    serial = TOP_SERIAL if settings.get("swapped") else SIDE_SERIAL
    # Starting a RealSense pipeline for an absent serial can block for several seconds.
    while not stop.is_set():
        usb = enumerate_cameras(cv.CAP_DSHOW)
        wrist_present = any(WRIST.lower() in camera.name.lower() for camera in usb)
        rs_present = any(d.get_info(rs.camera_info.serial_number) == serial for d in rs.context().query_devices())
        if wrist_present and rs_present:
            break
        missing = [
            name
            for name, present in (("Innomaker wrist", wrist_present), (f"D415 side {serial}", rs_present))
            if not present
        ]
        yield None, "Disconnected: " + " and ".join(missing)
        stop.wait(1.5)
    if stop.is_set():
        return
    streams = [RigStream(WRIST), RigStream(serial)]
    previous = None
    writer_stop = Event()
    pool = ThreadPoolExecutor(max_workers=1) if record_to is not None else None
    job = None
    try:
        if pool is not None:
            job = pool.submit(record_streams, streams, record_to, writer_stop)
        while not stop.is_set():
            if job is not None and job.done():
                job.result()
            states = [s.latest() for s in streams]
            frames, messages = zip(*states)
            if any(f is None for f in frames):
                yield None, "   |   ".join(messages)
            elif max(monotonic() - f.received for f in frames) > 0.65:
                yield None, "Waiting for fresh camera frames"
            elif abs(frames[0].received - frames[1].received) > MAX_SKEW:
                yield None, "Waiting for a synchronized pair"
            elif tuple(f.number for f in frames) != previous:
                previous = tuple(f.number for f in frames)
                yield tuple(f.color for f in frames), "Live cameras"
            stop.wait(0.035)
    finally:
        writer_stop.set()
        for stream in streams:
            stream.stop.set()
        for stream in streams:
            stream.thread.join(timeout=3.5)
        if pool is not None:
            pool.shutdown()
            if job is not None:
                job.result()
