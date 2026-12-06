"""Record a Windows application window as a timelapse or normal-speed MP4."""

from datetime import datetime
from pathlib import Path
import sys
from threading import Event
from time import monotonic

import cv2 as cv
import numpy as np
from PIL import Image, ImageGrab, ImageOps


SAMPLE_INTERVAL = 0.5
PLAYBACK_FPS = 20


def record_window(hwnd: int, folder: Path, stop: Event, *, realtime: bool = False) -> Path | None:
    """Record the window off the UI thread. Minimized time is omitted."""
    if sys.platform != "win32":
        raise RuntimeError("Window recording requires Windows.")
    from ctypes import windll, wintypes

    folder.mkdir(parents=True, exist_ok=True)
    prefix = "inspector" if realtime else "desk"
    path = folder / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
    interval = 0.1 if realtime else SAMPLE_INTERVAL
    fps = 10 if realtime else PLAYBACK_FPS
    writer = None
    frames = 0
    previous = None
    next_frame = 0.0
    try:
        while True:
            started = monotonic()
            if not windll.user32.IsIconic(wintypes.HWND(hwnd)):
                image = ImageGrab.grab(window=hwnd)
                if writer is None:
                    size = (image.width // 2 * 2, image.height // 2 * 2)
                    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise OSError("Could not open the MP4 video writer.")
                if image.size != size:
                    image = ImageOps.pad(image, size, method=Image.Resampling.BILINEAR)
                pixels = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR)
                if realtime:
                    if previous is None:
                        next_frame = started
                    while next_frame + interval <= started:
                        writer.write(previous)
                        next_frame += interval
                    previous = pixels
                    next_frame += interval
                writer.write(pixels)
                frames += 1
            else:
                previous = None
            due = next_frame if realtime and previous is not None else started + interval
            if stop.wait(max(0, due - monotonic())):
                break
    finally:
        if writer is not None:
            writer.release()
            if not frames:
                path.unlink(missing_ok=True)
    return path if frames else None
