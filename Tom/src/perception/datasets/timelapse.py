"""Record the Windows capture desk as a sped-up MP4."""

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


def record_window(hwnd: int, folder: Path, stop: Event) -> Path | None:
    """Sample the desk window until stopped and return the finalized video path."""
    if sys.platform != "win32":
        raise RuntimeError("Window recording requires Windows.")
    from ctypes import windll, wintypes

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"desk_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
    writer = None
    frames = 0
    try:
        while True:
            started = monotonic()
            if not windll.user32.IsIconic(wintypes.HWND(hwnd)):
                image = ImageGrab.grab(window=hwnd)
                if writer is None:
                    size = (image.width // 2 * 2, image.height // 2 * 2)
                    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), PLAYBACK_FPS, size)
                    if not writer.isOpened():
                        raise OSError("Could not open the MP4 video writer.")
                if image.size != size:
                    image = ImageOps.pad(image, size, method=Image.Resampling.BILINEAR)
                writer.write(cv.cvtColor(np.asarray(image), cv.COLOR_RGB2BGR))
                frames += 1
            if stop.wait(max(0, SAMPLE_INTERVAL - (monotonic() - started))):
                break
    finally:
        if writer is not None:
            writer.release()
            if not frames:
                path.unlink(missing_ok=True)
    return path if frames else None
