"""Inventory decoded streams, recorder timestamps and crop proposals before labeling a session."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from perception.inspection.brick_crops import candidates
from perception.inspection.held_views import host_times


def inventory(folder: Path) -> dict:
    report = {"session": str(folder.resolve()), "streams": []}
    for source in sorted(folder.iterdir()):
        if source.suffix.lower() not in {".mov", ".mp4", ".mkv", ".avi", ".webm", ".m4v"}:
            continue
        depth = "_depth" in source.stem.lower()
        stamps = host_times(source)
        times = [stamps[k] for k in sorted(stamps)]
        gaps = np.diff(times)
        cap = cv.VideoCapture(str(source))
        count = proposed = 0
        stream = dict(file=source.name, kind="depth" if depth else "color", fps=cap.get(cv.CAP_PROP_FPS),
                      declared_frames=int(cap.get(cv.CAP_PROP_FRAME_COUNT)), timestamp_rows=len(stamps))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if not count:
                    stream["decoded_size"] = list(frame.shape[1::-1])
                count += 1
                if not depth and candidates(frame):
                    proposed += 1
        finally:
            cap.release()
        stream.update(decoded_frames=count, frames_with_color_proposals=None if depth else proposed,
                      duration_host_s=times[-1]-times[0] if times else None,
                      max_host_gap_s=float(max(gaps)) if len(gaps) else None,
                      nonincreasing_timestamps=int((gaps <= 0).sum()),
                      status="decoded" if count and count == stream["declared_frames"] else "check decoder/count")
        report["streams"].append(stream)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(inventory(args.session), indent=2)
    if args.out:
        with args.out.open("x", encoding="utf8") as out:
            out.write(text)
    print(text)
