"""Replay one brick's labeled pose windows across recordings and export the inspection evidence."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from perception.inspection.brick_crops import candidates
from perception.inspection.model_bundle import BUNDLE, load_bundle
from perception.inspection.held_views import FACES, OUTPUT, BrickRecord, FrameClock, Inspector


def replay(manifest: Path, recordings: Path, bundle: Path, output: Path) -> Path:
    """Score every decodable frame in each requested hold. Select the most anomalous stable burst."""
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        windows = list(csv.DictReader(f))
    if not windows:
        raise ValueError("The hold manifest is empty")
    model, report = load_bundle(bundle)
    name = report["selected"]
    settings = report["models"][name]
    record = BrickRecord(output)
    record.folder.mkdir(parents=True, exist_ok=False)
    attempts = []
    with (record.folder / "frames.jsonl").open("x", encoding="utf8") as audit:
        for row in windows:
            face, source = row["face"], (recordings / row["source"]).resolve()
            start, end = int(row["first_frame"]), int(row["last_frame"])
            px, py = float(row["seed_x"]), float(row["seed_y"])
            if face not in FACES or not (0 <= start <= end and 0 <= px <= 1 and 0 <= py <= 1):
                raise ValueError(f"Invalid hold window: {row}")
            if "_depth" in source.stem.lower():
                raise ValueError(f"Expected an RGB stream: {source}")
            cap = cv.VideoCapture(str(source))
            engine = Inspector(model, settings)
            best = None
            best_rank = (-1, -1.)
            decoded = scored = 0
            try:
                if not cap.isOpened() or (start and not cap.set(cv.CAP_PROP_POS_FRAMES, start)):
                    raise OSError(f"Could not open frame {start} in {source}")
                clock = FrameClock(source, cap.get(cv.CAP_PROP_FPS))
                for frame_id in range(start, end+1):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    decoded += 1
                    if frame_id == start:
                        x, y = px * frame.shape[1], py * frame.shape[0]
                        hits = [o for o in candidates(frame) if o.box[0] <= x < sum(o.box[::2])
                                and o.box[1] <= y < sum(o.box[1::2])]
                        if len(hits) == 1:
                            engine.reset(hits[0])
                    time_s = clock.at(frame_id, cap.get(cv.CAP_PROP_POS_MSEC))
                    obs = engine.observe(frame, frame_id, time_s)
                    scored += obs.score is not None
                    audit.write(json.dumps(dict(source=source.name, face=face, frame=frame_id, time_s=time_s,
                                                state=obs.reason, score=obs.score))+"\n")
                    if len(obs.burst) == 3:
                        scores = [s["score"] for s in obs.burst]
                        rank = (sum(s >= settings["threshold"] for s in scores), float(np.median(scores)))
                        if rank > best_rank:
                            best, best_rank = obs, rank
            finally:
                cap.release()
            decision = "INCOMPLETE"
            if best is not None and decoded == end-start+1:
                decision = record.confirm(face, best, str(source), name, settings["threshold"])
            attempts.append(dict(window=row, decoded=decoded, scored=scored, decision=decision))
    summary = dict(brick_id=record.brick_id, verdict=record.verdict, attempts=attempts, views=record.views)
    (record.folder / "replay.json").write_text(json.dumps(summary, indent=2))
    return record.folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(replay(args.manifest, args.recordings, args.bundle, args.output))


if __name__ == "__main__":
    main()
