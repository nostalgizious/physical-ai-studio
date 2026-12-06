"""RGB stream processing and held-view evidence for a single DUPLO brick."""

import csv
from bisect import bisect_left
import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2 as cv
import numpy as np

from perception.inspection.brick_crops import Candidate, candidates, crop, follow, match_box

FACES = ("Top", "Side 1", "Side 2", "Side 3", "Side 4")
OUTPUT = Path(__file__).resolve().parents[4] / "data/inspections"


def host_times(source: Path) -> dict[int, float]:
    """Read the optional frame-to-host-clock sidecar used by the rig recorder."""
    path = source.with_suffix(".csv")
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not {"frame", "host_time_s"}.issubset(rows.fieldnames or ()):
            return {}
        return {int(r["frame"]): float(r["host_time_s"]) for r in rows}


class FrameClock:
    """Keep timestamps in one clock domain even when a recorder sidecar has missing rows."""

    def __init__(self, source: Path, fps: float):
        self.times = host_times(source)
        self.keys = sorted(self.times)
        self.interval = 1 / fps if 0.1 < fps < 1000 else 1 / 30

    def at(self, index: int, media_ms: float) -> float:
        if not self.keys:
            return media_ms / 1000 if media_ms > 0 else index*self.interval
        if index in self.times:
            return self.times[index]
        pos = bisect_left(self.keys, index)
        if 0 < pos < len(self.keys):
            a, b = self.keys[pos-1:pos+1]
            return self.times[a] + (index-a) / (b-a) * (self.times[b]-self.times[a])
        edge = self.keys[0] if pos == 0 else self.keys[-1]
        return self.times[edge] + (index-edge)*self.interval


@dataclass
class Observation:
    scene: np.ndarray
    index: int
    seconds: float
    options: list[Candidate]
    target: Candidate | None = None
    patch: np.ndarray | None = None
    overlay: np.ndarray | None = None
    score: float | None = None
    reason: str = "Select the brick in the scene"
    burst: list = field(default_factory=list)


class Inspector:
    """Follow one operator-selected object and score sufficiently resolved, stable views."""

    def __init__(self, model, settings: dict):
        self.model = model
        self.threshold = settings["threshold"]
        self.heat_max = settings["heat_max"]
        self.reset()

    def reset(self, obj: Candidate | None = None, template: np.ndarray | None = None) -> None:
        self.previous = obj
        self.template = template
        self.thumb = None
        self.history = deque(maxlen=3)
        self.last_time = None

    def observe(self, frame: np.ndarray, index: int, seconds: float) -> Observation:
        from perception.inspection.model_bundle import inspect

        options = candidates(frame)
        obs = Observation(frame, index, seconds, options)
        if self.previous is None:
            return obs
        obj = (follow(self.previous, options) if self.template is None else
               match_box(frame, self.previous, self.template))
        if obj is None:
            self.reset()
            obs.reason = "Target lost or ambiguous · select again"
            return obs
        x, y, w, h = obj.box
        a, b, c, d = self.previous.box
        shift = np.hypot(x+w/2-a-c/2, y+h/2-b-d/2) / max(w, h)
        self.previous = obj
        obs.target = obj
        obs.patch = crop(frame, obj)
        gray = cv.cvtColor(frame[y:y+h, x:x+w], cv.COLOR_BGR2GRAY)
        thumb = cv.resize(gray, (64, 64), interpolation=cv.INTER_AREA)
        change = 255 if self.thumb is None else float(cv.absdiff(thumb, self.thumb).mean())
        self.thumb = thumb
        if min(w, h) < 32 or obj.area < 1000:
            obs.reason = "Too few brick pixels · use a closer view"
        elif cv.Laplacian(gray, cv.CV_32F).var() < 18 or np.mean(gray >= 248) > 0.15 or np.mean(gray < 12) > 0.35:
            obs.reason = "Check focus, exposure or glare"
        elif shift > 0.08 or change > 14:
            obs.reason = "Hold the brick still"
        else:
            obs.score, heat = inspect(self.model, obs.patch)
            colors = cv.applyColorMap(np.uint8(np.clip(heat / max(self.heat_max, 1e-6), 0, 1)*255), cv.COLORMAP_TURBO)
            obs.overlay = cv.addWeighted(obs.patch, 0.55, cv.resize(colors, obs.patch.shape[1::-1]), 0.45, 0)
            if self.last_time is not None and (seconds <= self.last_time or seconds-self.last_time > 0.5):
                self.history.clear()
            self.last_time = seconds
            if not self.history or seconds-self.history[-1]["time_s"] >= .075:
                self.history.append(dict(frame=index, time_s=seconds, score=obs.score))
            obs.burst = list(self.history)
            obs.reason = "Held view ready" if len(obs.burst) == 3 else "Collecting stable frames"
            return obs
        self.history.clear()
        return obs


class BrickRecord:
    """Store operator-confirmed faces, evidence and a machine-readable supervisor verdict."""

    def __init__(self, root: Path = OUTPUT):
        self.brick_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
        self.folder = root / self.brick_id
        self.views = []

    @property
    def verdict(self) -> str:
        if any(v["decision"] == "REJECT" for v in self.views):
            return "REJECT"
        latest = {v["face"]: v["decision"] for v in self.views}
        if all(latest.get(face) == "PASS" for face in FACES):
            return "PASS"
        return "INCOMPLETE"

    def confirm(self, face: str, obs: Observation, source: str, model: str, threshold: float) -> str:
        if face not in FACES or len(obs.burst) != 3 or obs.patch is None or obs.overlay is None:
            raise ValueError("A stable, selected face is required.")
        frames = {f["frame"] for f in obs.burst}
        for old in self.views:
            if source == old["source"] and any(f["frame"] in frames for f in old["burst"]):
                raise ValueError("These frames have already been credited. Rotate and acquire a fresh view.")
        scores = [f["score"] for f in obs.burst]
        decision = "REJECT" if np.median(scores) >= threshold else "PASS"
        if decision == "PASS" and max(scores) >= threshold:
            decision = "RELOOK"
        key = f"view_{len(self.views)+1:03}_{uuid4().hex[:6]}"
        self.folder.mkdir(parents=True, exist_ok=True)
        for suffix, img in (("scene", obs.scene), ("crop", obs.patch), ("heat", obs.overlay)):
            if not cv.imwrite(str(self.folder / f"{key}_{suffix}.png"), img):
                raise OSError("Could not save inspection evidence.")
        entry = dict(face=face, source=source, model=model, threshold=threshold, burst=obs.burst,
                     box=obs.target.box, frame=obs.index, time_s=obs.seconds, score=obs.score,
                     decision=decision, evidence=key)
        self.views.append(entry)
        try:
            temp = self.folder / "inspection.tmp"
            temp.write_text(json.dumps(dict(brick_id=self.brick_id, verdict=self.verdict, views=self.views), indent=2))
            temp.replace(self.folder / "inspection.json")
        except OSError:
            self.views.pop()
            raise
        return decision
