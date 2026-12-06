"""Record independent RGB tracks and review a complete two-camera inspection run."""

import csv
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import ExitStack, closing
from datetime import datetime
from html import escape
from pathlib import Path
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING

import cv2 as cv
import numpy as np

from .brick_color import held_color
from .dataset import ROLES, ROOT
from .sources import MAX_SKEW, PairedVideos
from .temporal import Verdict, VideoScore, decision

RUNS = ROOT.parent / "inspection_runs"
RATE = 10

if TYPE_CHECKING:
    from .model import HeldInspector


def new_folder(parent: Path = RUNS, prefix: str = "run") -> Path:
    """Give each recording or analysis a separate output directory."""
    folder = parent / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    return folder


def review_writer(folder: Path) -> tuple[cv.VideoWriter, str]:
    """Encode a browser-playable review with Windows Media Foundation or VP8."""
    if sys.platform == "win32":
        name = "inspection.mp4"
        writer = cv.VideoWriter(str(folder / name), cv.CAP_MSMF, cv.VideoWriter_fourcc(*"H264"), RATE, (960, 480))
        if writer.isOpened():
            return writer, name
        writer.release()
    name = "inspection.webm"
    writer = cv.VideoWriter(str(folder / name), cv.CAP_FFMPEG, cv.VideoWriter_fourcc(*"VP80"), RATE, (960, 480))
    if not writer.isOpened():
        writer.release()
        raise OSError("Could not open a video encoder for the inspection report.")
    return writer, name


def visual(frame: np.ndarray, view: dict | None, cfg: dict) -> tuple:
    """Draw the selected box and return the original crop and fixed-scale evidence overlay."""
    h, w = frame.shape[:2]
    scene = cv.resize(frame, (640, max(1, round(640 * h / w))), interpolation=cv.INTER_AREA)
    if view is None:
        return scene, None, None
    x, y, r, b = view["box"]
    hh, ww = scene.shape[:2]
    cv.rectangle(scene, (round(x * ww), round(y * hh)), (round(r * ww), round(b * hh)), (108, 239, 176), 2, cv.LINE_AA)
    patch = view["patch"]
    heat = cv.resize(view["heat"], (patch.shape[1], patch.shape[0]))
    strength = np.clip((heat - cfg["heat_low"]) / max(0.001, cfg["heat_high"] - cfg["heat_low"]), 0, 1)
    colors = cv.applyColorMap((strength * 255).astype(np.uint8), cv.COLORMAP_INFERNO)
    alpha = (0.75 * strength)[:, :, None]
    return scene, patch, np.uint8(patch * (1 - alpha) + colors * alpha)


def inspect_pair(model: "HeldInspector", frames: Sequence[np.ndarray]) -> tuple:
    """Return exactly the images and scores used by the live GUI and the saved review."""
    start = monotonic()
    views, fused = model.inspect(*frames)
    images = [visual(f, views[c], model.settings[c]) for c, f in zip(ROLES, frames, strict=True)]
    margins = [None if views[c] is None else views[c]["margin"] for c in ROLES]
    delta = None if fused is None else fused - model.settings["threshold"]
    return images, margins, delta, held_color(views), (monotonic() - start) * 1000


def review_frame(
    result: tuple | None, message: str, seconds: float, verdict: str, smoothed: float | None = None
) -> np.ndarray:
    """Compose the two scenes, crops and heatmaps for ordinary video players."""
    canvas = np.full((480, 960, 3), (35, 39, 37), dtype=np.uint8)

    def title(s: str, x: int, y: int, scale: float = 0.55) -> None:
        cv.putText(canvas, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, (240, 245, 242), 1, cv.LINE_AA)

    bar = {"alert": (60, 54, 177), "clear": (68, 112, 29)}.get(verdict, (40, 100, 147))
    cv.rectangle(canvas, (0, 0), (959, 45), bar, -1)
    title(f"{seconds:.1f} s     {message}", 12, 30, 0.75)
    if result is None:
        return canvas
    images, margins, delta, brick, _ = result
    stats = f"Avg {smoothed:+.2f}   " if smoothed is not None else ""
    stats += f"Frame {delta:+.2f}" if delta is not None else "Unscored"
    title(f"{brick or ''}   {stats}", 570, 29)
    for i, (role, (scene, crop, heat), margin) in enumerate(zip(ROLES, images, margins, strict=True)):
        left = 480 * i
        title(role.title() + (f"   {margin:+.2f}" if margin is not None else "   No target"), left + 12, 69)
        h, w = scene.shape[:2]
        ratio = min(464 / w, 222 / h)
        pic = cv.resize(scene, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv.INTER_AREA)
        col = left + (480 - pic.shape[1]) // 2
        canvas[76 : 76 + pic.shape[0], col : col + pic.shape[1]] = pic
        for j, (name, image) in enumerate((("Crop", crop), ("Heatmap", heat))):
            x = left + 56 + j * 222
            title(name, x, 324)
            if image is not None:
                canvas[331:467, x : x + 136] = cv.resize(image, (136, 136))
    return canvas


def write_report(folder: Path, summary: dict, episodes: list[dict]) -> None:
    """Link each alert interval to a still of its strongest scored moment."""

    def fmt(t: float) -> str:
        return f"{int(t) // 60:02}:{t % 60:04.1f}"

    items = "".join(
        f'<li><a href="#video" data-seek="{e["start_s"]}">{fmt(e["start_s"])} &ndash; {fmt(e["end_s"])}</a>'
        f" &middot; {escape(e['camera'])} &middot; {escape(e['color'] or 'Uncertain')} "
        f'&middot; <a href="{e["image"]}">Peak heatmap ({e["peak_score"]:+.2f})</a></li>'
        for e in episodes
    )
    counts = ", ".join(f"{v} {escape(k.replace('_', ' '))}" for k, v in summary["samples_by_state"].items())
    html = (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>DUPLO inspection run</title>'
        "<style>body{font:17px system-ui;max-width:760px;margin:4rem auto;padding:0 1rem;color:#21372d}"
        "a{color:#165c47}li{padding:.3rem}h2{margin-top:2rem}video{width:100%;background:#232725}</style><h1>DUPLO inspection run</h1>"
        f"<p>{escape(summary['status'].title())} &middot; {summary['samples']} time samples at {RATE} Hz"
        f" &middot; {fmt(summary['duration_s'])} total footage</p><p>{counts}</p>"
        f'<video id="video" src="{summary["video"]}" controls preload="metadata"></video>'
        f'<p><a href="{summary["video"]}" download>Save annotated video</a> &middot; <a href="scores.csv">Scores by timestamp</a></p>'
        f"<h2>Alert intervals ({len(episodes)})</h2><p>Select a time to replay that interval or open its strongest heatmap. "
        "Intervals follow the smoothed verdict. Peak heatmaps show individual frames. "
        "One brick can appear in several intervals.</p>"
        + (f"<ol>{items}</ol>" if episodes else "<p>No alerts in the analyzed samples.</p>")
        + '<script>const video=document.querySelector("video");for(const a of document.querySelectorAll("[data-seek]"))'
        "{a.onclick=()=>{video.currentTime=Number(a.dataset.seek);video.pause()}}</script></html>"
    )
    (folder / "report.html").write_text(html, encoding="utf-8")


def analyze(
    paths: Sequence,
    folder: Path,
    model: "HeldInspector",
    stop: Event,
    progress: Callable,
    model_source: str,
    *,
    history: VideoScore | None = None,
) -> dict:
    """Process the full timeline at 10 Hz and log gaps wherever either camera lacks a fresh frame."""
    counts, episodes = Counter(), []
    active, peak, result = None, None, None
    prev_indices = None
    if history is None:
        history = VideoScore()
    else:
        history.reset()

    def finish_alert() -> None:
        nonlocal active, peak
        if active:
            if not cv.imwrite(str(folder / active["image"]), peak):
                raise OSError("Could not save the alert image.")
            episodes.append(active)
            active = peak = None

    with closing(PairedVideos(*paths, full_span=True)) as pair, ExitStack() as stack:
        video, filename = review_writer(folder)
        stack.callback(video.release)
        file = stack.enter_context((folder / "scores.csv").open("x", newline=""))
        log = csv.writer(file)
        log.writerow((
            "time_s",
            "wrist_frame",
            "side_frame",
            "skew_s",
            "state",
            "held_color",
            "wrist_margin",
            "side_margin",
            "paired_margin",
            "smoothed_margin",
            "frame_state",
        ))
        for index in range(int(pair.duration * RATE) + 1):
            if stop.is_set():
                break
            t = index / RATE
            frames, skew = pair.read(t)
            indices = tuple(pair.indices)
            # Both cameras can drop out together and still have near-identical old timestamps.
            if not pair.common_start <= pair.start + t <= pair.common_end or skew > MAX_SKEW or pair.age(t) > MAX_SKEW:
                result = None
                history.reset()
                verdict = Verdict("sync_gap", "Waiting for synchronized frames", None)
                prev_indices = None
            else:
                if prev_indices != indices:
                    result = inspect_pair(model, frames)
                    verdict = history.update(t, *result[1:4])
                prev_indices = indices
            margins, score, color = result[1:4] if result else ((None, None), None, None)
            state, word = verdict.state, verdict.text
            counts[state] += 1
            frame_state = decision(margins, score)[0] if result else state
            log.writerow((t, *indices, round(skew, 5), state, color, *margins, score, verdict.score, frame_state))
            image = review_frame(result, word, t, state, verdict.score)
            video.write(image)
            if state == "alert":
                if active is None:
                    active = dict(start_s=t, image=f"alert_{len(episodes) + 1:04}.jpg", peak_score=-float("inf"))
                active["end_s"] = t
                if score > active["peak_score"]:
                    active.update(peak_score=score, peak_s=t, camera=word.removeprefix("Anomaly - "), color=color)
                    peak = image
            else:
                finish_alert()
            progress(f"Analyzing {t:.1f} / {pair.duration:.1f} s", result)
        finish_alert()
        summary = dict(
            status="complete" if sum(counts.values()) == int(pair.duration * RATE) + 1 else "interrupted",
            duration_s=pair.duration,
            analysis_hz=RATE,
            score_half_life_s=history.HALF_LIFE_S,
            verdict_confirmation_s=history.CONFIRM_S,
            video=filename,
            samples=sum(counts.values()),
            samples_by_state=dict(counts),
            sync=pair.sync,
            overlap_s=pair.common_end - pair.common_start,
            sources=[str(Path(p).resolve()) for p in paths],
            model=model_source,
            alerts=episodes,
        )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(folder, summary, episodes)
    return summary
