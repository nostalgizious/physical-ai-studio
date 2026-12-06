"""Render aligned scene and per-brick evidence from a single inspection result."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .pipeline import Brick, Inspection


@dataclass
class Tile:
    caption: str
    pair: np.ndarray
    status: str


def evidence(frame: np.ndarray, brick: Brick, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    x, y, r, b = brick.box
    # Downsample only for display, after scoring the full-resolution crop.
    scale = min(1, 512 / max(r - x, b - y))
    size = (max(1, round((r - x) * scale)), max(1, round((b - y) * scale)))
    raw = cv.resize(frame[y:b, x:r], size, interpolation=cv.INTER_AREA)
    mask = cv.resize(brick.mask.astype(np.uint8), size, interpolation=cv.INTER_NEAREST) != 0
    raw[~mask] = (36, 31, 28)
    overlay = raw.copy()
    if brick.heat is not None:
        heat = cv.resize(brick.heat, size)
        strength = np.clip((heat - low) / max(high - low, 1e-6), 0, 1)
        colors = cv.applyColorMap(np.uint8(strength * 255), cv.COLORMAP_INFERNO)
        alpha = (strength * 0.70)[..., None]
        overlay[mask] = (raw * (1 - alpha) + colors * alpha)[mask].astype(np.uint8)
    return raw, overlay


def thumbnail(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min((width - 12) / image.shape[1], (height - 12) / image.shape[0])
    small = cv.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR,
    )
    thumb = np.full((height, width, 3), (36, 31, 28), np.uint8)
    y, x = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    thumb[y : y + small.shape[0], x : x + small.shape[1]] = small
    return thumb


def render(frame: np.ndarray, result: Inspection, low: float, high: float) -> tuple[np.ndarray, list[Tile]]:
    h, w = frame.shape[:2]
    scale = min(1, 960 / max(h, w))
    scene = cv.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA)
    tiles = []
    for index, brick in enumerate(result.bricks, 1):
        x, y, r, b = brick.box
        left, top = min(scene.shape[1] - 1, round(x * scale)), min(scene.shape[0] - 1, round(y * scale))
        right, bottom = (
            min(scene.shape[1], max(left + 1, round(r * scale))),
            min(scene.shape[0], max(top + 1, round(b * scale))),
        )
        raw, overlay = evidence(frame, brick, low, high)
        size = (right - left, bottom - top)
        mask = cv.resize(brick.mask.astype(np.uint8), size, interpolation=cv.INTER_NEAREST)
        area = scene[top:bottom, left:right]
        cv.copyTo(cv.resize(overlay, size), mask, area)
        color = {"Normal": (161, 215, 78), "Anomaly": (89, 86, 250)}.get(brick.status, (98, 192, 255))
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(area, contours, -1, color, 2, cv.LINE_AA)
        label = f"#{index}"
        ly = max(22, top - 3)
        cv.rectangle(scene, (left, ly - 20), (left + 16 + 10 * len(label), ly), color, -1)
        cv.putText(scene, label, (left + 4, ly - 5), cv.FONT_HERSHEY_SIMPLEX, 0.48, (28, 24, 20), 1, cv.LINE_AA)
        score = f"   ·   Score {brick.score:.1f}" if brick.score is not None else ""
        thumbs = [thumbnail(raw, 164, 134), thumbnail(overlay, 164, 134)]
        if brick.heat is None:
            thumbs[1][:] = (36, 31, 28)
            cv.putText(thumbs[1], "No score", (47, 69), cv.FONT_HERSHEY_SIMPLEX, 0.5, (201, 201, 201), 1, cv.LINE_AA)
        tiles.append(Tile(f"#{index}   {brick.status}{score}", np.hstack(thumbs), brick.status))
    return scene, tiles
