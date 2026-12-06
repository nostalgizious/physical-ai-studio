"""Locate saturated DUPLO bricks and extract square, full-resolution inspection crops."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Candidate:
    box: tuple[int, int, int, int]
    hue: float
    area: float


def candidates(frame: np.ndarray) -> list[Candidate]:
    height, width = frame.shape[:2]
    scale = min(1.0, 850 / max(width, height))
    small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
    h, s, v = cv.split(hsv)
    groups = ((h <= 10) | (h >= 147), (h >= 11) & (h < 41), (h >= 41) & (h < 90), (h >= 90) & (h < 147))
    result = []
    for group in groups:
        mask = (255 * (group & (s >= 68) & (v >= 40))).astype(np.uint8)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, ht = cv.boundingRect(contour)
            area = cv.contourArea(contour)
            if min(w, ht) < 10 or min(w, ht) / max(w, ht) < 0.39 or area < 0.39 * w * ht:
                continue
            if w * ht > mask.size * 0.52 or min(x, y) == 0 or x+w >= mask.shape[1] or y+ht >= mask.shape[0]:
                continue
            pixels = h[y:y+ht, x:x+w][mask[y:y+ht, x:x+w] != 0]
            hue = float(np.angle(np.exp(pixels * (2j * np.pi / 180)).mean()) * 180 / (2*np.pi)) % 180
            box = tuple(round(i / scale) for i in (x, y, w, ht))
            result.append(Candidate(box, hue, area / scale**2))
    return sorted(result, key=lambda obj: obj.area, reverse=True)


def crop(frame: np.ndarray, obj: Candidate) -> np.ndarray:
    x, y, w, h = obj.box
    side = min(round(max(w, h) * 1.2), *frame.shape[:2])
    left = int(np.clip(x + w // 2 - side // 2, 0, frame.shape[1] - side))
    top = int(np.clip(y + h // 2 - side // 2, 0, frame.shape[0] - side))
    return frame[top:top+side, left:left+side]


def follow(previous: Candidate, options: list[Candidate]) -> Candidate | None:
    x, y, w, h = previous.box
    matches = []
    for option in options:
        a, b, c, d = option.box
        dist = np.hypot(a+c/2-x-w/2, b+d/2-y-h/2) / max(w,h)
        hue_dist = abs(previous.hue - option.hue)
        ratio = option.area / previous.area
        if dist < 0.70 and 0.5 < ratio < 2.0 and min(hue_dist, 180-hue_dist) < 17:
            matches.append(option)
    return matches[0] if len(matches) == 1 else None


def match_box(frame: np.ndarray, previous: Candidate, template: np.ndarray) -> Candidate | None:
    """Track a manually marked, textured face during a hold using a fixed appearance template."""
    x, y, w, h = previous.box
    pad = max(12, min(w, h)//2)
    left, top = max(0, x-pad), max(0, y-pad)
    region = frame[top:y+h+pad, left:x+w+pad]
    if region.shape[1] < w or region.shape[0] < h or template.std() < 6:
        return None
    sim = cv.matchTemplate(cv.cvtColor(region, cv.COLOR_BGR2GRAY), template, cv.TM_CCOEFF_NORMED)
    _, peak, _, (dx, dy) = cv.minMaxLoc(sim)
    if peak < 0.75:
        return None
    gap = max(4, min(w, h)//5)
    sim[max(0,dy-gap):dy+gap+1, max(0,dx-gap):dx+gap+1] = -1
    if sim.max() >= peak - 0.04:
        return None
    return Candidate((left+dx, top+dy, w, h), previous.hue, previous.area)
