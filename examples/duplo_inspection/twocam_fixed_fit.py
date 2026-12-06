# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reproduce fixed-camera RGB circle fit. Requires numpy, scipy, opencv-python, ffmpeg.

Native input: LeRobot video shards, 1920x1080 RGB. Fit the convex silhouette
of the upper rim (r=.09 m, z=.0226 m) and flared lower ring (r=.078 m, z=0).
A robust loss suppresses image boundaries from occluding blocks/arm. Episode 0
frame 0 is used for fitting; 19 episode starts are held out. Global robot yaw
is unobservable: it is anchored to the current twocam_scene plate triangle.
Run with --source <extracted-dataset-root>; all evidence stays under --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

DEFAULT_SOURCE = Path("/tmp/cad4bf20-4cae-440b-bf9c-4e9f39db9d5c/cad4bf20-4cae-440b-bf9c-4e9f39db9d5c")
OUTPUT = Path(__file__).resolve().parents[2] / "artifacts/duplo_inspection/twocam/deployment_camera_fit/fixed"
CENTERS = np.array([[0.0, 0.0], [0.167, -0.076], [0.149, 0.103]])  # yellow orange green, relative yellow
OLD = [
    ((0.0425, 0.3255, 0.5294), (-0.99314, -0.09882, 0.06248), (0.11688, -0.85156, 0.51107), 43.3),
    ((0.248, 0.275, 0.111), (-0.85280, 0.52223, -0.00182), (-0.04530, -0.07049, 0.99648), 43.2),
]
# Loose image gates reject interior block silhouettes; contour includes the sidewall.
GATES = {
    "top": [(1061, 521, 210, 180, 535), (716, 344, 201, 158, 405), (669, 706, 239, 212, 745)],
    "side": [(1243, 790, 354, 110, 790), (507, 819, 388, 125, 818), (932, 1094, 669, 263, 960)],
}


def frame(source, stream, shard, index):
    p = source / f"videos/observation.images.{stream}/chunk-000/file-{shard:03}.mp4"
    raw = subprocess.check_output([
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        str(p),
        "-vf",
        f"select=eq(n\\,{index})",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-threads",
        "1",
        "-",
    ])
    return np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3).copy()


def initial(row):
    pos, right, up, fovy = row
    r = np.column_stack((right, up, np.cross(right, up)))
    return np.r_[pos, Rotation.from_matrix(r).as_rotvec(), 1080 / (2 * np.tan(np.deg2rad(fovy / 2)))]


def metrics(r):
    return {
        "rms_px": float(np.sqrt(np.mean(r * r))),
        "median_abs_px": float(np.median(abs(r))),
        "p95_abs_px": float(np.quantile(abs(r), 0.95)),
    }


def contour_full(im, stream):
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    masks = [
        (h >= 20) & (h <= 40) & (s > 90) & (v > 90),
        (h >= 2) & (h < 20) & (s > 150) & (v > 90),
        (h >= 60) & (h <= 95) & (s > 100) & (v > 50),
    ]
    result = []
    for mask, g in zip(masks, GATES[stream]):
        c = max(
            cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea
        ).reshape(-1, 2)
        cx, cy, rx, ry, _ = g
        rr = ((c[:, 0] - cx) / rx) ** 2 + ((c[:, 1] - cy) / ry) ** 2
        c = c[(rr > 0.65) & (rr < 1.7) & (c[:, 0] > 2) & (c[:, 0] < 1917) & (c[:, 1] < 1077)]
        result.append(c[::5].astype(float))
    return result


def polygons(p, centers=CENTERS):
    a = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    xy = np.c_[np.cos(a), np.sin(a)]
    rings = np.vstack([np.c_[xy * 0.09, np.full(len(a), 0.0226)], np.c_[xy * 0.078, np.zeros(len(a))]])
    R = Rotation.from_rotvec(p[3:6]).as_matrix()
    out = []
    for c in centers:
        cam = (rings + np.r_[c, 0] - p[:3]) @ R
        uv = np.c_[960 + p[6] * cam[:, 0] / -cam[:, 2], 540 - p[6] * cam[:, 1] / -cam[:, 2]]
        out.append(cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2))
    return out


def pdist(pts, poly):
    edge = np.roll(poly, -1, axis=0) - poly
    d = pts[:, None] - poly[None]
    cross = edge[None, :, 0] * d[:, :, 1] - edge[None, :, 1] * d[:, :, 0]
    return np.max(-cross / np.linalg.norm(edge, axis=1)[None], axis=1)


def resid(p, obs, centers=CENTERS):
    return np.concatenate([pdist(o, u) for o, u in zip(obs, polygons(p, centers))])


EPISODE_START_FRAMES = [
    [0, 107, 239, 361, 490],
    [0, 125, 274, 404, 535],
    [0, 140, 311, 415, 523],
    [0, 103, 240, 361, 436],
]


def episode_frames(source, stream, shard):
    p = source / f"videos/observation.images.{stream}/chunk-000/file-{shard:03}.mp4"
    expression = "+".join(f"eq(n\\,{i})" for i in EPISODE_START_FRAMES[shard])
    raw = subprocess.check_output([
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        str(p),
        "-vf",
        f"select={expression}",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-threads",
        "1",
        "-",
    ])
    return np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)


def stability(reference, current, stream):
    # Orange plate + cardboard: excludes the robot, yellow blocks and humans.
    sl = (slice(150, 480), slice(500, 920)) if stream == "top" else (slice(610, 835), slice(150, 850))
    a = cv2.cvtColor(reference[sl], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current[sl], cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(a, 100, 0.01, 12)
    nxt, ok, _err = cv2.calcOpticalFlowPyrLK(a, b, pts, None)
    delta = (nxt - pts).reshape(-1, 2)[ok.ravel() > 0]
    median = np.median(delta, axis=0)
    good = np.linalg.norm(delta - median, axis=1) < 2
    return {
        "median_feature_shift_px": np.median(delta[good], axis=0).tolist(),
        "tracked_static_features": int(sum(good)),
    }


def selected_observations(im, stream, p0):
    # Loose gate fixed from OLD optics, identical for old/new scoring; rejects
    # contour stretches where the arm or another plate occludes the plate.
    return [o[abs(pdist(o, u)) < 25] for o, u in zip(contour_full(im, stream), polygons(p0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--out", type=Path, default=OUTPUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "source": str(args.source),
        "native_size_wh": [1920, 1080],
        "principal_point_px": [960, 540],
        "plate_centers_relative_yellow_m": CENTERS.tolist(),
        "fit_method": "robust native RGB flared plate silhouette, train episode 0 frame 0; 19 held-out episode starts",
        "streams": {},
    }
    for i, stream in enumerate(["top", "side"]):
        im = frame(args.source, stream, 0, 0)
        p0 = initial(OLD[i])
        obs = selected_observations(im, stream, p0)
        fit = least_squares(
            resid,
            p0,
            args=(obs,),
            loss="soft_l1",
            f_scale=2,
            diff_step=1e-4,
            x_scale="jac",
            max_nfev=400,
            bounds=([-1, -1, 0.04, -10, -10, -10, 900], [1, 1, 1.5, 10, 10, 10, 1900]),
        )
        p = fit.x
        rot = Rotation.from_rotvec(p[3:6]).as_matrix()
        result = {
            "position_relative_yellow_m": p[:3].tolist(),
            "right": rot[:, 0].tolist(),
            "up": rot[:, 1].tolist(),
            "fovy_deg": float(np.rad2deg(2 * np.arctan(540 / p[6]))),
            "focal_px": float(p[6]),
            "parameters": p.tolist(),
            "train": metrics(resid(p, obs)),
            "old_train": metrics(resid(p0, obs)),
            "validation": [],
        }
        allnew = []
        allold = []
        for shard in range(4):
            frames = episode_frames(args.source, stream, shard)
            if len(frames) != 5:
                raise ValueError("Expected five episode starts per shard")
            for j, valim in enumerate(frames):
                valobs = selected_observations(valim, stream, p0)
                newr = resid(p, valobs)
                oldr = resid(p0, valobs)
                entry = {
                    "episode": shard * 5 + j,
                    "shard": shard,
                    "frame": EPISODE_START_FRAMES[shard][j],
                    "new": metrics(newr),
                    "old": metrics(oldr),
                    **stability(im, valim, stream),
                }
                result["validation"].append(entry)
                if entry["episode"] != 0:
                    allnew.extend(newr)
                    allold.extend(oldr)
                if j == 0:
                    overlay = valim.copy()
                    for u in polygons(p0):
                        cv2.polylines(overlay, [np.rint(u).astype(np.int32)], True, (190, 70, 220), 2, cv2.LINE_AA)
                    for u in polygons(p):
                        cv2.polylines(overlay, [np.rint(u).astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
                    for pts in valobs:
                        for x, y in pts.astype(int):
                            cv2.circle(overlay, (x, y), 2, (255, 255, 0), -1)
                    cv2.putText(
                        overlay,
                        "yellow=new silhouette; magenta=old; cyan=observed plate boundary",
                        (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )
                    cv2.imwrite(str(args.out / f"{stream}_proof_shard{shard}.jpg"), overlay)
        result["held_out_aggregate"] = {"new": metrics(np.array(allnew)), "old": metrics(np.array(allold))}
        result["max_static_feature_shift_px"] = float(
            max(np.linalg.norm(v["median_feature_shift_px"]) for v in result["validation"])
        )
        # Focal sensitivity: reoptimise pose with +/-5% focal length. This is not
        # a statistical confidence interval; it exposes the metric depth ambiguity.
        result["focal_sensitivity"] = []
        for factor in [0.95, 1.05]:
            focal = p[6] * factor
            ff = least_squares(
                lambda q, f=focal, points=obs: resid(np.r_[q, f], points),
                p[:6],
                loss="soft_l1",
                f_scale=2,
                diff_step=1e-4,
                x_scale="jac",
                max_nfev=100,
            )
            result["focal_sensitivity"].append({
                "focal_scale": factor,
                "position_m": ff.x[:3].tolist(),
                "median_abs_px": metrics(resid(np.r_[ff.x, focal], obs))["median_abs_px"],
            })
        report["streams"][stream] = result
        print(
            stream,
            json.dumps({
                k: result[k]
                for k in ["position_relative_yellow_m", "fovy_deg", "held_out_aggregate", "max_static_feature_shift_px"]
            }),
            flush=True,
        )
    report["limitations"] = [
        "Conditional on approximate existing plate triangle and rim dimensions; no survey of robot-base yaw or 3mm plate floor thickness.",
        "A common yaw/translation error of the robot and all plates is unobservable from plate contours.",
        "Pinhole centred principal point assumed; native lens distortion and IR/RGB baseline are unidentified.",
        "Silhouette scores include segmentation errors and some occlusion residuals; median is more stable than raw RMS.",
        "The rejected back-rim-only fit extrapolated the front green rim incorrectly; do not use its parameters.",
    ]
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
