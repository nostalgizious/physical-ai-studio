# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare recorded and student-camera features on unpaired teleoperation/teacher rollouts."""

# Standalone audit of one labeled recording with lazy simulation imports.
# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, import-outside-top-level, docstring-missing-returns, too-many-locals]

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] -- native FFmpeg decoder
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw
from plate_vision import PlateCameras, augment, wrist_contour
from recorded_camera import pool_depth, resize_camera_packet

SERIALS = ("409522061795", "243722064948")
WRIST = "Innomaker_Innomaker-U20CAM-1080p-S1_SN0001"
# Hand outlines of the red target at a 256x192 preview resolution. Empty rows
# show the same pink plate after release. These annotations are audit-only.
WRIST_OUTLINES = {
    30: [(129, 46), (165, 40), (168, 78), (134, 83)],
    60: [(122, 49), (176, 43), (183, 99), (132, 107)],
    105: [(143, 83), (201, 93), (209, 108), (192, 159), (132, 153)],
    150: [(104, 69), (171, 65), (178, 80), (176, 139), (107, 145)],
    195: [(106, 68), (172, 64), (177, 78), (175, 140), (106, 145)],
    225: [(104, 88), (174, 86), (181, 100), (175, 160), (108, 164)],
    240: [(111, 66), (169, 63), (177, 77), (174, 124), (117, 129)],
    270: [],
    285: [],
    # Additional frames outlined after selecting the contour thresholds.
    45: [(125, 56), (165, 51), (173, 60), (174, 99), (132, 105)],
    75: [(102, 56), (161, 56), (168, 69), (162, 124), (103, 125), (99, 70)],
    90: [(146, 77), (202, 87), (210, 103), (191, 152), (136, 145)],
    120: [(106, 85), (172, 83), (180, 98), (176, 159), (110, 163), (104, 103)],
    165: [(105, 64), (172, 60), (179, 74), (176, 135), (108, 139), (103, 84)],
    180: [(106, 68), (171, 65), (179, 80), (175, 140), (107, 143), (103, 86)],
    210: [(106, 86), (176, 85), (183, 99), (176, 158), (108, 165), (103, 103)],
    255: [],
    300: [],
}


def selected_frames(path: Path, indices: np.ndarray | list[int], *, depth: bool = False) -> np.ndarray:
    """Seek by CSV frame index and decode native RGB24 or lossless little-endian Z16.

    Raises:
        FileNotFoundError: FFmpeg is unavailable.
        ValueError: The video and timestamps disagree on the requested frame indices.
    """
    indices = np.asarray(indices)
    unique = np.unique(indices)
    # Short parenthesized sums keep a dense frame request within FFmpeg's
    # expression nesting limit.
    terms = [f"eq(n\\,{i})" for i in unique]
    select = "+".join("(" + "+".join(terms[i:i + 24]) + ")" for i in range(0, len(terms), 24))
    pixfmt = "gray16le" if depth else "rgb24"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        msg = "Decoding the captured MP4 and FFV1 streams requires FFmpeg on PATH"
        raise FileNotFoundError(msg)
    raw = subprocess.check_output([  # ruff: ignore[subprocess-without-shell-equals-true] -- argv contains no shell input
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"select={select}",
        "-fps_mode",
        "vfr",
        "-threads",
        "1",
        "-pix_fmt",
        pixfmt,
        "-f",
        "rawvideo",
        "pipe:1",
    ])
    data = np.frombuffer(raw, dtype="<u2" if depth else np.uint8).reshape(
        (-1, 480, 640) if depth else (-1, 480, 640, 3),
    )
    if len(data) != len(unique):
        msg_0 = f"CSV/video frame count mismatch for {path.name}"
        raise ValueError(msg_0)
    return data[np.searchsorted(unique, indices)]


def read_recording(archive: Path, count: int) -> tuple[dict, dict, np.ndarray, dict]:
    """Resample all five streams at common host times and load the labeled wrist frames.

    Raises:
        ValueError: The supplied take differs from the hand-outlined wrist recording.
    """
    stems = [f"{s}_{kind}" for s in SERIALS for kind in ("color", "depth")] + [WRIST]
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory() as tmp:
        prefix = next(n for n in source.namelist() if n.endswith("/meta.json")).rsplit("/", 1)[0]
        if Path(prefix).name != "20261205_180609":
            msg = "The wrist outlines in this audit belong to recording 20261205_180609"
            raise ValueError(msg)
        meta = json.loads(source.read(f"{prefix}/meta.json"))
        clocks, paths = [], []
        for stem in stems:
            with source.open(f"{prefix}/{stem}.csv") as f:
                rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
            clocks.append(np.array([float(row["host_time_s"]) for row in rows]))
            path = Path(tmp) / (stem + (".mkv" if stem.endswith("_depth") else ".mp4"))
            with source.open(f"{prefix}/{path.name}") as f, path.open("wb") as target:
                shutil.copyfileobj(f, target)
            paths.append(path)
        # Skip device startup. The wrist MP4 header claims 30 fps but its
        # host clock is ~15 Hz. Matching video indices would compare different poses.
        times = np.linspace(max(t[0] for t in clocks) + 0.25, min(t[-1] for t in clocks) - 0.1, count)
        ids = [abs(times[:, None] - clock).argmin(axis=1) for clock in clocks]
        streams = [selected_frames(p, idx, depth=p.suffix == ".mkv") for p, idx in zip(paths, ids, strict=True)]
        wrist_labels = selected_frames(paths[-1], list(WRIST_OUTLINES))
    depth = np.stack(
        [
            z.astype(np.float32) * meta["realsense"][s]["depth_scale_m"]
            for z, s in zip(streams[1::2], SERIALS, strict=True)
        ],
        axis=1,
    )
    native = {"depth": depth, "depth_rgb": np.stack([streams[0], streams[2]], axis=1), "wrist_rgb": streams[4]}
    samples = resize_camera_packet(native)
    legacy_samples = resize_camera_packet(native, (64, 96), (64, 64))
    timing = {
        s: {
            "frames": len(t),
            "median_fps": float(1 / np.median(np.diff(t))),
            "max_selected_time_error_ms": float(np.max(abs(t[i] - times)) * 1000),
        }
        for s, t, i in zip(stems, clocks, ids, strict=True)
    }
    return samples, legacy_samples, wrist_labels, timing


def teacher_poses(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read saved states or roll out a frozen teacher on the native CPU backend."""
    if args.trajectories:
        with np.load(args.trajectories, allow_pickle=False) as data:
            return data["qpos"], data["valid_state"], data["colors"]
    import torch
    from plate_student import make_env, teacher_action, teacher_plate_layout

    args.physics = args.device = "cpu"
    with torch.inference_mode(), PlateCameras(args.scene) as rig, teacher_plate_layout(rig):
        env, teacher, _ = make_env(args, args.cases, "eval")
        env.reset_cases(torch.arange(args.cases), args.seed)
        poses, masks = [], []
        for _ in range(args.decisions):
            poses.append(env.physics.qpos.numpy().copy())
            masks.append((~env.finished).numpy().copy())
            env.step(teacher_action(teacher, env))
            if env.finished.all():
                break
    return np.stack(poses, axis=1), np.stack(masks, axis=1), np.array(env.layout_colors)


def projected_red_centers(rig: PlateCameras, poses: np.ndarray, colors: np.ndarray) -> list[np.ndarray | None]:
    """Audit-only centers for the simulated target, excluded from the actor packet."""
    import mujoco

    height, width = rig.wrist_size
    values = rig.calibration()["wrist_rgb"]
    fx, fy, cx, cy = values["intrinsics_fx_fy_cx_cy"]
    wrist_id = rig.model.camera("wrist_rgb").id
    centers = []
    for pose, inventory in zip(poses, colors, strict=True):
        rig.data.qpos[:] = pose
        mujoco.mj_kinematics(rig.model, rig.data)
        mujoco.mj_camlight(rig.model, rig.data)
        xyz = (pose[6:9] - rig.data.cam_xpos[wrist_id]) @ rig.data.cam_xmat[wrist_id].reshape(3, 3)
        center = None
        if inventory[0] == "red" and xyz[2] < -0.01:
            x, y = cx - fx * xyz[0] / xyz[2], cy + fy * xyz[1] / xyz[2]
            if 0 <= x < width and 0 <= y < height:
                center = np.array([x, y])
        centers.append(center)
    return centers


def capture_samples(args: argparse.Namespace) -> tuple[dict, dict, tuple[list, list]]:
    """Render the same held-out states using previous and calibrated optics."""
    qpos, valid, colors = teacher_poses(args)
    # Identical poses, appearances and case selection in both simulator passes.
    cases, steps = [], []
    for i in range(min(len(qpos), args.cases)):
        ids = np.flatnonzero(valid[i])
        if len(ids):
            sampled = ids[np.linspace(0, len(ids) - 1, min(len(ids), max(1, args.frames // args.cases))).astype(int)]
            steps.extend(sampled)
            cases.extend([i] * len(sampled))
    with PlateCameras(args.scene) as legacy:
        old = legacy.capture(qpos[cases, steps], colors[cases])
        old_centers = projected_red_centers(legacy, qpos[cases, steps], colors[cases])
    with PlateCameras(args.scene, recorded=True) as simulated:
        clean = simulated.capture(qpos[cases, steps], colors[cases])
        new_centers = projected_red_centers(simulated, qpos[cases, steps], colors[cases])
        packets = [
            augment({k: v[i] for k, v in clean.items()}, "recorded", args.seed + case, step)
            for i, (case, step) in enumerate(zip(cases, steps, strict=True))
        ]
    return old, {k: np.stack([p[k] for p in packets]) for k in clean}, (old_centers, new_centers)


def measure(packet: dict[str, np.ndarray], *, recorded: bool) -> tuple[np.ndarray, dict]:
    """Summarize the student's range/coverage maps plus RGB brightness and edge strength."""
    maps = np.stack([pool_depth(d, valid_only=recorded) for d in packet["depth"]])
    # Image contrast and gradients depend on scene content; these are secondary
    # checks. Validity and range are exactly the two maps used by the GRU.
    rgb = [*np.moveaxis(packet["depth_rgb"], 1, 0), packet["wrist_rgb"]]
    gray = [im.astype("f") @ np.array([0.299, 0.587, 0.114], dtype="f") for im in rgb]
    valid = (packet["depth"] > 0.025) & (packet["depth"] < 1.2)
    transitions = np.diff(valid, axis=2).mean(axis=(0, 2, 3))
    return maps.mean(axis=0), {
        "validity_vertical_transition_low_high": transitions.round(4).tolist(),
        "valid_fraction_low_high": maps[:, :, 1].mean(axis=(0, 2, 3)).round(4).tolist(),
        "luma_mean_low_high_wrist": [round(float(a.mean()), 2) for a in gray],
        "luma_gradient_rms_low_high_wrist": [round(float(np.sqrt(np.mean(np.diff(a, axis=1) ** 2))), 2) for a in gray],
    }


def check_wrist(images: np.ndarray, outlines: Sequence[list[tuple[int, int]]]) -> dict:
    """Score cued red contours against outlines and count false positives after release."""
    reports = {}
    for recorded in (False, True):
        iou, false_alarm = [], []
        for image, polygon in zip(images, outlines, strict=True):
            # Same physical field of view, resampling and jaw-independent cue.
            rgb = np.asarray(Image.fromarray(image).resize((64, 48), Image.Resampling.BOX))
            outline = Image.new("1", (256, 192))
            if polygon:
                ImageDraw.Draw(outline).polygon(polygon, fill=1)
            target = np.asarray(outline.resize((64, 48), Image.Resampling.NEAREST))
            center = np.mean(polygon, axis=0) / 4 if polygon else np.array([32, 26])
            mask, _ = wrist_contour(rgb, "red", center, radius=20, recorded=recorded)
            if polygon:
                iou.append(float((mask & target).sum() / (mask | target).sum()))
            else:
                false_alarm.append(int(mask.sum()))
        reports["recorded" if recorded else "legacy"] = {
            "target_iou": np.round(iou, 3).tolist(),
            "median_target_iou": round(float(np.median(iou)), 3),
            "absent_mask_pixels": false_alarm,
        }
    return reports


def contact_sheet(packets: list[tuple[str, dict, int]], output: Path) -> None:
    """Save all five channels at the policy input resolution on one comparison sheet."""
    cell = (192, 144)
    canvas = Image.new("RGB", (5 * cell[0], 3 * (cell[1] + 22) + 24), "white")
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(("Low RGB", "Low metric depth", "High RGB", "High metric depth", "Wrist RGB")):
        draw.text((i * 192 + 4, 5), name, fill="black")
    for row, (name, packet, idx) in enumerate(packets):
        y = 24 + row * (cell[1] + 22)
        draw.text((4, y), name, fill="black")
        images = []
        for color, z in zip(packet["depth_rgb"][idx], packet["depth"][idx], strict=True):
            valid = np.isfinite(z) & (z > 0.025) & (z < 1.2)
            gray = np.where(valid, np.clip(1 - z / 1.2, 0, 1) * 255, 0).astype(np.uint8)
            images.extend([color, gray])
        for col, img in enumerate([*images, packet["wrist_rgb"][idx]]):
            tile = Image.fromarray(img)
            scale = min(cell[0] / tile.width, cell[1] / tile.height)
            tile = tile.resize((int(tile.width * scale), int(tile.height * scale)), Image.Resampling.NEAREST)
            canvas.paste(tile, (cell[0] * col + (cell[0] - tile.width) // 2, y + 18))
    canvas.save(output)


def main() -> None:
    """Write the reproducible, unpaired camera audit and comparison image."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trajectories", type=Path)
    source.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--rig-v2", action="store_true")
    parser.add_argument("--seed", type=int, default=9327)
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--decisions", type=int, default=150)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.cases, args.decisions, args.frames) < 1 or (args.teacher_checkpoint and not args.references):
        parser.error("Use positive counts and provide --references when rolling out a teacher")
    real, legacy_real, labels, timing = read_recording(args.archive, args.frames)
    old, new, centers = capture_samples(args)
    report = {
        "inputs": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "recording_timestamps": timing,
        "sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.archive, args.scene, args.teacher_checkpoint or args.trajectories)
        },
        "wrist_red_manual_outlines": {},
    }
    outlines = list(WRIST_OUTLINES.values())
    for name, group in (("development", slice(0, 9)), ("additional_frames", slice(9, None))):
        report["wrist_red_manual_outlines"][name] = check_wrist(labels[group], outlines[group])
    real_views = [np.asarray(Image.fromarray(frame).resize((64, 48), Image.Resampling.BOX)) for frame in labels]
    real_cues = [np.mean(polygon, axis=0) / 4 if polygon else None for polygon in outlines]
    for name, sim, recorded in (("legacy", old, False), ("recorded", new, True)):
        ref, measurements = measure(real if recorded else legacy_real, recorded=recorded)
        candidate, sim_measurements = measure(sim, recorded=recorded)
        appearances = {}
        for domain, frames, cues in (
            ("real", real_views, real_cues),
            ("sim", sim["wrist_rgb"], centers[int(recorded)]),
        ):
            features = [
                wrist_contour(img, "red", cue, radius=20, recorded=recorded)[1]
                for img, cue in zip(frames, cues, strict=True)
                if cue is not None
            ]
            detected = [f[[11, 13, 14]] for f in features if f[0] > 0]
            appearances[domain] = {
                "detections": len(detected),
                "cued_frames": len(features),
                "median_red_chroma_brightness_edge_support": np.median(detected, axis=0).astype(float).round(3).tolist()
                if detected
                else None,
            }
        report[name] = {
            "real": measurements,
            "sim": sim_measurements,
            "red_contour": appearances,
            "mean_cell_error_low_high_range_coverage": abs(candidate - ref).mean(axis=(2, 3)).round(4).tolist(),
            "teacher_poses": len(sim["depth"]),
        }
    ref, _ = measure(real, recorded=False)
    no_pool_change, _ = measure(new, recorded=False)
    report["calibrated_pixels_with_legacy_pooling_range_error_low_high"] = (
        abs(ref - no_pool_change)[:, 0].mean(axis=(1, 2)).round(4).tolist()
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "alignment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    contact_sheet(
        [
            ("Real teleoperation", real, len(real["depth"]) // 3),
            ("Teacher rollout, previous cameras", old, len(old["depth"]) // 2),
            ("Same teacher pose, recorded cameras", new, len(new["depth"]) // 2),
        ],
        args.output / "comparison.png",
    )


if __name__ == "__main__":
    main()
