# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Render one successful and one failed plate rollout from archived physical states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from plate_audit import metrics as audit_metrics, sustained
from plate_scene import set_appearance
from plate_wandb import track


WIDTH, HEIGHT = 448, 336
CANVAS = (2 * WIDTH, HEIGHT + 120)
FPS = 25
SPEED = 2
PAPER, MUTED, BACKGROUND = "#fafbfc", "#c2cdd8", "#18212c"


def select(trials):
    wins = [i for i, row in enumerate(trials) if row["physical_inspection"]]
    losses = [i for i, row in enumerate(trials) if not row["physical_inspection"]]

    # Select an observable clearance when available. For a contrasting failure,
    # prefer a genuine lift that subsequently lost retention before handoff.
    def success(i):
        r = trials[i]
        return r["clearance_then_pick"], not r["distractor_centers_outside_rim"], r["target_slot_color"] != "red"

    def failure(i):
        r = trials[i]
        return (
            r["target_lift"] and not r["handoff"]["continuous_airborne_pinch"],
            r["clearance_then_pick"],
            0 < len(r["shots"]) < 6,
            not r["wrong_grasp_slots"],
            r["target_slot_color"] != "red",
            len(r["shots"]),
        )

    return {
        name: max(indices, key=rank)
        for name, indices, rank in (("success", wins, success), ("failure", losses, failure))
        if indices
    }


def target_marker(scene, point):
    """Project the offline target position into the diagnostic overview."""
    left, right = scene.camera
    center = (left.pos + right.pos) / 2
    view = left.forward / np.linalg.norm(left.forward)
    horizontal = np.cross(view, left.up)
    horizontal /= np.linalg.norm(horizontal)
    up = np.cross(horizontal, view)
    offset = point - center
    z = float(offset @ view)
    focal = HEIGHT * left.frustum_near / (left.frustum_top - left.frustum_bottom)
    return round(WIDTH / 2 + focal * (offset @ horizontal) / z), round(HEIGHT / 2 - focal * (offset @ up) / z)


def render(model, renderer, options, overview, arrays, index, audit, update, kind, output):
    valid = arrays["valid_state"][index]
    times = arrays["time_s"][index, valid]
    states = arrays["qpos"][index, valid]
    contact = arrays["contacts"][index, valid]
    colors = arrays["colors"][index]
    set_appearance(model, colors)
    data = mujoco.MjData(model)
    airborne = contact[:, :2].all(-1) & ~contact[:, 2] & (states[:, 8] > 0.055)
    lift_starts = [float(times[g[0]]) for g in sustained(times, airborne)]
    regrasp_times = [
        next(t for t in lift_starts if t > end)
        for _, end in audit["supported_regrasps"]
        if any(t > end for t in lift_starts)
    ]
    font = ImageFont.load_default(size=17)
    strong = ImageFont.load_default(size=21)
    small = ImageFont.load_default(size=15)
    target = str(colors[0]).replace("_", " ")
    case = int(arrays["case_ids"][index])
    title = "Successful inspection" if audit["physical_inspection"] else "Failed inspection"
    label = "MuJoCo reference" if update is None else f"PPO {update}"
    name = f"{kind}-case-{case}.mp4"
    path = output / name
    writer = imageio_ffmpeg.write_frames(
        str(path),
        CANVAS,
        fps=FPS,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=["-crf", "19", "-movflags", "+faststart"],
    )
    writer.send(None)
    sample = np.arange(times[0], times[-1], SPEED / FPS)
    indices = np.searchsorted(times, sample + 1e-5, side="right").clip(1, len(times)) - 1
    indices = np.append(indices, len(times) - 1)
    snapshots = {}
    try:
        for frame_no, i in enumerate(indices):
            t = float(times[i])
            data.qpos[:] = states[i]
            mujoco.mj_forward(model, data)
            frame = Image.new("RGB", CANVAS, BACKGROUND)
            draw = ImageDraw.Draw(frame)
            draw.text((13, 6), title, font=strong, fill=PAPER)
            draw.text(
                (CANVAS[0] - 12, 9),
                f"{label}   |   Case {case}   |   {SPEED}× speed",
                font=font,
                fill=MUTED,
                anchor="rt",
            )
            draw.text((13, 39), "Plate and gripper", font=small, fill=MUTED)
            draw.text((WIDTH + 13, 39), "Right-side inspection camera", font=small, fill=MUTED)
            renderer.update_scene(data, camera=overview, scene_option=options)
            frame.paste(Image.fromarray(renderer.render()), (0, 60))
            if t < 2.0:
                x, y = target_marker(renderer.scene, states[i, 6:9])
                y += 60
                for r, color, width in [(24, "#202733", 5), (24, "#73f8ec", 2)]:
                    draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=width)
            renderer.update_scene(data, camera="inspection", scene_option=options)
            frame.paste(Image.fromarray(renderer.render()), (WIDTH, 60))
            faces = sum(shot["time_s"] <= t + 1e-5 for shot in audit["shots"].values())
            regrasps = sum(regrasp <= t + 1e-5 for regrasp in regrasp_times)
            grip = (
                "Held in both jaws"
                if airborne[i]
                else "Supported on plate or table"
                if contact[i, 2]
                else "Jaw contact"
                if contact[i, :2].any()
                else "No loaded contact"
            )
            if frame_no == len(indices) - 1:
                grip = "Stable final hover" if audit["stable_oriented_hover"] else "Final hover failed"
            footer = 60 + HEIGHT
            draw.text(
                (13, footer + 4), f"{t:04.1f} s     {target.capitalize()} target     {grip}", font=font, fill=PAPER
            )
            draw.text(
                (13, footer + 29),
                f"Scored faces  {faces}/6       Supported regrasps  {regrasps}",
                font=small,
                fill=MUTED,
            )
            clear = [c for c in audit["measured_clearances"] if c["time_s"] <= t + 1e-5]
            if clear:
                draw.text(
                    (CANVAS[0] - 12, footer + 29),
                    f"Blocker cleared at {clear[0]['time_s']:.1f} s",
                    font=small,
                    fill="#91dcd1",
                    anchor="rt",
                )
            pixels = np.asarray(frame)
            writer.send(pixels)
            if frame_no in (0, len(indices) // 2, len(indices) - 1):
                snapshots[frame_no] = frame.copy()
        for _ in range(FPS):
            writer.send(pixels)
    finally:
        writer.close()
    return {
        "file": name,
        "source_row": index,
        "case_id": case,
        "clip_id": str(arrays["clip_ids"][index]),
        "target_color": str(colors[0]),
        "layout_seed": int(arrays["layout_seed"][index]),
        "recorded_seconds": float(times[-1]),
        "target_lift": audit["target_lift"],
        "scored_faces": sorted(audit["shots"]),
        "supported_regrasps": len(audit["supported_regrasps"]),
        "held_through_handoff": audit["handoff"]["continuous_airborne_pinch"],
        "stable_final_hover": audit["stable_oriented_hover"],
        "physical_inspection": audit["physical_inspection"],
        "clearances": audit["measured_clearances"],
        "wrong_grasp_slots": audit["wrong_grasp_slots"],
        "final_support_contact": bool(contact[-1, 2]),
        "final_target_height_m": float(states[-1, 8]),
        "initial_height_error_mm": audit["start_dz_mm"],
        "missing_faces": audit["missing_faces"],
    }, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("scene", "rollouts", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audit", type=Path)
    source.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="disabled")
    args = parser.parse_args()
    if args.reference_manifest:
        manifest = json.loads(args.reference_manifest.read_text())
        clips = manifest["clips"]
        trials = [clip["audit"] for clip in clips]
        scored = {"trials": trials, "summary": audit_metrics(trials)}
        evaluation = {"training_update": None, "physics_backend": "native MuJoCo", "seed": manifest["seed"]}
        cases = {}
        for family in ("upright", "side_pos_x"):
            eligible = [i for i, clip in enumerate(clips) if clip["source_family"] == family]
            if eligible:
                cases[family] = max(
                    eligible, key=lambda i: (trials[i]["clearance_then_pick"], trials[i]["target_slot_color"] != "red")
                )
    else:
        evaluation = json.loads((args.rollouts.parent / "evaluation.json").read_text())
        scored = json.loads(args.audit.read_text())[args.rollouts.stem]
        cases = select(scored["trials"])
    update = evaluation["training_update"]
    args.output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    options = mujoco.MjvOption()
    options.geomgroup[3:] = False
    options.sitegroup[:] = False
    overview = mujoco.MjvCamera()
    overview.lookat[:] = (0.222, 0, 0.055)
    overview.distance, overview.azimuth, overview.elevation = 0.31, 135, -52
    summary = {
        "update": update,
        "controller": args.rollouts.stem,
        "source": str(args.rollouts),
        "physics": evaluation["physics_backend"],
        "seed": evaluation["seed"],
        "batch": scored["summary"],
        "cases": {},
    }
    sheet = Image.new("RGB", (3 * 448, len(cases) * 228), BACKGROUND)
    with np.load(args.rollouts, allow_pickle=False) as archive, mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        keys = ("time_s", "qpos", "contacts", "colors", "clip_ids", "layout_seed", "valid_state")
        arrays = {key: archive[key] for key in keys}
        arrays["case_ids"] = archive["case_ids"] if "case_ids" in archive else arrays["clip_ids"]
        for y, (kind, i) in enumerate(cases.items()):
            info, frames = render(
                model, renderer, options, overview, arrays, i, scored["trials"][i], update, kind, args.output
            )
            summary["cases"][kind] = info
            for x, still in enumerate(frames.values()):
                sheet.paste(still.resize((448, 228), Image.Resampling.LANCZOS), (448 * x, 228 * y))
    sheet.save(args.output / "preview.jpg", quality=90)
    (args.output / "videos.json").write_text(json.dumps(summary, indent=2) + "\n")
    with track(
        args.output,
        f"teacher-{update}-{args.rollouts.stem}-videos" if update is not None else "certified-clutter-reference-videos",
        {"update": update, "seed": summary["seed"], "controller": summary["controller"]},
        stage="videos",
        mode=args.wandb,
    ) as metrics:
        metrics.log(scored["summary"], step=0)
        if metrics.run is not None:
            import wandb

            media = {
                kind: wandb.Video(
                    str(args.output / info["file"]),
                    format="mp4",
                    caption=f"Case {info['case_id']} · {info['target_color']} · "
                    f"{len(info['scored_faces'])}/6 faces · {SPEED}× playback",
                )
                for kind, info in summary["cases"].items()
            }
            metrics.run.log(media, step=1)


if __name__ == "__main__":
    main()
