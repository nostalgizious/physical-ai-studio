# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Camera images and viewing geometry at the rig's inspection holds.

Runs the rig-v2 PPO teacher on held-out reference clips (GPU, mjlab), takes the
physical state at the middle of every ``view_*`` hold (or every decision of it),
and renders the December 6 Studio views with CPU MuJoCo, at 640×360 by default.

* ``cam_low`` / ``cam_high``: the fitted Studio side/top colour views
* ``wrist_rgb``: the photographed side-mounted wrist camera

Per image it writes the full frame, a crop around the target brick (segmentation
bounding box plus margin, native pixels) and its mask. ``views.jsonl`` records the
brick pose, the camera's viewing direction in the brick frame (azimuth/elevation),
distance, and per face ``FaceVisibility`` numbers: the angle between the face
normal and the camera ray, the visible fraction and pixels, and whether the face
passes the planner's inspection criteria. ``summary.json`` aggregates them per
hold and camera; ``contact_sheet.png`` shows the first cases.

    cd physical-ai-studio
    PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl <mjlab python> \\
      examples/duplo_inspection/twocam_inspection_views.py --cases 24 \\
      --output artifacts/duplo_inspection/twocam/inspection_views
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RIG = ROOT / "artifacts/duplo_inspection/twocam"
CAMERAS = ("cam_high", "cam_low", "wrist_rgb")


@torch.inference_mode()
def teacher_states(args) -> tuple[list[dict], list[str]]:
    """Run the teacher on held-out clips; return the selected hold states."""
    import twocam_rig_plate
    from twocam_distill import sha256

    team = twocam_rig_plate.patched_plate_scene()
    from mjlab.tasks.duplo_grasp import plate_env
    from mjlab.tasks.duplo_grasp.multiview import MultiViewReferences
    from mjlab.tasks.duplo_grasp.plate_env import PlateCfg
    from mjlab.tasks.duplo_grasp.plate_physics import PlatePhysics
    from mjlab.tasks.duplo_grasp.plate_run import load_checkpoint, load_plate_actor, make_ppo, teacher_action

    plate_env.PLATE_CENTER, plate_env.PLATE_RADIUS = team.PLATE_CENTER, team.PLATE_RADIUS
    saved = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=True)
    cfg = PlateCfg(**saved["env_cfg"])
    saved = load_checkpoint(args.teacher_checkpoint, cfg, sha256(args.references))
    refs = MultiViewReferences(args.references, args.split, args.device)
    physics = PlatePhysics(args.scene, args.cases, args.device)
    env = twocam_rig_plate.make_rig_env()(physics, refs, args.seed, evaluation=True, cfg=replace(cfg))
    ppo = make_ppo(env, 1)
    load_plate_actor(ppo, saved)
    env.reset_cases(torch.arange(args.case_offset, args.case_offset + args.cases, device=args.device), args.seed)
    obs = env.get_observations()
    qpos, frames = [physics.qpos.cpu().numpy().copy()], [env.frame.cpu().numpy().copy()]
    held = [env.contacts[:, :2].all(-1).cpu().numpy().copy()]
    for _ in range(int(env.max_episode_length)):
        obs, _, _, _ = env.step(teacher_action(ppo, env, obs))
        qpos.append(physics.qpos.cpu().numpy().copy())
        frames.append(env.frame.cpu().numpy().copy())
        held.append(env.contacts[:, :2].all(-1).cpu().numpy().copy())
        if bool(env.finished.all()):
            break
    qpos, frames, held = np.stack(qpos, 1), np.stack(frames, 1), np.stack(held, 1)
    clip = env.clip.cpu().numpy()
    phase_ids = refs.phase.cpu().numpy()
    names = list(refs.phase_names)
    states = []
    for case in range(args.cases):
        phases = np.array([names[i] for i in phase_ids[clip[case], frames[case]]])
        for name in sorted({p for p in phases if p.startswith("view_")}):
            steps = np.flatnonzero(phases == name)
            # Decisions inside one contiguous hold; the frame index stays in the hold while it lasts.
            chosen = steps if args.every_decision else steps[[len(steps) // 2]]
            for step in chosen:
                states.append({"case": int(args.case_offset + case), "clip": str(refs.clip_ids[clip[case]])
                               if hasattr(refs, "clip_ids") else str(clip[case]), "hold": name, "decision": int(step),
                               "time_s": round(0.08 * int(step), 2), "held_bilateral": bool(held[case, step]),
                               "qpos": qpos[case, step]})
    return states, names


def camera_model(scene: Path) -> mujoco.MjModel:
    from twocam_camera_rig import native_camera_model

    return native_camera_model(scene)


def view_geometry(model, data, camera_id: int, brick_id: int) -> dict:
    """Camera position seen from the brick: distance, azimuth/elevation in the brick frame."""
    rotation = data.xmat[brick_id].reshape(3, 3)
    to_camera = data.cam_xpos[camera_id] - data.xpos[brick_id]
    distance = float(np.linalg.norm(to_camera))
    local = rotation.T @ (to_camera / distance)
    world_dir = to_camera / distance
    return {
        "distance_m": round(distance, 4),
        "view_dir_brick_frame": [round(float(v), 4) for v in local],
        "azimuth_brick_deg": round(float(np.degrees(np.arctan2(local[1], local[0]))), 1),
        "elevation_brick_deg": round(float(np.degrees(np.arcsin(np.clip(local[2], -1, 1)))), 1),
        "camera_elevation_world_deg": round(float(np.degrees(np.arcsin(np.clip(world_dir[2], -1, 1)))), 1),
        "studs_up_tilt_deg": round(float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1)))), 1),
    }


def render_states(args, states: list[dict]) -> list[dict]:
    from face_visibility import FaceVisibility

    model = camera_model(args.scene)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, args.height, args.width)
    brick_id = model.body("duplo_brick").id
    brick_geoms = np.flatnonzero(model.geom_bodyid == brick_id)
    visibility = {c: FaceVisibility(model, c, width=args.width, height=args.height,
                                    min_visible_pixels=args.min_visible_pixels) for c in CAMERAS}
    out = args.output / "images"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for state in states:
        data.qpos[:] = state["qpos"]
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        stem = f"case{state['case']:03d}_{state['hold']}_d{state['decision']:03d}"
        for camera in CAMERAS:
            cid = model.camera(camera).id
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=camera)
            seg = renderer.render()[..., 0]
            renderer.disable_segmentation_rendering()
            mask = np.isin(seg, brick_geoms)
            row = {k: v for k, v in state.items() if k != "qpos"}
            row.update(camera=camera, image=f"images/{stem}_{camera}.png", brick_pixels=int(mask.sum()))
            Image.fromarray(rgb).save(args.output / row["image"])
            if mask.any():
                ys, xs = np.nonzero(mask)
                pad = max(8, int(0.15 * max(np.ptp(ys), np.ptp(xs))))
                box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(args.width, xs.max() + pad + 1),
                       min(args.height, ys.max() + pad + 1))
                row["crop_box_xyxy"] = [int(v) for v in box]
                row["crop"] = f"images/{stem}_{camera}_crop.png"
                row["crop_mask"] = f"images/{stem}_{camera}_mask.png"
                Image.fromarray(rgb[box[1]:box[3], box[0]:box[2]]).save(args.output / row["crop"])
                Image.fromarray((mask[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8)).save(
                    args.output / row["crop_mask"])
            row.update(view_geometry(model, data, cid, brick_id))
            faces = {}
            for face, m in visibility[camera].measure(data).items():
                faces[face] = {"angle_deg": round(float(np.degrees(np.arccos(np.clip(m.normal_dot, -1, 1)))), 1),
                               "visible_fraction": round(m.visible_fraction, 3),
                               "visible_pixels": round(m.visible_pixels, 1), "passed": bool(m.passed)}
            row["faces"] = faces
            row["faces_passed"] = [f for f, v in faces.items() if v["passed"]]
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["hold"], row["camera"])].append(row)
    summary = {}
    for (hold, camera), items in sorted(groups.items()):
        passed = defaultdict(int)
        angles = defaultdict(list)
        for row in items:
            for face, v in row["faces"].items():
                if v["visible_pixels"] > 0:
                    angles[face].append(v["angle_deg"])
                passed[face] += v["passed"]
        crops = [r["crop_box_xyxy"] for r in items if "crop_box_xyxy" in r]
        summary[f"{hold}/{camera}"] = {
            "images": len(items),
            "brick_visible": sum(r["brick_pixels"] > 0 for r in items),
            "faces_passed_count": dict(passed),
            "face_angle_deg_median": {f: round(float(np.median(a)), 1) for f, a in angles.items()},
            "distance_m_median": round(float(np.median([r["distance_m"] for r in items])), 3),
            "azimuth_brick_deg_range": [min(r["azimuth_brick_deg"] for r in items),
                                        max(r["azimuth_brick_deg"] for r in items)],
            "elevation_brick_deg_range": [min(r["elevation_brick_deg"] for r in items),
                                          max(r["elevation_brick_deg"] for r in items)],
            "brick_pixels_median": int(np.median([r["brick_pixels"] for r in items])),
            "crop_size_px_median": [int(np.median([c[2] - c[0] for c in crops])),
                                    int(np.median([c[3] - c[1] for c in crops]))] if crops else None,
        }
    return summary


def contact_sheet(args, rows: list[dict], holds: list[str], cases: list[int]) -> None:
    """Per case: one row per hold with the three full frames and the two D415 crops."""
    tile_w, tile_h, crop = 320, 240, 160
    by_key = {(r["case"], r["hold"], r["camera"]): r for r in rows}
    width = 3 * tile_w + 2 * crop + 6 * 4 + 220
    height = len(cases) * len(holds) * (tile_h + 4) + 4
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    y = 4
    for case in cases:
        for hold in holds:
            draw.text((4, y + 4), f"case {case}\n{hold}", fill="black")
            x = 220
            for camera in CAMERAS:
                row = by_key.get((case, hold, camera))
                if row:
                    sheet.paste(Image.open(args.output / row["image"]).resize((tile_w, tile_h)), (x, y))
                    draw.text((x + 4, y + 4), f"{camera} {','.join(row['faces_passed']) or '-'}", fill="yellow")
                x += tile_w + 4
            for camera in ("cam_high", "cam_low"):
                row = by_key.get((case, hold, camera))
                if row and "crop" in row:
                    image = Image.open(args.output / row["crop"])
                    image.thumbnail((crop, tile_h))
                    sheet.paste(image, (x, y))
                x += crop + 4
            y += tile_h + 4
    sheet.save(args.output / "contact_sheet.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, default=RIG / "plate_scene.xml")
    parser.add_argument("--references", type=Path, default=RIG / "bank/references.npz")
    parser.add_argument("--teacher-checkpoint", type=Path, default=RIG / "bank_teacher_v2_long/plate_checkpoint_000775.pt")
    parser.add_argument("--output", type=Path, default=RIG / "inspection_views")
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--case-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--min-visible-pixels", type=float, default=250.0,
                        help="Face pass threshold at this resolution (planner: 1000 px at 1920x1080)")
    parser.add_argument("--every-decision", action="store_true", help="All 80 ms decisions of each hold, not only the middle")
    parser.add_argument("--sheet-cases", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    states, _ = teacher_states(args)
    rows = render_states(args, states)
    with (args.output / "views.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    holds = sorted({r["hold"] for r in rows}, key=lambda h: min(r["decision"] for r in rows if r["hold"] == h))
    contact_sheet(args, rows, holds, sorted({r["case"] for r in rows})[: args.sheet_cases])
    print(f"{len(states)} hold states, {len(rows)} images -> {args.output}")


if __name__ == "__main__":
    main()
