"""Render the audited final direct vision-student pickup from saved MuJoCo states."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STUDIO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(STUDIO / "examples/duplo_inspection"))
from plate_scene import set_appearance  # noqa: E402


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--still-only", action="store_true")
    args = parser.parse_args()
    source = STUDIO / "artifacts/duplo_inspection/plate/final-direct-reflection"
    scene = STUDIO / "artifacts/duplo_inspection/plate/scene.xml"
    checkpoint = STUDIO / "artifacts/duplo_inspection/plate/student-visual-feedback/student.pt"
    archive = source / "rollouts.npz"
    audit_file = source / "plate_audit.json"
    evaluation_file = source / "evaluation.json"
    output = Path(__file__).resolve().parent
    trial = 3
    start_s, end_s = 1.60, 7.52
    fps, speed = 12.5, 1
    with np.load(archive, allow_pickle=False) as stored:
        times = stored["time_s"][trial].copy()
        states = stored["qpos"][trial].copy()
        contacts = stored["contacts"][trial].copy()
        colors = stored["colors"][trial].copy()
        case = int(stored["trial_ids"][trial])
        layout = int(stored["layout_seed"][trial])
        placement = str(stored["clip_ids"][trial])
    evaluation = json.loads(evaluation_file.read_text())
    audit = json.loads(audit_file.read_text())["rollouts"]["trials"][trial]
    assert case == 3 and evaluation["cases"][trial]["case_id"] == case
    assert layout == audit["layout_seed"] and audit["target_lift"] and not audit["physical_inspection"]
    held = contacts[:, :2].all(axis=1) & ~contacts[:, 2] & (states[:, 8] > .055)
    first = int(np.searchsorted(times, 4.88))
    last = int(np.searchsorted(times, 7.68))
    assert held[first:last + 1].all() and held[np.searchsorted(times, end_s)]
    assert str(colors[0]) == "baby_blue"

    model = mujoco.MjModel.from_xml_path(str(scene))
    set_appearance(model, colors)
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.geomgroup[3:] = False
    option.sitegroup[:] = False
    top = mujoco.MjvCamera()
    top.lookat[:] = (.225, 0, .025)
    top.distance, top.azimuth, top.elevation = .36, 90, -78
    w, h = 1280, 720
    dark, white, muted, accent = "#151d26", "#f7fafc", "#b8c8d7", "#ffd44d"
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=16)
    title = ImageFont.load_default(size=30)
    frames = np.arange(start_s, end_s + 1e-6, speed / fps)
    indices = np.searchsorted(times, frames + 1e-6, side="right") - 1
    indices = np.clip(indices, 0, len(times) - 1)
    video = output / "vision_student_successful_pickup.mp4"
    writer = None if args.still_only else imageio_ffmpeg.write_frames(
        str(video), (w, h), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
        output_params=["-crf", "20", "-preset", "medium", "-movflags", "+faststart"],
    )
    if writer:
        writer.send(None)
    try:
        with mujoco.Renderer(model, height=520, width=810) as top_renderer, \
             mujoco.Renderer(model, height=248, width=426) as secondary:
            for n, i in enumerate(indices):
                t = float(times[i])
                data.qpos[:] = states[i]
                mujoco.mj_forward(model, data)
                frame = Image.new("RGB", (w, h), dark)
                draw = ImageDraw.Draw(frame)
                draw.text((22, 14), "VISION STUDENT  /  TARGET PICKUP", font=title, fill=white)
                draw.text((22, 53), "Recorded simulation state  |  reflection trial  |  case 3", font=small, fill=muted)
                top_renderer.update_scene(data, camera=top, scene_option=option)
                frame.paste(Image.fromarray(top_renderer.render()), (22, 100))
                secondary.update_scene(data, camera="inspection", scene_option=option)
                frame.paste(Image.fromarray(secondary.render()), (850, 100))
                secondary.update_scene(data, camera="wrist_rgb", scene_option=option)
                frame.paste(Image.fromarray(secondary.render()), (850, 372))
                draw.text((30, 107), "TOP  /  REPLAY VIEW", font=small, fill=white, stroke_width=2, stroke_fill=dark)
                draw.text((858, 107), "SIDE  /  REPLAY VIEW", font=small, fill=white, stroke_width=2, stroke_fill=dark)
                draw.text((858, 379), "WRIST  /  POLICY CAMERA GEOMETRY", font=small, fill=white,
                          stroke_width=2, stroke_fill=dark)
                status = "TARGET HELD IN BOTH JAWS" if held[i] else "APPROACH / GRASP"
                draw.text((24, 641), status, font=font, fill=accent if held[i] else white)
                draw.text((1255, 641), f"target height {states[i, 8] * 100:.1f} cm", font=font, fill=white, anchor="ra")
                draw.text((24, 681), f"Episode time {t:.2f} s   |   real time   |   pickup excerpt", font=small, fill=muted)
                draw.text((1255, 681), "Direct camera policy   |   Six joint commands", font=small,
                          fill=muted, anchor="ra")
                if writer:
                    writer.send(np.asarray(frame))
                if n == len(indices) - 1:
                    frame.save(output / "poster.png")
    finally:
        if writer:
            writer.close()
    metadata = {
        "stage": "final direct reference-free vision GRU, reflection held-out evaluation",
        "controller": "vision student only, all six joints; no camera-guided pickup handoff",
        "source_rollouts": str(archive.relative_to(STUDIO)),
        "source_rollouts_sha256": digest(archive),
        "audit": str(audit_file.relative_to(STUDIO)),
        "audit_sha256": digest(audit_file),
        "evaluation": str(evaluation_file.relative_to(STUDIO)),
        "evaluation_sha256": digest(evaluation_file),
        "scene": str(scene.relative_to(STUDIO)),
        "scene_sha256": digest(scene),
        "checkpoint": str(checkpoint.relative_to(STUDIO)),
        "checkpoint_sha256": digest(checkpoint),
        "profile": evaluation["profile"], "seed": evaluation["cases"][trial]["seed"],
        "trial_index": trial, "case_id": case, "placement_id": placement,
        "layout_seed": layout, "target_color": str(colors[0]),
        "excerpt_time_s": [start_s, end_s], "source_interval_s": .08,
        "playback_speed": speed, "video_fps": fps,
        "full_episode_duration_s": audit["duration_s"],
        "measured_bilateral_airborne_hold_s": [float(times[first]), float(times[last])],
        "target_max_z_m": audit["target_max_z_m"],
        "end_frame_target_z_m": float(states[indices[-1], 8]),
        "end_frame_contacts": contacts[indices[-1]].tolist(),
        "full_episode_target_lift": audit["target_lift"],
        "full_episode_physical_inspection": audit["physical_inspection"],
        "wrong_brick_lifts": audit["wrong_grasp_slots"],
        "camera_provenance": {
            "top": "additional replay viewpoint; not policy input",
            "side": "additional replay viewpoint (scene inspection camera); not policy input",
            "wrist": "scene wrist_rgb camera at original policy camera geometry; rerendered clean RGB from saved states, not archived sensor pixels or the corrupted policy input",
        },
    }
    if video.is_file():
        metadata["video_sha256"] = digest(video)
    (output / "evidence.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
