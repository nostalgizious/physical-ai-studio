# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Audit actual mjlab rollouts against the single camera and the VLA handoff."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from face_visibility import FACE_NAMES
from multiview_data import TARGET_QUAT, certify
from trajectory import STATION


def init_worker(scene):
    global MODEL
    MODEL = mujoco.MjModel.from_xml_path(str(scene))


def audit_case(case):
    time, qpos, qvel, phase, contacts = case
    return certify(MODEL, time, qpos, qvel, phase, contacts)


def read_rollouts(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def cases(bank):
    for i, valid in enumerate(bank["valid_state"]):
        yield tuple(bank[k][i, valid] for k in ("time_s", "qpos", "qvel", "phase", "contacts"))


def summarize(rows):
    return {
        "cases": len(rows),
        "all_six_faces": sum(not r["missing_faces"] for r in rows),
        "two_supported_regrasps": sum(len(r["supported_regrasps"]) >= 2 for r in rows),
        "faces_across_grasps": sum(r["views_across_grasps"] for r in rows),
        "stable_oriented_hover": sum(r["stable_oriented_hover"] for r in rows),
        "physical_completion": sum(r["physical_completion"] for r in rows),
        "sensor_gate_withheld": sum(r["physical_completion"] and not r["sensor_handoff_ok"] for r in rows),
        "ready_for_vla": sum(r["ready_for_vla"] for r in rows),
        "face_exposures": {face: sum(face in r["shots"] for r in rows) for face in FACE_NAMES},
    }


def export_evidence(model, dest, bank, rows, mode, family=None):
    """Save the detector inputs and ownership handoff from a continuous rollout."""
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    successes = [
        i for i, r in enumerate(rows) if r["ready_for_vla"] and (family is None or r.get("start_family") == family)
    ]
    if not successes:
        return
    index = next((i for i in successes if not bank["nominal"][i]), successes[0])
    row = rows[index]
    valid = bank["valid_state"][index]
    states = bank["qpos"][index, valid]
    times = bank["time_s"][index, valid]
    phases = bank["phase"][index, valid]
    target = bank["actuator_targets"][index, len(states) - 2]
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 1]
    option.sitegroup[:] = 0
    dest.mkdir(exist_ok=True, parents=True)
    face_names = {
        "+x": "Side +X",
        "-x": "Side -X",
        "+y": "Side +Y",
        "-y": "Side -Y",
        "+z": "Studs +Z",
        "-z": "Underside -Z",
    }
    with mujoco.Renderer(model, width=640, height=480) as renderer:

        def frame(i):
            data.qpos[:] = states[i]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="inspection", scene_option=option)
            return renderer.render().copy()

        sheet = Image.new("RGB", (960, 552), "#142027")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=16)
        for tile, (face, label) in enumerate(face_names.items()):
            shot = row["shots"][face]
            rgb = Image.fromarray(frame(shot["state_index"]))
            name = f"face_{face[0].replace('+', 'plus').replace('-', 'minus')}_{face[1]}.png"
            rgb.save(dest / name)
            x, y = 320 * (tile % 3), 276 * (tile // 3)
            sheet.paste(rgb.resize((320, 240), Image.Resampling.LANCZOS), (x, y))
            draw.text(
                (x + 9, y + 249), f"{label}   {shot['time_s']:.1f} s   grasp {shot['grasp']}", font=font, fill="white"
            )
            shot["rgb_file"] = name
        sheet.save(dest / "six_faces.jpg", quality=93)
        fps = 12.5
        video = imageio_ffmpeg.write_frames(
            str(dest / "inspection.mp4"), (640, 480), fps=fps, codec="libx264", output_params=["-pix_fmt", "yuv420p"]
        )
        video.send(None)
        try:
            for t in np.arange(0, times[-1] + 0.5 / fps, 1 / fps):
                i = int(np.searchsorted(times, t, side="right").clip(1, len(times)) - 1)
                video.send(frame(i))
        finally:
            video.close()
        Image.fromarray(frame(-1)).save(dest / "handoff.png")

    payload = {
        "controller": mode,
        "trial_id": bank["trial_ids"][index].item(),
        "clip_id": bank["clip_ids"][index].item(),
        "nominal": bool(bank["nominal"][index]),
        "elapsed_s": float(times[-1]),
        "status": "ready_for_vla",
        "camera": "inspection",
        "bin_decision": None,
        "frame": "robot_base",
        "measured_joint_positions_rad": states[-1, :6].tolist(),
        "hold_joint_targets_rad": target.tolist(),
        "gripper_target_rad": float(target[-1]),
        "block_position_m": states[-1, 6:9].tolist(),
        "block_quaternion_wxyz": states[-1, 9:13].tolist(),
        "target_position_m": STATION.tolist(),
        "target_quaternion_wxyz": TARGET_QUAT.tolist(),
        "terminal_phase": str(phases[-1]),
        "views": row["shots"],
        "handoff_measurements": row["handoff"],
        "pose_measurement_source": "simulation evaluation",
        "sensor_handoff_ok": row["sensor_handoff_ok"],
    }
    (dest / "handoff.json").write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--evidence", action="store_true")
    parser.add_argument("--evidence-mode", default="ppo", help="Controller whose six RGB images and video to export")
    parser.add_argument("--references", type=Path, help="Reference bank with group labels for per-start results")
    parser.add_argument("--evidence-family", help="Optional approach family for the example video")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, totals, by_family, families = {}, {}, {}, {}
    if args.references:
        with np.load(args.references, allow_pickle=False) as references:
            labels = references.get("start_family", np.full(len(references["clip_ids"]), "upright"))
            families = dict(zip(references["clip_ids"].astype(str), labels.astype(str), strict=True))
    conditions = None
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(args.scene,)) as pool:
        for path in args.rollouts:
            bank = read_rollouts(path)
            mode = str(bank["mode"].item())
            if mode in all_rows:
                raise ValueError(f"Two rollouts use the same controller name {mode}")
            paired = tuple(
                bank[k]
                for k in (
                    "trial_ids",
                    "clip_ids",
                    "nominal",
                    "mass_scale",
                    "shift_xy_m",
                    "push_force_n",
                    "push_start_frame",
                )
            ) + (bank["qpos"][:, 0], bank["qvel"][:, 0])
            if conditions is not None and not all(
                np.array_equal(a, b) for a, b in zip(conditions, paired, strict=True)
            ):
                raise ValueError("Controller rollouts used different cases or randomization")
            conditions = paired
            rows = list(pool.map(audit_case, cases(bank)))
            confidence = bank.get("sensor_handoff_ok", np.ones(len(rows), dtype=bool))
            if confidence.shape != (len(rows),) or confidence.dtype != np.bool_:
                raise ValueError("sensor_handoff_ok must be one boolean per trial")
            for i, row in enumerate(rows):
                physical = row["ready_for_vla"]
                row.update(
                    trial_id=bank["trial_ids"][i].item(),
                    clip_id=bank["clip_ids"][i].item(),
                    nominal=bool(bank["nominal"][i]),
                    physical_completion=physical,
                    sensor_handoff_ok=bool(confidence[i]),
                    ready_for_vla=physical and bool(confidence[i]),
                )
                if families:
                    row["start_family"] = str(families[str(row["clip_id"])])
            all_rows[mode] = rows
            totals[mode] = {
                key: summarize([r for r in rows if r["nominal"] == nominal])
                for key, nominal in (("nominal", True), ("disturbed", False))
            }
            if families:
                by_family[mode] = {
                    family: {
                        key: summarize([r for r in rows if r["start_family"] == family and r["nominal"] == nominal])
                        for key, nominal in (("nominal", True), ("disturbed", False))
                    }
                    for family in sorted(set(families.values()))
                }
            if args.evidence and mode == args.evidence_mode:
                export_evidence(
                    mujoco.MjModel.from_xml_path(str(args.scene)),
                    args.output / "example",
                    bank,
                    rows,
                    mode,
                    args.evidence_family,
                )
    output = {"scores": totals, "scores_by_start": by_family, "trials": all_rows}
    (args.output / "full_task_eval.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
