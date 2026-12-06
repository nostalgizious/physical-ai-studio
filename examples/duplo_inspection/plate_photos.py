# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export actual right-camera photographs at independently scored six-brick dwell times."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from face_visibility import FACE_NAMES
from plate_audit import read_rows
from plate_scene import set_appearance
from plate_vision import OpticalFrame, PlateCameras, color_masks


def find_crop(rgb, depth, frame, jaw, color):
    """Choose registered target-color pixels close to the measured jaw in 3-D."""
    points = frame.points(depth)
    radius = np.linalg.norm(points - jaw, axis=-1)
    foreground = color_masks(rgb)[color] & (radius < 0.031) & np.isfinite(depth)
    labels, count = ndimage.label(ndimage.binary_closing(foreground, iterations=2))
    if not count:
        return None
    sizes = np.bincount(labels.ravel())[1:]
    mask = labels == sizes.argmax() + 1
    if mask.sum() < 250:
        return None
    filled = ndimage.binary_fill_holes(mask)
    y, x = np.nonzero(filled)
    if (
        np.ptp(x) < 12
        or np.ptp(y) < 12
        or min(x.min(), y.min()) <= 1
        or x.max() >= rgb.shape[1] - 2
        or y.max() >= rgb.shape[0] - 2
    ):
        return None
    # All-three-channel saturation catches clipped white plastic and specular highlights.
    pixels = rgb[filled]
    clipped = float((pixels.min(axis=1) >= 249).mean())
    if clipped > 0.14 or np.median(pixels.max(axis=1)) < 45:
        return None
    pad = max(7, int(0.24 * max(np.ptp(x), np.ptp(y))))
    box = [
        max(0, x.min() - pad),
        max(0, y.min() - pad),
        min(rgb.shape[1], x.max() + pad + 1),
        min(rgb.shape[0], y.max() + pad + 1),
    ]
    return [int(v) for v in box], int(filled.sum()), clipped


def export(args):
    reports = json.loads(args.audit.read_text())[args.rollouts.stem]["trials"]
    row = next(value for i, value in enumerate(read_rows(args.rollouts)) if i == args.case)
    shots = reports[args.case]["shots"]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "case": args.case,
        "selection": "Offline six-face dwell scorer",
        "camera": "inspection",
        "source_rollouts": str(args.rollouts),
        "faces": {},
    }
    sheet = Image.new("RGB", (3 * 256, 2 * 202), "#20242a")
    draw = ImageDraw.Draw(sheet)
    with PlateCameras(args.scene) as cameras:
        model, state = cameras.model, cameras.data
        initial = row["qpos"][0]
        set_appearance(model, row["colors"])
        optical = cameras.make_extractor()
        packet = cameras.capture(initial, row["colors"])
        cue = optical.cue_from_joints(initial[:6])
        optical.features(packet, None, cue, initial[:6])
        manifest["inferred_target_color"] = optical.color
        if optical.color is None:
            raise ValueError("The camera could not identify a brick under this starting hover")
        camera = model.camera("inspection")
        height, width = 480, 640
        focal = height / (2 * np.tan(np.radians(camera.fovy[0]) / 2))
        calibration = dict(cameras.calibration()["inspection"])
        calibration["intrinsics_fx_fy_cx_cy"] = [focal, focal, (width - 1) / 2, (height - 1) / 2]
        frame = OpticalFrame.from_values(calibration, height, width)
        options = mujoco.MjvOption()
        options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        options.sitegroup[:] = 0
        scene_lights = [
            model.light_ambient,
            model.light_diffuse,
            model.light_specular,
            model.vis.headlight.ambient,
            model.vis.headlight.diffuse,
            model.vis.headlight.specular,
        ]
        original_lights = [channel.copy() for channel in scene_lights]
        with (
            mujoco.Renderer(model, height=height, width=width) as color_renderer,
            mujoco.Renderer(model, height=height, width=width) as depth_renderer,
        ):
            depth_renderer.enable_depth_rendering()
            for index, name in enumerate(FACE_NAMES):
                left, top = index % 3 * 256, index // 3 * 202
                draw.text((left + 8, top + 4), name, fill="white")
                if name not in shots:
                    continue
                pose = row["qpos"][shots[name]["state_index"]]
                state.qpos[:] = pose
                mujoco.mj_forward(model, state)
                jaw = optical.jaw_midpoint(pose[:6])
                depth_renderer.update_scene(state, camera="inspection", scene_option=options)
                depth = depth_renderer.render()
                for gain in (1.0, 0.65, 0.38):
                    for channel, baseline in zip(scene_lights, original_lights, strict=True):
                        channel[:] = baseline * gain
                    color_renderer.update_scene(state, camera="inspection", scene_option=options)
                    rgb = color_renderer.render()
                    crop = find_crop(rgb, depth, frame, jaw, optical.color)
                    if crop is not None:
                        break
                result = {"time_s": shots[name]["time_s"], "accepted": crop is not None}
                if crop is not None:
                    box, area, clipped = crop
                    photo = Image.fromarray(rgb).crop(tuple(box))
                    photo.save(args.output / f"{name}.png")
                    Image.fromarray(rgb).save(args.output / f"{name}_full.png")
                    result.update(box_xyxy=box, colored_area_px=area, saturation_fraction=clipped, light_gain=gain)
                    photo.thumbnail((246, 174))
                    sheet.paste(photo, (left + (256 - photo.width) // 2, top + 22 + (174 - photo.height) // 2))
                manifest["faces"][name] = result
        for channel, baseline in zip(scene_lights, original_lights, strict=True):
            channel[:] = baseline
    sheet.save(args.output / "contact_sheet.png")
    manifest["accepted_faces"] = sum(item["accepted"] for item in manifest["faces"].values())
    (args.output / "photos.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {manifest['accepted_faces']}/6 camera crops", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--case", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    export(parser.parse_args())
