# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check the Studio RGB height estimator on known brick heights rendered by the training sensor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from mjlab.tasks.duplo_grasp.plate_physics import PlatePhysics
from twocam_camera_rig import CELL_M, GRID, HEIGHT_MAX_M, write_vision_scene
from twocam_rgb_height import RGBHeightMap
from twocam_scene import YELLOW_CENTER
from twocam_vision import RigVision


def check(scene: Path, output: Path, device: str) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    # These labelled heights are used only after extraction for the comparison.
    # Each entry uses a fresh view of the same placement or an explicitly empty plate.
    cases = [
        ("empty plate", None, 0.0, 0.0, 0.0),
        ("red on plate", "red", -0.02, 0.01, 0.0096),
        ("yellow on plate", "yellow", 0.025, -0.02, 0.0096),
        ("raised red", "red", -0.02, 0.01, 0.0496),
        ("raised blue", "baby_blue", 0.025, -0.02, 0.0896),
    ]
    n = len(cases)
    derived = write_vision_scene(scene, scene.with_stem(scene.stem + "_vision_rgb"), native_fixed_rgb=True)
    physics = PlatePhysics(derived, n, device)
    sensor = RigVision(physics.sim, n, YELLOW_CENTER, device, heightmap_source="rgb")
    model = physics.sim.mj_model
    qpos = np.tile(model.qpos0, (n, 1))
    poses = qpos[:, 6:].reshape(n, 6, 7)
    poses[:, :, 0] = 0.64 + 0.04 * np.arange(6)
    poses[:, :, 1:3] = [0.35, 0.01]
    poses[:, :, 3:] = [1, 0, 0, 0]
    rows = []
    for i, (_, color, x, y, z) in enumerate(cases):
        if color:
            poses[i, 0, :3] = np.r_[YELLOW_CENTER + [x, y], z]
        rows.append([color or "red", "red", "red", "yellow", "baby_blue", "white_checker"])
    ids = torch.arange(n, device=device)
    state = torch.as_tensor(qpos, dtype=torch.float32, device=device)
    physics.reset(ids, state, state.new_zeros(n, model.nv), state.new_ones(n), initial_ctrl=state[:, :6])
    sensor.set_layout_colors(ids, rows)
    sensor.render()
    top, side = (image.cpu() for image in sensor.fixed_rgb())
    np.savez_compressed(output / "sim_fixed_rgb.npz", top=top.numpy(), side=side.numpy(),
                        cases=np.array([case[0] for case in cases]))
    actual = sensor.observe_map().cpu()
    # Independent CPU runtime invocation gets just these two image arrays.
    replay = RGBHeightMap(device="cpu").from_rgb(top.numpy(), side.numpy()).cpu()
    difference = (actual.short() - replay.short()).abs()
    coord = ((np.arange(GRID) + 0.5) - GRID / 2) * CELL_M
    xx, yy = np.meshgrid(coord, coord)
    sheet = Image.new("RGB", (3 * 256, len(cases) * 174), "white")
    pen = ImageDraw.Draw(sheet)
    report = []
    for i, (name, color, x, y, z) in enumerate(cases):
        hm = actual[i].numpy()
        elev = hm[0].astype(float) * HEIGHT_MAX_M * 1000 / 255
        fg = (hm[1] > 0) & (hm[3] > 0) & (elev > 5)
        inside = (abs(xx - x) < 0.014) & (abs(yy - y) < 0.014)
        centre = fg & inside
        record = {"case": name, "foreground_cells_inside_75mm_radius": int((fg & (xx**2 + yy**2 < 0.075**2)).sum())}
        if color:
            record.update(top_surface_range_mm=[round(1000*(z+0.0096), 2), round(1000*(z+0.014), 2)],
                          observed_inner_cells=int(centre.sum()), inner_cells=int(inside.sum()),
                          median_inner_height_mm=round(float(np.median(elev[centre])), 2) if centre.any() else None)
        report.append(record)
        row = i * 174
        pen.text((5, row + 2), name, fill="black")
        for j, source in enumerate((top[i].numpy(), side[i].numpy())):
            sheet.paste(Image.fromarray(source).resize((256,144)), (256*j, row + 22))
        image = np.stack((hm[0], hm[3] // 3, hm[1] // 4), axis=-1)
        sheet.paste(Image.fromarray(image[::-1]).resize((144,144), Image.Resampling.NEAREST), (556,row+22))
    sheet.save(output / "sim_height_checks.jpg")
    result = {"camera_input": "RGB only", "cases": report, "runtime_comparison_cells": difference.numel(),
              "different_bytes": int(difference.count_nonzero()), "max_byte_difference": int(difference.max())}
    (output / "sim_height_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "artifacts/duplo_inspection/twocam"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=root / "plate_scene.xml")
    parser.add_argument("--output", type=Path, default=root / "rgb_height_replay")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(check(args.scene, args.output, args.device), indent=2))
