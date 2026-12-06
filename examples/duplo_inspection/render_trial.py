# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Render measured MuJoCo states from one SO-101 inspection trajectory."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw


def _camera(lookat: np.ndarray, distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
    """Place a fixed virtual camera in the base coordinate system."""
    view = mujoco.MjvCamera()
    view.lookat[:] = lookat
    view.distance = distance
    view.azimuth = azimuth
    view.elevation = elevation
    return view


def _render_trial(trial: Path, scene: Path, output: Path) -> None:
    """Write synchronized overview and inspection views using recorded simulation time."""
    payload = json.loads(trial.read_text(encoding="utf-8"))
    frames = payload["frames"]
    times = np.array([frame["time"] for frame in frames])
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    width, height, banner, fps = 480, 360, 32, 25
    overview = _camera(np.array([0.14, 0, 0.14]), 0.66, 125, -18)
    output.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output / "pickup.mp4"),
        (2 * width, height + banner),
        fps=fps,
        macro_block_size=1,
    )
    writer.send(None)
    snapshot_phases = {"inspection_front", "inspection_hold"} & {frame["phase"] for frame in frames}
    brick_joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(brick_joints) != 1:
        msg = "The scene must contain exactly one free brick."
        raise ValueError(msg)
    brick_geoms = np.flatnonzero(model.geom_bodyid == model.jnt_bodyid[brick_joints[0]])
    visibility = {}
    last_index = {phase: max(i for i, f in enumerate(frames) if f["phase"] == phase) for phase in snapshot_phases}
    video_times = np.arange(times[0], times[-1] + 0.5 / fps, 1 / fps)
    video_indices = np.searchsorted(times, video_times, side="right").clip(1, len(times)) - 1
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for index in sorted(set(video_indices) | set(last_index.values())):
                frame = frames[index]
                data.qpos[:] = frame["qpos"]
                mujoco.mj_forward(model, data)
                canvas = Image.new("RGB", (2 * width, height + banner), "#152026")
                for column, view in enumerate((overview, "inspection")):
                    renderer.update_scene(data, camera=view, scene_option=option)
                    rgb = Image.fromarray(renderer.render())
                    canvas.paste(rgb, (column * width, 0))
                    if column and last_index.get(frame["phase"]) == index:
                        rgb.save(output / f"{frame['phase']}.png")
                        renderer.enable_segmentation_rendering()
                        seg = renderer.render()
                        renderer.disable_segmentation_rendering()
                        mask = (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[:, :, 0], brick_geoms)
                        y, x = np.nonzero(mask)
                        visibility[frame["phase"]] = {
                            "time_s": float(times[index]),
                            "visible_brick_pixels": int(x.size),
                            "bbox_xywh_px": [int(x.min()), int(y.min()), int(np.ptp(x) + 1), int(np.ptp(y) + 1)]
                            if x.size
                            else None,
                        }
                draw = ImageDraw.Draw(canvas)
                draw.text((12, height + 8), f"SO-101  |  {times[index]:.2f} s  |  {frame['phase']}", fill="white")
                draw.text((width + 12, height + 8), "Fixed inspection camera", fill="white")
                pixels = np.asarray(canvas)
                for _ in range(np.count_nonzero(video_indices == index)):
                    writer.send(pixels)
    finally:
        writer.close()
    (output / "inspection_views.json").write_text(json.dumps(visibility, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Render a trial and its inspection holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _render_trial(args.trial, args.scene, args.output)


if __name__ == "__main__":
    main()
