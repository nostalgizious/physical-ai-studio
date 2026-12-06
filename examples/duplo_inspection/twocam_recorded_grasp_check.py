# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Audit camera-guided XY corrections against marked bricks in a Studio recording."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import torch

from twocam_deploy import recording_root
from twocam_rgb_height import RGBHeightMap, project_points
from twocam_rgb_replay import StudioRGB


def audit_region(localizer, heightmap, polygon, height, step_m, size_wh):
    # The handoff prior is deliberately displaced in the plate plane. The
    # polygon supplies a measurement for this audit, never an inference input.
    xy = np.array([[-.08, -.08], [.08, -.08], [.08, .08], [-.08, .08]], np.float32)

    def project(points):
        return project_points(np.column_stack((points, np.full(len(points), height))), "cam_high", size_wh)

    image_to_plane = cv2.getPerspectiveTransform(project(xy).astype(np.float32), xy)
    moments = cv2.moments(polygon)
    center_px = np.array([moments["m10"], moments["m01"]], np.float32) / moments["m00"]
    center = cv2.perspectiveTransform(center_px.reshape(1, 1, 2), image_to_plane).reshape(2)
    angles = np.arange(8) * (np.pi / 4)
    start = center[None] + step_m * np.column_stack((np.cos(angles), np.sin(angles)))
    position = torch.as_tensor(start, dtype=torch.float32)
    predicted = (position + localizer(heightmap.expand(len(start), -1, -1, -1), position)).numpy()

    def measure(points):
        uv = project(points)
        inside = [bool(cv2.pointPolygonTest(polygon, tuple(point), False) >= 0) for point in uv]
        return inside, np.linalg.norm(uv - center_px, axis=1), uv

    prior_inside, prior_error, prior_uv = measure(start)
    predicted_inside, predicted_error, pred_uv = measure(predicted)
    return {"projection_height_mm": height * 1000, "offset_mm": step_m * 1000,
            "directions": len(start), "prior_inside": prior_inside, "predicted_inside": predicted_inside,
            "prior_top_uv": prior_uv.tolist(), "predicted_top_uv": pred_uv.tolist(),
            "prior_center_error_px": prior_error.tolist(), "predicted_center_error_px": predicted_error.tolist(),
            "closer_to_marked_center": int((predicted_error < prior_error).sum())}


def plot_targets(regions, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not regions:
        raise ValueError("The recording annotations contain no marked bricks")
    cols = min(4, len(regions))
    rows = (len(regions) + cols - 1) // cols
    figure, axes = plt.subplots(rows, cols, squeeze=False, figsize=(3.25 * cols, 2.9 * rows + 1),
                                layout="constrained")
    for axis in axes.flat[len(regions):]:
        axis.set_visible(False)
    for axis, (episode, name, image, polygon, result) in zip(axes.flat[:len(regions)], regions, strict=True):
        before, after = np.array(result["prior_top_uv"]), np.array(result["predicted_top_uv"])
        center = polygon.mean(0)
        axis.imshow(image)
        axis.set_xlim(center[0] - 100, center[0] + 100)
        axis.set_ylim(center[1] + 82, center[1] - 82)
        axis.plot(*np.vstack((polygon, polygon[0])).T, color="white", linestyle="--", linewidth=1.6)
        for start, end in zip(before, after, strict=True):
            axis.plot([start[0], end[0]], [start[1], end[1]], color="white", alpha=.65, linewidth=.8)
        axis.scatter(*before.T, marker="x", color="#48ddff", s=40, linewidths=1.7)
        axis.scatter(*after.T, color="#ffcf31", edgecolors="black", s=27, linewidths=.7)
        axis.set_title(f"Episode {episode} · {name.replace('_', ' ')}\n{sum(result['prior_inside'])}/8 → "
                       f"{sum(result['predicted_inside'])}/8 inside", fontsize=10)
        axis.axis("off")
    figure.suptitle("Camera corrections from 20 mm offsets on recorded Studio frames", fontsize=16)
    figure.legend(handles=[Line2D([], [], marker="x", color="#188ca5", linestyle="none", label="Starting XY"),
                           Line2D([], [], marker="o", color="#dcad18", linestyle="none", label="Predicted brick XY"),
                           Line2D([], [], color="grey", linestyle="--", label="Manually marked brick")],
                  loc="outside lower center", ncols=3, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    localizer = torch.jit.load(str(args.localizer), map_location="cpu").eval()
    estimator = RGBHeightMap(device="cpu")
    labels = json.loads(args.annotations.read_text())
    report = {"dataset": args.dataset.name, "handoff": "Eight synthetic lateral offsets around each marked brick.",
              "annotation": labels["annotation_method"], "annotations_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
              "localizer_sha256": hashlib.sha256(args.localizer.read_bytes()).hexdigest(), "regions": []}
    panels = []
    with recording_root(args.dataset) as root, closing(StudioRGB(root)) as source:
        signature = {"fps": source.fps, "total_frames": source.info["total_frames"],
                     "episode_lengths": [int(m["length"]) for _, m in sorted(source.episodes.items())]}
        if labels["dataset_signature"] != signature:
            raise ValueError("Recording and annotation signatures differ")
        for sample in labels["samples"]:
            frames, _ = source.images(sample["episode"], sample["frame"], ("top", "side"))
            heightmap = estimator.from_rgb(frames["top"], frames["side"])
            size_wh = frames["top"].shape[1], frames["top"].shape[0]
            for target in sample["targets"]:
                if target["kind"] == "empty_plate":
                    continue
                polygon = np.asarray(target["polygon_top_native_px"], np.float32)
                report["regions"].append({
                    "episode": sample["episode"], "frame": sample["frame"], "split": sample["split"],
                    "name": target["name"], "kind": target["kind"],
                    "measurements": [audit_region(localizer, heightmap, polygon, h / 1000, .020, size_wh)
                                     for h in (19.2, 32.)],
                })
                if args.figure:
                    panels.append((sample["episode"], target["name"], frames["top"], polygon,
                                   report["regions"][-1]["measurements"][0]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.figure:
        plot_targets(panels, args.figure)
    for row in report["regions"]:
        m = row["measurements"][0]
        print(f"Episode {row['episode']} {row['name']}: {sum(m['prior_inside'])}/8 to "
              f"{sum(m['predicted_inside'])}/8 inside the marked image region")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "annotations", "localizer", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--figure", type=Path, help="Plot the projected corrections over the original RGB frames")
    run(parser.parse_args())
