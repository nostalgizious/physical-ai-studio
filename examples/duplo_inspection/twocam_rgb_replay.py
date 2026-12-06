# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
r"""Replay synchronized Studio RGB through the CPU height-map contract.

This reads LeRobot v3 episode/video metadata rather than assuming one file per
episode. The recorded timestamps establish logical frame pairing; they do not
prove hardware camera synchronization. No depth, simulator state or robot joint
state is read. Native RGB is passed directly to RGBHeightMap.from_rgb.

Example (run from the physical-ai-studio directory)::

  python examples/duplo_inspection/twocam_rgb_replay.py \
    --dataset /path/to/extracted/lerobot/dataset \
    --manual-targets artifacts/duplo_inspection/twocam/rgb_height_replay/manual_targets.json

For another recording, omit --manual-targets and optionally choose
--samples 0:0,1:30. Manual polygons are qualitative held-out image evidence,
not metric ground truth. report.json documents all timing boundaries.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

if __package__:
    from .twocam_rgb_height import CHANNEL_NAMES
else:
    from twocam_rgb_height import CHANNEL_NAMES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "artifacts/duplo_inspection/twocam/rgb_height_replay"


class StudioRGB:
    """Decode Studio streams using each episode's actual video-shard offsets."""

    def __init__(self, root: Path, *, include_state: bool = False):
        self.root = root
        self.info = json.loads((root / "meta/info.json").read_text())
        self.fps = float(self.info["fps"])
        self.episodes = {
            int(row["episode_index"]): row
            for path in sorted((root / "meta/episodes").glob("*/*.parquet"))
            for row in pq.read_table(path).to_pylist()
        }
        if not self.episodes:
            raise ValueError(f"No LeRobot v3 episode metadata under {root}")
        columns = ["episode_index", "frame_index", "timestamp", "index"]
        if include_state:
            columns.append("observation.state")
        self.rows = {
            (int(row["episode_index"]), int(row["frame_index"])): row
            for path in sorted((root / "data").glob("*/*.parquet"))
            for row in pq.read_table(path, columns=columns).to_pylist()
        }
        self.captures: dict[Path, cv2.VideoCapture] = {}

    def images(self, episode: int, frame: int, names: tuple[str, ...]) -> tuple[dict, dict]:
        meta = self.episodes[episode]
        if not 0 <= frame < int(meta["length"]):
            raise ValueError(f"Episode {episode} has {meta['length']} frames, requested {frame}")
        row = self.rows[episode, frame]
        images, streams = {}, {}
        for stream in names:
            key = f"videos/observation.images.{stream}"
            chunk, shard = int(meta[key + "/chunk_index"]), int(meta[key + "/file_index"])
            relative = Path(f"videos/observation.images.{stream}/chunk-{chunk:03d}/file-{shard:03d}.mp4")
            path = self.root / relative
            capture = self.captures.get(path)
            if capture is None:
                capture = cv2.VideoCapture(str(path))
                if not capture.isOpened():
                    raise RuntimeError(f"Cannot open {path}")
                self.captures[path] = capture
            seconds = float(meta[key + "/from_timestamp"]) + float(row["timestamp"])
            video_frame = round(seconds * self.fps)
            if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != video_frame:
                capture.set(cv2.CAP_PROP_POS_FRAMES, video_frame)
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode {path}, frame {video_frame}, t={seconds:.6f}")
            actual_frame = round(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            if actual_frame != video_frame:
                raise RuntimeError(f"Decoder returned frame {actual_frame}, requested {video_frame}: {path}")
            images[stream] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            streams[stream] = {
                "video": str(relative), "video_frame": video_frame,
                "video_timestamp_s": video_frame / self.fps,
                "requested_timestamp_s": seconds,
                "timestamp_rounding_error_s": video_frame / self.fps - seconds,
            }
        return images, {
            "episode": episode, "frame": frame, "dataset_index": int(row["index"]),
            "episode_timestamp_s": float(row["timestamp"]), "streams": streams,
        }

    def pair(self, episode: int, frame: int) -> tuple[np.ndarray, np.ndarray, dict]:
        images, metadata = self.images(episode, frame, ("top", "side"))
        streams = metadata["streams"]
        metadata["paired_video_timestamp_skew_s"] = streams["top"]["video_timestamp_s"] - streams["side"]["video_timestamp_s"]
        return images["top"], images["side"], metadata

    def routine_samples(self, count: int, hz: float) -> list[tuple[int, int]]:
        samples = []
        for ep, meta in sorted(self.episodes.items()):
            frames = np.unique(np.rint(np.arange(0, int(meta["length"]) / self.fps, 1 / hz) * self.fps).astype(int))
            samples.extend((ep, int(frame)) for frame in frames if frame < int(meta["length"]))
            if len(samples) >= count:
                break
        return samples[:count]

    def close(self) -> None:
        for capture in self.captures.values():
            capture.release()


def numpy_map(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    expected = (1, len(CHANNEL_NAMES), 64, 64)
    if value.shape != expected or value.dtype != np.uint8:
        raise AssertionError(f"Contract violation: {value.dtype} {value.shape}; expected uint8 {expected}")
    if not all(np.isin(value[:, channel], (0, 255)).all() for channel in (1, 3)):
        raise AssertionError("seen and foreground must be binary 0/255 masks")
    return value[0]


def map_summary(height_map: np.ndarray) -> dict:
    height, seen, confidence, foreground = height_map[:4]
    supported = (seen > 0) & (confidence >= 64) & (foreground > 0)
    mm = height.astype(float) * 160 / 255
    return {
        "seen_cells": int((seen > 0).sum()), "foreground_cells": int((foreground > 0).sum()),
        "confidence_ge64_foreground_cells": int(supported.sum()),
        "supported_height_p10_median_p90_mm": np.percentile(mm[supported], [10, 50, 90]).tolist() if supported.any() else None,
        "foreground_confidence_median": float(np.median(confidence[foreground > 0])) if (foreground > 0).any() else None,
        "appearance_luma_ranges": {CHANNEL_NAMES[c]: [int(height_map[c].min()), int(height_map[c].max())] for c in range(4, len(CHANNEL_NAMES))},
    }


def target_summary(height_map: np.ndarray, target: dict, project_points) -> dict:
    """Query predicted surface projections inside independently marked pixels."""
    rows, cols = np.indices((64, 64))
    height, seen, confidence, foreground = height_map[:4]
    z = height.astype(float) / 255 * .160
    if target["kind"] == "empty_plate":
        z = np.zeros_like(z)  # Probe the known floor plane for negative controls.
    xyz = np.stack(((cols + .5 - 32) * .003, (rows + .5 - 32) * .003, z), axis=-1)
    uv = np.asarray(project_points(xyz.reshape(-1, 3), "cam_high", size_wh=(1920, 1080))).reshape(64, 64, 2)
    polygon = np.asarray(target["polygon_top_native_px"], np.float32)
    selected = np.array([cv2.pointPolygonTest(polygon, tuple(map(float, p)), False) >= 0 for p in uv.reshape(-1, 2)]).reshape(64, 64)
    supported = selected & (seen > 0) & (foreground > 0) & (confidence >= 64)
    count = int(selected.sum())
    result = {key: value for key, value in target.items()}
    result.update({
        "selected_grid_cells": count,
        "seen_cells": int((selected & (seen > 0)).sum()),
        "foreground_cells": int((selected & (foreground > 0)).sum()),
        "confidence_ge64_foreground_cells": int(supported.sum()),
        "confidence_median_all_selected": float(np.median(confidence[selected])) if count else None,
        "supported_height_p10_median_p90_mm": np.percentile(height[supported].astype(float) * 160 / 255, [10, 50, 90]).tolist() if supported.any() else None,
        "supported_centroid_xy_relative_yellow_mm": np.mean(xyz[supported, :2], axis=0).tolist() if supported.any() else None,
        "appearance_luma_medians": {CHANNEL_NAMES[c]: float(np.median(height_map[c][selected])) if count else None for c in range(4, len(CHANNEL_NAMES))},
    })
    if result["supported_centroid_xy_relative_yellow_mm"] is not None:
        result["supported_centroid_xy_relative_yellow_mm"] = (np.asarray(result["supported_centroid_xy_relative_yellow_mm"]) * 1000).tolist()
    return result


def draw_sheet(samples: list[dict], path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 14) if Path(font_path).exists() else ImageFont.load_default()
    sheet = Image.new("RGB", (1856, 420 * len(samples)), "#f4f4f4")
    draw = ImageDraw.Draw(sheet)
    for i, sample in enumerate(samples):
        y = i * 420
        top = sample["top"].copy()
        for target in sample["annotation"].get("targets", []):
            polygon = np.asarray(target["polygon_top_native_px"], np.int32)
            color = (0, 220, 255) if target["kind"] == "empty_plate" else (255, 0, 220)
            cv2.polylines(top, [polygon], True, color, 4)
            cv2.putText(top, target["name"], tuple(polygon[0]), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
        for x, rgb, title in ((0, top, "TOP"), (640, sample["side"], "SIDE")):
            sheet.paste(Image.fromarray(rgb).resize((640, 360)), (x, y + 28))
            stream = title.lower()
            timestamp = sample["metadata"]["streams"][stream]["video_timestamp_s"]
            draw.text((x + 5, y + 5), f"E{sample['episode']} frame {sample['frame']}  {title}  video t={timestamp:.4f}s", fill="black", font=font)
        height, seen, confidence, foreground = sample["map"][:4]
        color = cv2.cvtColor(cv2.applyColorMap(height, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        color[seen == 0] = (90, 90, 90)
        color[(seen > 0) & (foreground == 0)] = (15, 20, 25)
        conf = cv2.cvtColor(cv2.applyColorMap(confidence, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        for x, image_rgb, title in ((1288, color, "HEIGHT 0..160 mm"), (1572, conf, "CONFIDENCE 0..255")):
            sheet.paste(Image.fromarray(image_rgb).resize((256, 256), Image.Resampling.NEAREST), (x, y + 45))
            draw.text((x, y + 5), title, fill="black", font=font)
            draw.text((x, y + 307), "cols +X; rows +Y; 3 mm/cell", fill="black", font=font)
        for channel, x in ((4, 1288), (5, 1572)):
            luma = Image.fromarray(sample["map"][channel]).convert("RGB")
            sheet.paste(luma.resize((72, 72), Image.Resampling.NEAREST), (x, y + 333))
            draw.text((x + 80, y + 334), CHANNEL_NAMES[channel], fill="black", font=font)
            draw.text((x + 80, y + 355), "floor-plane appearance", fill="black", font=font)
        draw.text((1368, y + 377), f"seen {sample['summary']['seen_cells']}", fill="black", font=font)
        draw.text((1652, y + 377), f"CPU {sample['extraction_ms']:.1f} ms", fill="black", font=font)
        label = sample["annotation"].get("split", "unannotated")
        note = sample["annotation"].get("note", "")
        draw.text((5, y + 394), f"{label}: {note}"[:220], fill="black", font=font)
    sheet.save(path)


def timing_summary(values: list[float]) -> dict:
    return {"count": len(values), "mean_ms": float(np.mean(values)), "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)), "max_ms": float(np.max(values))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manual-targets", type=Path)
    parser.add_argument("--samples", help="Comma-separated episode:frame pairs; otherwise manual targets or five episode starts")
    parser.add_argument("--benchmark-frames", type=int, default=64)
    parser.add_argument("--rate-hz", type=float, default=12.5)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.benchmark_frames < 1 or args.rate_hz <= 0 or args.threads < 1:
        parser.error("benchmark-frames, rate-hz and threads must be positive")
    import torch
    from twocam_rgb_height import RGBHeightMap, project_points

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    source = StudioRGB(args.dataset)
    annotations = json.loads(args.manual_targets.read_text()) if args.manual_targets else {"samples": []}
    signature = annotations.get("dataset_signature")
    actual_signature = {"fps": source.fps, "total_frames": source.info["total_frames"],
                        "episode_lengths": [int(m["length"]) for _, m in sorted(source.episodes.items())]}
    if signature is not None and signature != actual_signature:
        source.close()
        raise ValueError("Manual targets describe a different recording; omit --manual-targets for another dataset")
    annotation_by_pair = {(s["episode"], s["frame"]): s for s in annotations["samples"]}
    if args.samples:
        pairs = [tuple(map(int, sample.split(":"))) for sample in args.samples.split(",")]
    elif annotation_by_pair:
        pairs = list(annotation_by_pair)
    else:
        episodes = sorted(source.episodes)
        pairs = [(episodes[i], 0) for i in np.unique(np.linspace(0, len(episodes) - 1, min(5, len(episodes))).astype(int))]
    init_start = time.perf_counter()
    estimator = RGBHeightMap(device="cpu")
    init_ms = (time.perf_counter() - init_start) * 1000
    samples = []
    try:
        # First extraction is included in sample evidence, excluded from routine benchmark.
        for episode, frame in pairs:
            started = time.perf_counter()
            top, side, metadata = source.pair(episode, frame)
            decode_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            height_map = numpy_map(estimator.from_rgb(top, side))
            extraction_ms = (time.perf_counter() - started) * 1000
            annotation = annotation_by_pair.get((episode, frame), {})
            samples.append({"episode": episode, "frame": frame, "top": top, "side": side, "map": height_map,
                            "metadata": metadata, "annotation": annotation, "decode_ms": decode_ms,
                            "extraction_ms": extraction_ms, "summary": map_summary(height_map),
                            "targets": [target_summary(height_map, t, project_points) for t in annotation.get("targets", [])]})
        benchmark = []
        for episode, frame in source.routine_samples(args.benchmark_frames, args.rate_hz):
            started = time.perf_counter()
            top, side, metadata = source.pair(episode, frame)
            decode_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            height_map = numpy_map(estimator.from_rgb(top, side))
            extraction_ms = (time.perf_counter() - started) * 1000
            benchmark.append(metadata | {"decode_ms": decode_ms, "extraction_ms": extraction_ms, **map_summary(height_map)})
    finally:
        source.close()
    extraction = [s["extraction_ms"] for s in benchmark]
    deadline_ms = 1000 / args.rate_hz
    report = {
        "dataset_name": args.dataset.resolve().name, "dataset_fps": source.fps,
        "episode_count": len(source.episodes), "dataset_frames": source.info["total_frames"],
        "input": "Recorded top/side uint8 RGB NHWC, native uncropped images; no depth, actions, joint state, rendered images or simulator state.",
        "contract": {"dtype": "uint8", "shape": [len(samples), len(CHANNEL_NAMES), 64, 64], "channels": list(CHANNEL_NAMES),
                     "height_decode_mm": "channel0 * 160 / 255", "cell_size_mm": 3,
                     "frame": "yellow plate floor; columns +X, rows +Y, grid bounds +/-96 mm"},
        "synchronization": "Same episode metadata timestamp plus per-stream video offset; nearest encoded frame verified by decoder. This is logical dataset alignment, not an independent hardware synchronization measurement.",
        "manual_evidence": {k: v for k, v in annotations.items() if k != "samples"},
        "target_metric_method": "Visible-image polygons manually selected before inference. Predicted grid surface points are projected into top polygons; empty controls use z=0. This measures support and plausible heights, not unbiased metric height or pose accuracy. Confidence >=64 is a report threshold, not calibrated probability.",
        "cpu": {"platform": platform.platform(), "processor": platform.processor(),
                "model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                               if line.startswith("model name")), "unknown") if Path("/proc/cpuinfo").exists() else "unknown",
                "torch_version": torch.__version__,
                "torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads(), "cuda_used": False},
        "initialization_ms": init_ms,
        "samples": [{k: v for k, v in s.items() if k not in ("top", "side", "map", "annotation")} for s in samples],
        "benchmark": {"sampling_rate_hz": args.rate_hz, "deadline_ms": deadline_ms,
                      "timing_boundary": "batch1 native RGB from_rgb plus CPU numpy materialization and contract checks; includes resize, excludes video decode, constructor and previous warmup/sample calls. No artificial sleeps. CPU only.",
                      "extraction": timing_summary(extraction), "video_decode": timing_summary([s["decode_ms"] for s in benchmark]),
                      "fraction_extraction_within_deadline": float(np.mean(np.asarray(extraction) <= deadline_ms)),
                      "extraction_throughput_hz": 1000 / float(np.mean(extraction)),
                      "frames": benchmark},
        "limitations": ["RGB color hull is approximate, not sensor depth or metric ground truth.",
                        "Neutral/white, yellow-on-yellow, arm occlusion and unseen surfaces can remain unknown or produce conservative support.",
                        "Camera calibration is approximate and plate/robot geometry was not surveyed.",
                        "Wall time varies by CPU and load; this timing is measured on this host, not a deployment guarantee."],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "samples.npz", maps=np.stack([s["map"] for s in samples]),
                        episode=np.array([s["episode"] for s in samples]), frame=np.array([s["frame"] for s in samples]),
                        channels=np.array(CHANNEL_NAMES))
    draw_sheet(samples, args.output / "contact_sheet.jpg")
    print(json.dumps({"report": str(args.output / "report.json"), "contact_sheet": str(args.output / "contact_sheet.jpg"),
                      "contract": report["contract"], "extraction": report["benchmark"]["extraction"],
                      "fraction_within_deadline": report["benchmark"]["fraction_extraction_within_deadline"]}, indent=2))


if __name__ == "__main__":
    main()
