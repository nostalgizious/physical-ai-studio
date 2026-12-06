# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Package the staged perception heads for Intel Physical AI Studio and verify CPU inference."""

import argparse
import json
import time
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from twocam_deploy import recording_root, wrist_tensor
from twocam_export import CPU_COMPILE_OPTIONS, sha256
from twocam_rgb_height import RGBHeightMap
from twocam_rgb_replay import StudioRGB, timing_summary
from twocam_support_gate import support_features

HEADS = {
    "xy": (("heightmap", "tip_xy_relative_to_plate_m"), "offset_xy_m"),
    "yaw": (("heightmap", "target_xy_relative_to_plate_m"), "square_orientation"),
    "support": (("support_features",), "supported"),
}


class StudioHead(torch.nn.Module):
    """Batch-one CPU adapter accepted by StagedInspection and its support check."""

    def __init__(self, package, name):
        from physicalai.inference import InferenceModel

        super().__init__()
        self.inputs, self.output = HEADS[name]
        self.model = InferenceModel(package, backend="openvino", device="CPU", **CPU_COMPILE_OPTIONS)

    def forward(self, *values):
        inputs = {name: x.detach().cpu().numpy() for name, x in zip(self.inputs, values, strict=True)}
        if any(x.shape[0] != 1 for x in inputs.values()):
            raise ValueError("The Studio perception package accepts one physical arm at a time")
        return torch.from_numpy(np.array(self.model(inputs)[self.output], copy=True)).to(values[0].device)


def export_head(name, source, destination, example):
    import openvino as ov
    from physicalai.inference.manifest import Manifest

    native = torch.jit.load(str(source), map_location="cpu").eval()
    # Freezing folds TorchScript's grid_sample mode and padding branches into
    # the constants required by OpenVINO's GridSample operator.
    graph = ov.convert_model(torch.jit.freeze(native), example_input=example)
    inputs, output = HEADS[name]
    for port, label in zip(graph.inputs, inputs, strict=True):
        port.get_tensor().set_names({label})
    graph.outputs[0].get_tensor().set_names({output})
    graph.reshape({label: list(t.shape) for label, t in zip(inputs, example, strict=True)})
    destination.mkdir()
    ov.save_model(graph, destination / "model.xml", compress_to_fp16=False)
    manifest = {"format": "policy_package", "version": "1.0", "policy": {"name": "duplo_" + name},
                "model": {"runner": {"type": "single_pass"}, "artifacts": {"model": "model.xml"}},
                "metadata": {"created_by": "twocam_staged_openvino.py"},
                "duplo_perception": {"source_sha256": sha256(source), "inputs": dict(zip(inputs,
                    [dict(shape=list(v.shape), dtype=str(v.dtype)) for v in example], strict=True)), "output": output}}
    Manifest.model_validate(manifest).save(destination / "manifest.json")
    return native, StudioHead(destination, name)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    if args.output.exists():
        raise FileExistsError(f"Choose a new package directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image = torch.zeros(1, 6, 64, 64, dtype=torch.uint8)
    xy = torch.zeros(1, 2)
    sources = {"xy": (args.localizer, (image, xy)), "yaw": (args.yaw_model, (image, xy)),
               "support": (args.support_gate, (torch.zeros(1, 540),))}
    report = {"versions": {name: version(name) for name in ("physicalai", "openvino", "torch")},
              "device": "CPU", "recording": args.dataset.name, "records": 0,
              "support_true_false": [0, 0], "head_max_absolute_error": dict.fromkeys(HEADS, 0.)}
    with TemporaryDirectory(prefix=".staged-openvino-", dir=args.output.parent) as temporary:
        bundle = Path(temporary) / "heads"
        bundle.mkdir()
        models = {name: export_head(name, src, bundle / name, example) for name, (src, example) in sources.items()}
        timings = {name: [] for name in HEADS}

        def check(name, *values, recorded=True):
            torch_head, studio_head = models[name]
            expected = torch_head(*values)
            start = time.perf_counter()
            actual = studio_head(*values)
            if recorded:
                timings[name].append((time.perf_counter() - start) * 1000)
            if actual.dtype != expected.dtype or actual.shape != expected.shape:
                raise ValueError(f"{name} output contract changed during export")
            error = (actual.float() - expected.float()).abs().max().item()
            report["head_max_absolute_error"][name] = max(report["head_max_absolute_error"][name], error)
            if name == "support":
                report["support_true_false"][0 if expected.item() else 1] += 1
                if not torch.equal(actual, expected):
                    raise ValueError("Studio and Torch disagree on whether to open the gripper")
            elif not torch.allclose(expected, actual, atol=1e-5, rtol=1e-5):
                raise ValueError(f"{name} exceeds FP32 parity tolerance: {error:g}")
            return actual

        handoffs = json.loads(args.handoffs.read_text())
        if handoffs["dataset"] != args.dataset.name:
            raise ValueError("The recorded encoder replay came from a different dataset")
        estimator = RGBHeightMap(device="cpu")
        with recording_root(args.dataset) as root, closing(StudioRGB(root)) as studio:
            for row in handoffs["episodes"]:
                frames, _ = studio.images(row["episode"], row["frame"], ("top", "side", "wrist"))
                heightmap = estimator.from_rgb(frames["top"], frames["side"])
                prior = torch.tensor(row["tip_xy_relative_to_plate_mm"], dtype=torch.float32)[None] / 1000
                offset = check("xy", heightmap, prior)
                check("yaw", heightmap, prior + offset)
                q = torch.tensor(row["joint_position_rad"], dtype=torch.float32)[None]
                features = support_features({"heightmap": heightmap, "wrist": torch.from_numpy(wrist_tensor(frames["wrist"])),
                                             "proprio": torch.cat((q, torch.zeros_like(q)), dim=1)})
                check("support", features)
                report["records"] += 1
        # The recordings show hovers. Exercise both gate decisions on measured,
        # pooled sensor observations from physical mjlab placements.
        capture = torch.load(args.support_captures, map_location="cpu", weights_only=True)
        features = capture["x"].flatten(0, 1)
        decisions = models["support"][0](features)
        for outcome in (False, True):
            indices = torch.where(decisions == outcome)[0]
            if not len(indices):
                raise ValueError("Support verification requires examples of both gate decisions")
            chosen = indices[torch.linspace(0, len(indices) - 1, steps=min(48, len(indices))).long()]
            for idx in chosen.tolist():
                check("support", features[idx:idx+1], recorded=False)
        report["studio_runtime_only_ms"] = {k: timing_summary(v) for k, v in timings.items()}
        report["support_capture_sha256"] = sha256(args.support_captures)
        report["recorded_gate_velocity_assumption"] = "Zero velocity at hover endpoint. Simulated placement samples use measured velocities."
        (bundle / "parity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        bundle.rename(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("localizer", "yaw-model", "support-gate", "dataset", "handoffs", "support-captures", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
