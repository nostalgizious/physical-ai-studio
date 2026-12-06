# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export the reference-free RGB/progress-clock student for Physical AI Runtime.

The exported graph includes the original student encoder, frozen empirical
normalization, plan masking, GRU and deterministic action head. Hidden state is
an explicit input/output: callers reset it to zeros at each handoff. Actions are
the original six joint-delta units; clipping, joint limits and actuator mapping
belong to the deployment controller.

Only the Torch/export paths import training dependencies. Loading an exported
directory needs NumPy, OpenVINO and ``physicalai`` Runtime, without MuJoCo,
Mjlab, RSL-RL, TensorDict or the original checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

if __package__:
    from .twocam_deploy_contract import (
        ACTION_CLIP,
        CAMERA_PROFILE,
        CTRL_HIGH,
        CTRL_LOW,
        DELTA_SCALE,
        HEIGHT_CHANNELS,
        JOINT_NAMES,
    )
else:
    from twocam_deploy_contract import (
        ACTION_CLIP,
        CAMERA_PROFILE,
        CTRL_HIGH,
        CTRL_LOW,
        DELTA_SCALE,
        HEIGHT_CHANNELS,
        JOINT_NAMES,
    )

INPUT_NAMES = ("heightmap", "wrist", "proprio", "clock", "hidden")
OUTPUT_NAMES = ("action", "next_hidden")
EXPORT_SCHEMA = 1
CPU_COMPILE_OPTIONS = {
    "INFERENCE_PRECISION_HINT": "f32",
    "INFERENCE_NUM_THREADS": 2,
    "NUM_STREAMS": 1,
    "ENABLE_CPU_PINNING": False,
}


def sha256(path: Path) -> str:
    """Hash files without loading a full checkpoint into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_specs(hidden_size: int) -> dict:
    return {
        "heightmap": {"shape": [1, 6, 64, 64], "dtype": "uint8"},
        "wrist": {"shape": [1, 3, 48, 64], "dtype": "uint8"},
        "proprio": {"shape": [1, 18], "dtype": "float32"},
        "clock": {"shape": [1, 66], "dtype": "float32"},
        "hidden": {"shape": [1, 1, hidden_size], "dtype": "float32"},
    }


def _compile_options(device: str) -> dict:
    return CPU_COMPILE_OPTIONS if device.upper() == "CPU" else {"INFERENCE_PRECISION_HINT": "f32"}


def _validate_contract(contract):
    expected = {
        "no_reference": True,
        "heightmap_source": "rgb",
        "progress_clock": True,
        "camera_profile": CAMERA_PROFILE,
    }
    if any(contract.get(key) != value for key, value in expected.items()) or contract.get("camera_every", 0) < 1:
        raise ValueError(
            f"Expected the reference-free RGB progress-clock {CAMERA_PROFILE} observation contract; got {contract}"
        )


def _checked_inputs(hidden_size, heightmap, wrist, proprio, clock, hidden) -> dict:
    values = dict(zip(INPUT_NAMES, (heightmap, wrist, proprio, clock, hidden), strict=True))
    for name, spec in _input_specs(hidden_size).items():
        value = values[name]
        if not isinstance(value, np.ndarray) or value.shape != tuple(spec["shape"]) or value.dtype != spec["dtype"]:
            raise ValueError(f"{name} must be a NumPy {spec['dtype']} array with shape {tuple(spec['shape'])}")
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values")
        values[name] = np.ascontiguousarray(value)
    return values


def _checked_outputs(hidden_size, action, next_hidden):
    result = []
    for name, value, shape in (("action", action, (1, 6)), ("next_hidden", next_hidden, (1, 1, hidden_size))):
        value = np.asarray(value)
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name} output; expected finite float32 {shape}")
        # Detach buffers owned/reused by an inference backend from controller state.
        result.append(value.copy())
    return tuple(result)


def _load_student(checkpoint: Path):
    """Load the native training class only when Torch/export is requested."""
    import torch
    from tensordict import TensorDict

    if __package__:
        # The native example's own imports use the examples directory on sys.path.
        import sys

        examples_dir = str(Path(__file__).resolve().parent)
        if examples_dir not in sys.path:
            sys.path.insert(0, examples_dir)
        from .twocam_distill import VisionStudent, checkpoint_observation_config
    else:
        from twocam_distill import VisionStudent, checkpoint_observation_config

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "student_state_dict" not in saved:
        raise ValueError(
            "Expected a distillation model_N.pt or selected_student.pt; raw PPO checkpoints are not supported"
        )
    contract = checkpoint_observation_config(saved)
    _validate_contract(contract)
    state = saved["student_state_dict"]
    hidden_size = int(state["rnn.rnn.weight_hh_l0"].shape[1])
    sample = {
        name: torch.from_numpy(np.zeros(spec["shape"], dtype=spec["dtype"]))
        for name, spec in _input_specs(hidden_size).items()
        if name != "hidden"
    }
    sample["plan"] = torch.zeros(1, 33)
    obs = TensorDict(sample, batch_size=[1])
    student = VisionStudent(obs, hidden=hidden_size, no_reference=True, heightmap_source="rgb", progress_clock=True)
    # Strict loading rejects another architecture, missing clock inputs or normalizer statistics.
    student.load_state_dict(state, strict=True)
    student.eval().requires_grad_(False)
    return student, hidden_size, contract, saved.get("infos") or {}


def _step_model(student):
    import torch

    class StudentStep(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.student = model

        def forward(self, heightmap, wrist, proprio, clock, hidden):
            obs = {"heightmap": heightmap, "wrist": wrist, "proprio": proprio, "clock": clock}
            # encode() creates the disabled plan itself, applies the original
            # empirical normalizer and preserves its keep-minus-one column.
            encoded = self.student.encode(obs)
            output, next_hidden = self.student.rnn.rnn(encoded.unsqueeze(0), hidden)
            return self.student.head(output.squeeze(0)), next_hidden

    return StudentStep(student).eval().requires_grad_(False)


class TorchActor:
    """Original VisionStudent with explicit, caller-owned recurrent state."""

    def __init__(self, checkpoint: Path, device: str = "CPU"):
        import torch

        student, self.hidden_size, self.contract, self.infos = _load_student(checkpoint)
        self.device = torch.device(device.lower() if device.upper() == "CPU" else device)
        self.model = _step_model(student).to(self.device)

    def step(self, heightmap, wrist, proprio, clock, hidden):
        import torch

        inputs = _checked_inputs(self.hidden_size, heightmap, wrist, proprio, clock, hidden)
        with torch.inference_mode():
            outputs = self.model(*(torch.from_numpy(value).to(self.device) for value in inputs.values()))
        return _checked_outputs(self.hidden_size, *(value.cpu().numpy() for value in outputs))


class OpenVINOActor:
    """Runtime-backed graph loader; imports no training or simulation packages."""

    def __init__(self, directory: Path, device: str = "CPU"):
        from physicalai.inference import InferenceModel

        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        metadata = manifest.get("duplo_export") or {}
        if metadata.get("schema_version") != EXPORT_SCHEMA:
            raise ValueError("This is not a supported two-camera student export")
        self.hidden_size = int(metadata["hidden_size"])
        self.contract = metadata["observation_contract"]
        _validate_contract(self.contract)
        if metadata.get("inputs") != _input_specs(self.hidden_size):
            raise ValueError("Export input contract does not match the two-camera deployment API")
        if (
            set(metadata["artifact_sha256"]) != {"vision_student.xml", "vision_student.bin"}
            or manifest["model"]["artifacts"].get("model") != "vision_student.xml"
        ):
            raise ValueError("Missing or inconsistent OpenVINO model artifacts")
        for name, digest in metadata["artifact_sha256"].items():
            if sha256(directory / name) != digest:
                raise ValueError(f"Export artifact checksum mismatch: {name}")
        # Keep the recurrent state in FP32 and leave CPU time for the three cameras and serial owner.
        self.runtime = InferenceModel(directory, backend="openvino", device=device, **_compile_options(device))

    def step(self, heightmap, wrist, proprio, clock, hidden):
        inputs = _checked_inputs(self.hidden_size, heightmap, wrist, proprio, clock, hidden)
        outputs = self.runtime(inputs)
        return _checked_outputs(self.hidden_size, outputs["action"], outputs["next_hidden"])


def load_actor(path: Path, backend: str, device: str = "CPU"):
    """Load an original Torch checkpoint or a validated OpenVINO export directory.

    ``step`` accepts batch-one NumPy arrays, in order: uint8 (1,6,64,64),
    uint8 (1,3,48,64), float32 (1,18), float32 (1,66), float32 (1,1,H).
    It returns float32 action (1,6) and next hidden state (1,1,H).
    """
    if backend == "torch":
        return TorchActor(Path(path), device)
    if backend == "openvino":
        return OpenVINOActor(Path(path), device)
    raise ValueError("backend must be 'torch' or 'openvino'")


def _parity_samples(hidden_size, steps, seed=101):
    """Deterministic varied observations; includes image boundaries and clock holds."""
    rng = np.random.default_rng(seed)
    for index in range(steps):
        heightmap = rng.integers(0, 256, (1, 6, 64, 64), dtype=np.uint8)
        wrist = rng.integers(0, 256, (1, 3, 48, 64), dtype=np.uint8)
        if index < 2:
            heightmap.fill(index * 255)
            wrist.fill((1 - index) * 255)
        proprio = rng.normal(0, 0.4, (1, 18)).astype(np.float32)
        clock = rng.uniform(0, 1, (1, 66)).astype(np.float32)
        clock[:, -4:] = 0  # original clock's four padding columns
        yield heightmap, wrist, proprio, clock


def verify_parity(native, candidate, steps=48, atol=2e-5, rtol=2e-5):
    """Require sequence, nonzero-state and episode-reset parity with VisionStudent."""
    import torch

    if steps < 8:
        raise ValueError("Parity validation requires at least eight decisions per sequence")
    rng = np.random.default_rng(2026)
    maximum = {"action": 0.0, "next_hidden": 0.0}
    first_outputs = []
    with torch.inference_mode():
        for episode in range(3):
            hidden = np.zeros((1, 1, candidate.hidden_size), dtype=np.float32)
            if episode == 1:
                hidden[:] = rng.normal(0, 0.15, hidden.shape)
            native.reset(hidden_state=torch.from_numpy(hidden.copy()))
            for index, inputs in enumerate(_parity_samples(candidate.hidden_size, steps)):
                obs = dict(zip(INPUT_NAMES[:-1], (torch.from_numpy(value) for value in inputs), strict=True))
                # Poisoned reference values must never influence this student.
                obs["plan"] = torch.full((1, 33), float(episode + 10))
                action = native(obs).numpy()
                state = native.get_hidden_state().numpy().copy()
                actual = candidate.step(*inputs, hidden)
                for name, expected, observed in zip(OUTPUT_NAMES, (action, state), actual, strict=True):
                    error = float(np.max(np.abs(expected - observed)))
                    maximum[name] = max(maximum[name], error)
                    if not np.allclose(expected, observed, atol=atol, rtol=rtol):
                        raise RuntimeError(
                            f"Parity drift in {name}, episode={episode}, step={index}, max_abs={error:g}"
                        )
                hidden = actual[1]
                if index == 0 and episode in (0, 2):
                    first_outputs.append(actual)
    for a, b in zip(first_outputs[0], first_outputs[1], strict=True):
        if not np.array_equal(a, b):
            raise RuntimeError("Explicit zero-hidden reset did not exactly reproduce the first decision")
    return {
        "passed": True,
        "sequences": 3,
        "steps_per_sequence": steps,
        "includes_nonzero_hidden": True,
        "includes_episode_reset": True,
        "atol": atol,
        "rtol": rtol,
        "max_abs_error": maximum,
    }


def export_actor(checkpoint: Path, output: Path, *, device="CPU", parity_steps=48) -> dict:
    """Create an immutable Runtime package only after native sequence parity passes."""
    import openvino as ov
    import torch
    from physicalai.inference.manifest import Manifest

    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh export directory: {output}")
    if parity_steps < 8:
        raise ValueError("Parity validation requires at least eight decisions per sequence")
    original_digest = sha256(checkpoint)
    reference = load_actor(checkpoint, "torch")
    native, _, contract, infos = _load_student(checkpoint)
    torch_parity = verify_parity(native, reference, steps=parity_steps, atol=1e-7, rtol=1e-7)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        sample = tuple(
            torch.from_numpy(np.zeros(spec["shape"], dtype=spec["dtype"]))
            for spec in _input_specs(reference.hidden_size).values()
        )
        graph = ov.convert_model(reference.model, example_input=sample)
        for port, name in zip(graph.inputs, INPUT_NAMES, strict=True):
            port.get_tensor().set_names({name})
        for port, name in zip(graph.outputs, OUTPUT_NAMES, strict=True):
            port.get_tensor().set_names({name})
        graph.reshape({name: spec["shape"] for name, spec in _input_specs(reference.hidden_size).items()})
        ov.save_model(graph, temporary / "vision_student.xml", compress_to_fp16=False)
        artifacts = {name: sha256(temporary / name) for name in ("vision_student.xml", "vision_student.bin")}
        sources = (
            "twocam_distill.py",
            "twocam_camera_rig.py",
            "twocam_fixed_calibration.py",
            "twocam_wrist_calibration.py",
            "twocam_rgb_height.py",
            "twocam_progress_clock.py",
            "twocam_deploy_contract.py",
            "twocam_deploy.py",
            "twocam_export.py",
        )
        provenance = {
            "schema_version": EXPORT_SCHEMA,
            "hidden_size": reference.hidden_size,
            "checkpoint": {"name": checkpoint.name, "sha256": original_digest},
            "observation_contract": contract,
            "inputs": _input_specs(reference.hidden_size),
            "outputs": {
                "action": {"shape": [1, 6], "dtype": "float32"},
                "next_hidden": {"shape": [1, 1, reference.hidden_size], "dtype": "float32"},
            },
            "artifact_sha256": artifacts,
            "deterministic": True,
            "normalization": "embedded, frozen",
            "plan": "zeros before normalization; original keep masking and keep-minus-one after normalization",
            "action": "raw deterministic joint-delta units; apply deployment controller limits before commanding hardware",
            "actuators": {
                "order": list(JOINT_NAMES),
                "rad_per_action": list(DELTA_SCALE),
                "action_clip": ACTION_CLIP,
                "sim_low_rad": list(CTRL_LOW),
                "sim_high_rad": list(CTRL_HIGH),
                "decision_seconds": 0.08,
            },
            "recurrent_state": "explicit float32 GRU state; zero on every episode/handoff reset",
            "camera_io": {
                "profile": contract["camera_profile"],
                "fixed_cameras": ["cam_high", "cam_low"],
                "fixed_rgb_wh": [256, 144],
                "fixed_rgb": "uncropped RGB uint8 16:9",
                "heightmap_channels": list(HEIGHT_CHANNELS),
                "grid_cell_m": 0.003,
                "height_max_m": 0.16,
                "grid_axes": "rows +Y, columns +X from yellow plate center",
                "wrist": "RGB CHW; full-frame resize to H48 W64",
                "proprio": "q[6], qvel[6] * 0.3, (last_target[6] - q[6]) / DELTA_SCALE[6]",
                "clock": "twocam_progress_clock.progress_clock_features; update once per 0.08 s decision",
            },
            "source_sha256": {name: sha256(Path(__file__).parent / name) for name in sources},
            "training_provenance": infos,
            "versions": {"torch": torch.__version__, "openvino": ov.__version__, "physicalai": version("physicalai")},
            "compile_options": _compile_options(device),
        }
        # Preserve JSON-compatible provenance only; unexpected checkpoint objects
        # must fail export, rather than silently disappearing from the record.
        manifest = {
            "format": "policy_package",
            "version": "1.0",
            "policy": {"name": "vision_student", "source": {"class_path": "twocam_distill.VisionStudent"}},
            # Runtime 0.4's optional InferenceFeature enum lacks uint8. The
            # generic SinglePass runner needs no feature descriptors; exact
            # dtypes/shapes remain in the graph and validated duplo_export IO.
            "model": {"runner": {"type": "single_pass"}, "artifacts": {"model": "vision_student.xml"}},
            "metadata": {"created_by": "twocam_export.py", "created_at": datetime.now(timezone.utc).isoformat()},
            "duplo_export": provenance,
        }
        Manifest.model_validate(manifest).save(temporary / "manifest.json")
        candidate = load_actor(temporary, "openvino", device)
        report = {
            "torch_vs_native": torch_parity,
            "openvino_vs_native": verify_parity(native, candidate, steps=parity_steps),
            "device": device,
        }
        if sha256(checkpoint) != original_digest:
            raise RuntimeError("Checkpoint changed during export")
        (temporary / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
        manifest["duplo_export"]["parity"] = report
        Manifest.model_validate(manifest).save(temporary / "manifest.json")
        temporary.rename(output)
        return {"output": str(output), "checkpoint_sha256": original_digest, "parity": report}
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh immutable export directory")
    parser.add_argument("--device", default="CPU", help="OpenVINO parity-validation device (default CPU)")
    parser.add_argument("--parity-steps", type=int, default=48)
    args = parser.parse_args(argv)
    import torch

    torch.set_num_threads(1)
    print(
        json.dumps(
            export_actor(args.checkpoint, args.output, device=args.device, parity_steps=args.parity_steps), indent=2
        )
    )


if __name__ == "__main__":
    main()
