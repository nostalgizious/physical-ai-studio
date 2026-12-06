# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run any duplo_inspection training command on a Modal A100 or H100.

Made for the online MixedPolicyDistillation student (``vis_distil.py``), but it runs
any script in this folder the same way the local runs do: from ``physical-ai-studio/``
with ``PYTHONPATH=examples/duplo_inspection:../mjlab/src`` and ``MUJOCO_GL=egl``.

* Code: this folder and the local ``../mjlab/src`` working tree (including the
  untracked ``tasks/duplo_grasp``) are shipped with every run, so local edits
  are picked up without rebuilding the image.
* Python env: ``modal_requirements.txt``, frozen from the MjlabWM venv the local
  runs use (torch 2.11 cu128, mujoco 3.10, mujoco-warp, warp-lang, rsl-rl 5.4).
* Data: every ``artifacts/...`` path named in the command that exists locally is
  uploaded to the Modal Volume ``duplo-artifacts`` (plus the arm meshes the scene
  XMLs reference). In the container the run works on local disk: those inputs are
  copied from the Volume into ``artifacts/`` first, and the ``--output`` dir is
  copied back to the Volume every 10 min and at the end. Completed plate teacher
  checkpoints are also published within a polling interval plus transfer time (Volumes reject hard links,
  and resolving a path on them breaks relative mesh paths).

One-time setup (from ``physical-ai-studio/``)::

    uvx modal setup                       # browser login, writes ~/.modal.toml
    # W&B (twocam_distill.py logs to fsandco/so101-duplo-inspection by default). The API
    # host is api.forge.coreweave.com (what local runs use), not the UI's forge.coreweave.com:
    uvx modal secret create wandb WANDB_API_KEY=<key> WANDB_BASE_URL=https://api.forge.coreweave.com

Check W&B from Modal (CPU, ~1 min)::

    uvx modal run examples/duplo_inspection/modal_train.py::wandb_smoke

Check the GPU, mujoco_warp and the imports (~5 min the first time: image build)::

    uvx modal run examples/duplo_inspection/modal_train.py::smoke --gpu H100

Train (``--detach`` keeps it running after you close the terminal)::

    uvx modal run --detach examples/duplo_inspection/modal_train.py::main --gpu H100 --cmd \\
      "examples/duplo_inspection/twocam_distill.py train --num-envs 4096 --updates 500 \\
       --eval-every 50 --eval-envs 512 --output artifacts/duplo_inspection/twocam/vision_student_h100" \\
      --wandb-secret wandb

    (train needs an even --num-envs >= 384 and, with the default W&B logger, --wandb-secret;
    held-out evals run inside training and log to the same W&B run; the run is named after
    --output; checkpoints are OUTPUT/model_<it>.pt; the local run's vision_student_s1 is refused)

    (scene, references.npz and the u775 teacher are uploaded automatically for
    twocam_distill.py and twocam_ppo.py, see SCRIPT_INPUTS. For other scripts name inputs in --cmd or --sync)

Fetch results::

    uvx modal volume ls duplo-artifacts duplo_inspection/twocam/vision_student_h100
    uvx modal volume get duplo-artifacts duplo_inspection/twocam/vision_student_h100 artifacts/duplo_inspection/twocam/

After the Dec 6 reference-free RGB student finishes, start milestone PPO::

    uvx modal run --detach examples/duplo_inspection/modal_train.py::finetune

Add ``--preflight-only`` for a read-only CPU check, or ``--wait`` to wait on CPU
for the committed final checkpoint AND its complete 48-case evaluation. Neither
waiting nor preflight allocates a GPU. Inputs must already be on the Volume;
this entrypoint never uploads local artifacts over the running student's data.
The PPO output is separate and must not exist. An atomic reservation in the
``duplo-finetune-claims`` Modal Dict prevents competing launches; failed or
uncertain launches retain that reservation unless dispatch definitely failed
before accepting a call. The same Modal invocation can recover a preemption from
its committed native PPO state and completed validation batches. A second call
cannot adopt that output, even with the same owner; choose a fresh ``--output``
for a changed objective or a separately dispatched job.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import pickle
import shlex
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import modal

APP_NAME = "duplo-train"
VOLUME_NAME = "duplo-artifacts"
REMOTE_PAS = "/root/physical-ai-studio"
REMOTE_ART = f"{REMOTE_PAS}/artifacts"  # container-local disk, staged from the Volume
VOLUME_MOUNT = "/vol"  # the Volume itself; mirrors artifacts/
REMOTE_CODE = f"{REMOTE_PAS}/examples/duplo_inspection"
REMOTE_MJLAB = "/root/mjlab/src"
GPUS = {"H100": "H100", "A100": "A100-80GB", "A100-80GB": "A100-80GB", "A100-40GB": "A100-40GB", "L40S": "L40S"}
# Always shipped: the SO-101 meshes the twocam scene XMLs load via ../rollouts/assets.
ALWAYS_SYNC = ("artifacts/duplo_inspection/rollouts/assets",)
# Both student trainers read these through argparse defaults.
RIG_INPUTS = (
    "artifacts/duplo_inspection/twocam/plate_scene.xml",
    "artifacts/duplo_inspection/twocam/bank/references.npz",
    "artifacts/duplo_inspection/twocam/bank_teacher_v2_long/plate_checkpoint_000775.pt",
)
SCRIPT_INPUTS = {"twocam_distill.py": RIG_INPUTS, "twocam_ppo.py": RIG_INPUTS}
MAX_SYNC_DIR_BYTES = 2 << 30
# Output dirs of runs live on this machine: never write them from Modal.
PROTECTED_OUTPUTS = {"artifacts/duplo_inspection/twocam/vision_student_s1"}
COMMIT_EVERY_S = 600  # copy outputs back to the Volume this often
CHECKPOINT_POLL_S = 5
FINETUNE_STUDENT = "artifacts/duplo_inspection/twocam/vision_student_rgb_noref_contact_h100_dec06/model_499.pt"
FINETUNE_OUTPUT = "artifacts/duplo_inspection/twocam/vision_student_rgb_noref_contact_ppo_h100_dec06"
FINETUNE_CLAIMS = "duplo-finetune-claims"

HERE = Path(__file__).resolve().parent
# Only meaningful locally; inside the container this file sits at /root.
LOCAL_PAS = HERE.parents[1] if len(HERE.parents) > 1 else HERE
LOCAL_MJLAB_SRC = LOCAL_PAS.parent / "mjlab" / "src"
IGNORE = ["**/__pycache__/**", "**/*.pyc", "**/.pytest_cache/**"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    # EGL/OSMesa for MuJoCo's native renderer (MUJOCO_GL), ffmpeg for videos.
    .apt_install("libegl1", "libgl1", "libgles2", "libglvnd0", "libosmesa6", "libglib2.0-0", "ffmpeg", "git")
    .pip_install_from_requirements(
        str(HERE / "modal_requirements.txt"),
        extra_index_url="https://download.pytorch.org/whl/cu128",
        extra_options="--extra-index-url https://pypi.nvidia.com",
    )
    .env({
        "PYTHONPATH": f"{REMOTE_CODE}:{REMOTE_MJLAB}",
        "PYTHONUNBUFFERED": "1",
        "NVIDIA_DRIVER_CAPABILITIES": "all",  # ask for graphics (EGL) driver libs too
    })
)
if modal.is_local():
    image = image.add_local_dir(HERE, REMOTE_CODE, ignore=IGNORE).add_local_dir(
        LOCAL_MJLAB_SRC, REMOTE_MJLAB, ignore=IGNORE
    )

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _artifact_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or len(path.parts) < 2 or path.parts[0] != "artifacts":
        raise ValueError("Use a relative path below artifacts/ without '..'")
    return path


def _finetune_spec(
    student_checkpoint: str,
    output: str,
    expected_iteration: int,
    expected_cases: int,
    *,
    teacher_checkpoint: str | None = None,
    references: str | None = None,
    progress_clock: bool | None = None,
    pilot: bool = False,
) -> dict:
    student, target = _artifact_path(student_checkpoint), _artifact_path(output)
    if pilot and output == FINETUNE_OUTPUT:
        target = student.parent.with_name(f"{student.parent.name}_ppo_pilot_from{expected_iteration}")
    teacher = _artifact_path(teacher_checkpoint or RIG_INPUTS[2])
    bank = _artifact_path(references or RIG_INPUTS[1])
    if expected_iteration < 0 or expected_cases < 1 or student.name != f"model_{expected_iteration}.pt":
        raise ValueError("The checkpoint filename must identify the expected final iteration; cases must be positive")
    if target.is_relative_to(student.parent) or student.is_relative_to(target):
        raise ValueError("Choose a separate PPO output directory outside the student run")
    if str(target) in PROTECTED_OUTPUTS:
        raise ValueError("This output belongs to a protected local run")
    if any(source.is_relative_to(target) for source in (teacher, bank)):
        raise ValueError("Choose a PPO output directory outside its teacher and reference inputs")
    if progress_clock is not None and type(progress_clock) is not bool:
        raise ValueError("Expected progress_clock must be a Boolean or omitted")
    evaluation = student.parent / "eval" / f"eval_{expected_iteration:05d}.json"
    command = [
        "examples/duplo_inspection/twocam_ppo.py",
        "train",
        "--reward-mode",
        "milestone",
        "--student-checkpoint",
        str(student),
        "--output",
        str(target),
    ]
    # Keep the original default command byte-for-byte: active reservations pin
    # its identity and existing narrow-bank jobs must still recover unchanged.
    if str(teacher) != RIG_INPUTS[2]:
        command += ["--teacher-checkpoint", str(teacher)]
    if str(bank) != RIG_INPUTS[1]:
        command += ["--references", str(bank), "--spread-eval-clips"]
    if pilot:
        command += [
            "--updates", "16", "--steps", "24", "--epochs", "2", "--minibatches", "32",
            "--kickstart-updates", "8", "--eval-every", "15", "--eval-envs", "16", "--eval-cases", "16",
            "--test-cases", "16", "--critic-calibration-envs", "24",
        ]
    spec = {
        "student_checkpoint": str(student),
        "teacher_checkpoint": str(teacher),
        "references": str(bank),
        "output": str(target),
        "evaluation_path": str(evaluation),
        "expected_iteration": expected_iteration,
        "expected_cases": expected_cases,
        "inputs": [*ALWAYS_SYNC, RIG_INPUTS[0], str(bank), str(teacher), str(student), str(evaluation)],
        "command": shlex.join(command),
    }
    if progress_clock is not None:
        spec["expected_progress_clock"] = progress_clock
    return spec


def _completed_student(saved: dict, report: dict | None, spec: dict) -> dict:
    """Validate the pinned checkpoint and its matching distillation evaluation."""
    from twocam_camera_rig import CAMERA_PROFILE
    from twocam_distill import checkpoint_observation_config

    if not isinstance(saved, dict):
        raise ValueError("Expected a mixed-policy student checkpoint")
    if saved.get("iter") != spec["expected_iteration"] or isinstance(saved.get("iter"), bool):
        raise ValueError("Checkpoint does not contain the expected final iteration")
    if (
        not isinstance(saved.get("student_state_dict"), dict)
        or not saved["student_state_dict"]
        or not isinstance(saved.get("teacher_state_dict"), dict)
    ):
        raise ValueError("Checkpoint is not a complete mixed-policy student")
    infos = saved.get("infos") or {}
    if not isinstance(infos, dict) or infos.get("no_reference") is not True or infos.get("heightmap_source") != "rgb":
        raise ValueError("Student must be reference-free RGB")
    if infos.get("teacher_timing") != "state":
        raise ValueError("Student must use teacher-private state timing")
    if (infos.get("camera_profile") != CAMERA_PROFILE or type(infos.get("camera_every")) is not int
            or infos["camera_every"] < 1):
        raise ValueError("Student must identify the calibrated deployment rig and a valid camera cadence")
    progress_clock = checkpoint_observation_config(saved)["progress_clock"]
    if "expected_progress_clock" in spec and progress_clock != spec["expected_progress_clock"]:
        raise ValueError("Student progress_clock differs from the requested sensor contract")
    contract = {
        "iteration": saved["iter"], "no_reference": True, "heightmap_source": "rgb",
        "camera_profile": infos["camera_profile"], "camera_every": infos["camera_every"], "teacher_timing": "state",
        "progress_clock": progress_clock,
    }
    if report is None and spec.get("intermediate"):
        # The distiller checkpoints every 25 updates and evaluates every 50.
        # PPO evaluates this exact frozen actor in its paired validation suites.
        return {**contract, "cases": 0, "distillation_evaluation": "not_recorded"}
    if not isinstance(report, dict):
        raise ValueError("Expected the matching distillation evaluation")
    if "progress_clock" in report and checkpoint_observation_config({"infos": report})["progress_clock"] != progress_clock:
        raise ValueError("Evaluation progress_clock disagrees with the student checkpoint")
    student, cases = report.get("student"), spec["expected_cases"]
    if not isinstance(student, dict) or type(student.get("cases")) is not int or student["cases"] != cases:
        raise ValueError(f"Final evaluation must contain student results for {cases} cases")
    per_case, views = student.get("per_case"), student.get("per_case_views")
    if (
        not isinstance(per_case, list)
        or len(per_case) != cases
        or any(type(v) is not int or v not in (0, 1) for v in per_case)
        or not isinstance(views, list)
        or len(views) != cases
        or any(type(v) is not int or not 0 <= v <= 6 for v in views)
    ):
        raise ValueError("Final evaluation is missing complete per-case outcomes and inspection views")
    if (
        type(student.get("endpoints")) is not int
        or student["endpoints"] != sum(per_case)
        or type(student.get("decisions")) is not int
        or student["decisions"] < 1
    ):
        raise ValueError("Final evaluation has inconsistent endpoints or no completed rollout")
    for key in (
        "rate",
        "mean_position_error_m",
        "views_held_mean",
        "all_views_rate",
        "complete_and_all_views_rate",
        "mean_episode_s",
    ):
        value = student.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Final evaluation has an invalid or missing {key}")
    derived = {
        "rate": sum(per_case) / cases,
        "views_held_mean": sum(views) / cases,
        "all_views_rate": sum(v == 6 for v in views) / cases,
        "complete_and_all_views_rate": sum(ok and v == 6 for ok, v in zip(per_case, views)) / cases,
    }
    if any(not math.isclose(student[key], value, abs_tol=1e-6) for key, value in derived.items()):
        raise ValueError("Final evaluation metrics disagree with their per-case outcomes")
    return {
        **contract,
        "cases": cases,
        "endpoint_rate": student["rate"],
        "all_views_rate": student["all_views_rate"],
    }


def _finetune_input_provenance(saved: dict, spec: dict, root: Path) -> dict:
    """Verify native teacher/bank identity on CPU when selecting a custom rig."""
    teacher = spec.get("teacher_checkpoint", RIG_INPUTS[2])
    references = spec.get("references", RIG_INPUTS[1])
    bank_digest = None
    result = {"teacher_bank": "not_checked", "student_inputs": "not_recorded"}

    def path(rel):
        return root / Path(rel).relative_to("artifacts")

    def digest(rel):
        with path(rel).open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    if teacher != RIG_INPUTS[2] or references != RIG_INPUTS[1]:
        import torch

        native_teacher = torch.load(path(teacher), weights_only=True, map_location="cpu")
        bank_digest = digest(references)
        if not isinstance(native_teacher, dict) or native_teacher.get("bank_sha256") != bank_digest:
            raise ValueError("Selected teacher checkpoint does not match the exact reference bank")
        result.update(teacher_bank="verified", bank_sha256=bank_digest)
    # Current legacy distillation checkpoints omit source digests. Honor that
    # contract, while checking recorded identities when newer runs provide them.
    infos = saved.get("infos") or {}
    checks = []
    for key in ("bank_sha256", "references_sha256"):
        if key in infos:
            bank_digest = bank_digest or digest(references)
            if infos[key] != bank_digest:
                raise ValueError("Student checkpoint was distilled from a different reference bank")
            checks.append(key)
    if "teacher_sha256" in infos:
        teacher_digest = digest(teacher)
        if infos["teacher_sha256"] != teacher_digest:
            raise ValueError("Student checkpoint was distilled from a different teacher")
        checks.append("teacher_sha256")
    if checks:
        result.update(student_inputs="verified_recorded_digests", checked_student_fields=checks)
    return result


def _finetune_snapshot(spec: dict, root: Path, *, allow_existing: bool = False) -> dict:
    """Inspect a committed Volume snapshot. No copies, uploads, claims or GPUs."""

    def path(rel: str) -> Path:
        return root / Path(rel).relative_to("artifacts")

    reasons = []
    result = {
        "ready": False,
        "gpu": "H100",
        "command": spec["command"],
        "student_checkpoint": spec["student_checkpoint"],
        "teacher_checkpoint": spec.get("teacher_checkpoint", RIG_INPUTS[2]),
        "references": spec.get("references", RIG_INPUTS[1]),
        "output": spec["output"],
        "reasons": reasons,
        "expected_iteration": spec["expected_iteration"],
        "expected_cases": spec["expected_cases"],
    }
    if "expected_progress_clock" in spec:
        result["expected_progress_clock"] = spec["expected_progress_clock"]
    iterations = [
        int(p.stem.removeprefix("model_"))
        for p in path(spec["student_checkpoint"]).parent.glob("model_*.pt")
        if p.stem.removeprefix("model_").isdigit()
    ]
    result["latest_committed_iteration"] = max(iterations, default=None)
    if path(spec["output"]).exists() and not allow_existing:
        reasons.append("PPO output already exists; choose a fresh --output")
        result["blocked"] = True
    for rel in spec["inputs"]:
        source = path(rel)
        if not source.exists() or (source.is_file() and not source.stat().st_size):
            reasons.append(f"Not committed yet: {rel}")
    scene = path(RIG_INPUTS[0])
    if scene.is_file():
        try:
            for mesh in ET.parse(scene).iter("mesh"):
                name = mesh.get("file")
                if name:
                    mesh_path = (
                        Path(REMOTE_PAS) / name.removeprefix("../../../")
                        if name.startswith("../../../examples/")
                        else scene.parent / name
                    )
                    if not mesh_path.is_file():
                        reasons.append(f"Missing scene mesh: {name}")
        except ET.ParseError:
            reasons.append("Scene XML is incomplete")
    checkpoint, evaluation = path(spec["student_checkpoint"]), path(spec["evaluation_path"])
    if checkpoint.is_file() and (evaluation.is_file() or spec.get("intermediate")):
        try:
            import torch

            if evaluation.is_file() and evaluation.stat().st_mtime_ns < checkpoint.stat().st_mtime_ns:
                raise ValueError("Final evaluation predates the final checkpoint")
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            report = json.loads(evaluation.read_text()) if evaluation.is_file() else None
            result["student"] = _completed_student(saved, report, spec)
            result["input_provenance"] = _finetune_input_provenance(saved, spec, root)
        except (ValueError, TypeError, KeyError, EOFError, RuntimeError, OSError, pickle.UnpicklingError) as exc:
            reasons.append(f"Final student/evaluation incomplete: {exc}")
    result["ready"] = not reasons
    return result


def _finetune_claim(output: str) -> dict | None:
    try:
        return modal.Dict.from_name(FINETUNE_CLAIMS).get(output)
    except modal.exception.NotFoundError:
        return None


def _claim_finetune(spec: dict, claims) -> dict:
    claim = {
        "owner": uuid.uuid4().hex,
        "state": "dispatching",
        "created_at": time.time(),
        "student_checkpoint": spec["student_checkpoint"],
        "command": spec["command"],
    }
    if not claims.put(spec["output"], claim, skip_if_exists=True):
        raise RuntimeError("A finetune launch already reserved this output; choose a fresh --output")
    return claim


def _dispatch_finetune(spec: dict, claims, spawn) -> dict:
    claim = _claim_finetune(spec, claims)
    try:
        call = spawn(spec, claim["owner"])
    except (
        modal.exception.InvalidError,
        modal.exception.NotFoundError,
        modal.exception.AuthError,
        modal.exception.SerializationError,
        modal.exception.PermissionDeniedError,
    ):
        # These are definite pre-dispatch failures. An uncertain network outcome
        # must retain ownership, since a GPU invocation may have been accepted.
        claims.pop(spec["output"])
        raise
    except Exception as exc:
        claims.put(spec["output"], {**claim, "state": "dispatch_uncertain", "error": str(exc)})
        raise
    return {"function_call_id": call.object_id, "reservation": claim}


@app.function(
    volumes={VOLUME_MOUNT: volume.with_mount_options(read_only=True)}, timeout=24 * 3600, cpu=2.0, memory=8192
)
def finetune_gate(spec: dict, preflight_only: bool, wait: bool, poll_seconds: int, wait_hours: float) -> dict:
    """Poll on CPU, then atomically reserve a fresh output before H100 dispatch."""
    deadline = time.monotonic() + wait_hours * 3600
    while True:
        volume.reload()
        result = _finetune_snapshot(spec, Path(VOLUME_MOUNT))
        claim = _finetune_claim(spec["output"])
        if claim:
            result.update(ready=False, blocked=True, reservation=claim)
            result["reasons"].append("A previous finetune launch reserved this output")
        print(json.dumps(result, indent=2), flush=True)
        if preflight_only:
            return result
        if result.get("blocked") or (not result["ready"] and not wait):
            raise RuntimeError("Finetune preflight is not ready; use --preflight-only or --wait")
        if result["ready"]:
            claims = modal.Dict.from_name(FINETUNE_CLAIMS, create_if_missing=True)
            return {**result, **_dispatch_finetune(spec, claims, finetune_train.spawn)}
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for committed final student and evaluation; no GPU was launched")
        time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))


@app.function(gpu="H100", volumes={VOLUME_MOUNT: volume}, timeout=24 * 3600, cpu=8.0, memory=65536,
              max_containers=1)
def finetune_train(spec: dict, owner: str) -> None:
    """Only the CPU gate may dispatch this worker after obtaining ownership."""
    claims = modal.Dict.from_name(FINETUNE_CLAIMS)
    claim = claims.get(spec["output"])
    if not claim or claim["owner"] != owner:
        raise RuntimeError("Missing exclusive finetune reservation")
    if claim["command"] != spec["command"] or claim["student_checkpoint"] != spec["student_checkpoint"]:
        raise RuntimeError("Finetune reservation belongs to another command or student")
    call_id = modal.current_function_call_id()
    if claim.get("function_call_id") not in (None, call_id):
        raise RuntimeError("A different invocation already owns this finetune job")
    # A retry keeps its function_call_id; another call with the same owner must
    # not enter. Dict's atomic insert also covers a duplicated dispatch before
    # either worker has published its running state. Modal serializes retries.
    execution_key = spec["output"] + "::invocation"
    if not claims.put(execution_key, {"owner": owner, "function_call_id": call_id}, skip_if_exists=True):
        if claims.get(execution_key) != {"owner": owner, "function_call_id": call_id}:
            raise RuntimeError("A different invocation already owns this finetune job")
    if claim.get("state") == "complete":
        return
    claim = {**claim, "function_call_id": call_id}
    try:
        volume.reload()
        result = _finetune_snapshot(spec, Path(VOLUME_MOUNT), allow_existing=True)
        if not result["ready"]:
            raise RuntimeError(f"Finetune inputs/output changed after preflight: {result['reasons']}")
        claims.put(spec["output"], {**claim, "state": "running"})
        _run([sys.executable, *shlex.split(spec["command"]), "--resume", "--run-owner", owner],
             "egl", spec["inputs"], [spec["output"]])
        claims.put(spec["output"], {**claim, "state": "complete"})
    except BaseException as exc:
        claims.put(spec["output"], {**claim, "state": "failed", "error": str(exc)})
        raise


@app.local_entrypoint()
def finetune(
    student_checkpoint: str = FINETUNE_STUDENT,
    output: str = FINETUNE_OUTPUT,
    expected_iteration: int = 499,
    expected_cases: int = 48,
    intermediate: bool = False,
    preflight_only: bool = False,
    wait: bool = False,
    poll_seconds: int = 60,
    wait_hours: float = 12.0,
    teacher_checkpoint: str = "",
    references: str = "",
    progress_clock: bool | None = None,
    pilot: bool = False,
):
    """Gate milestone PPO on the exact final RGB/state student and evaluation.

    --preflight-only reads committed artifacts on CPU without uploads, claims or
    training. --wait polls on CPU for up to --wait-hours before dispatching H100.
    --pilot runs 16 PPO updates on the full physical horizon and runs paired tests.
    Existing outputs cannot be dispatched again. Automatic retry of the already
    reserved Modal invocation resumes its exact objective and committed state.
    """
    if poll_seconds < 1 or not math.isfinite(wait_hours) or not 0 < wait_hours <= 23:
        raise ValueError("Use positive --poll-seconds and --wait-hours in (0, 23]")
    spec = _finetune_spec(
        student_checkpoint, output, expected_iteration, expected_cases,
        teacher_checkpoint=teacher_checkpoint, references=references, progress_clock=progress_clock, pilot=pilot,
    )
    if intermediate:
        spec["intermediate"] = True
        spec["inputs"].remove(spec["evaluation_path"])
    if preflight_only:
        result = finetune_gate.remote(spec, True, wait, poll_seconds, wait_hours)
    else:
        # Keep both the CPU checkpoint wait and its eventual H100 dispatch alive
        # if a detached launcher's terminal disconnects.
        gate = finetune_gate.spawn(spec, False, wait, poll_seconds, wait_hours)
        print(f"PPO checkpoint gate {gate.object_id}", flush=True)
        result = gate.get()
    print(json.dumps(result, indent=2), flush=True)
    if "function_call_id" in result:
        modal.FunctionCall.from_id(result["function_call_id"]).get()


def _stage_in(paths: list[str]) -> None:
    """Copy ``artifacts/...`` inputs from the Volume to the container's local disk.

    Runs work on local disk, not on the Volume: Modal Volumes reject hard links
    (``plate_run`` saves checkpoints with ``os.link``), and ``Path.resolve()`` on a
    Volume path leaves the tree, breaking scene XMLs' relative mesh paths.
    """
    import shutil

    for rel in dict.fromkeys(paths):
        source = Path(VOLUME_MOUNT) / Path(rel).relative_to("artifacts")
        target = Path(REMOTE_PAS) / rel
        if not source.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
        print(f"staged {rel}", flush=True)


def _stage_out(outputs: list[str], *, checkpoints_only: bool = False) -> None:
    """Publish complete files, then the PPO transaction marker, then commit."""

    def copy(path, dest, digest=None):
        stat = path.stat()
        if dest.exists() and dest.stat().st_size == stat.st_size and dest.stat().st_mtime_ns >= stat.st_mtime_ns:
            if digest is None or hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
                return
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_name(dest.name + ".uploading")
        fingerprint = hashlib.sha256()
        with path.open("rb") as source, temporary.open("wb") as target:
            stat = os.fstat(source.fileno())
            while block := source.read(1 << 20):
                target.write(block)
                fingerprint.update(block)
            target.flush()
            os.fsync(target.fileno())
        if digest is not None and fingerprint.hexdigest() != digest:
            temporary.unlink(missing_ok=True)
            raise ValueError(f"Output changed before publication: {path}")
        os.utime(temporary, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        temporary.replace(dest)

    for rel in outputs:
        local = Path(REMOTE_PAS) / rel
        if not local.is_dir():
            continue
        remote = Path(VOLUME_MOUNT) / Path(rel).relative_to("artifacts")
        marker = local / ".ppo_commit.json"
        marker_bytes = marker.read_bytes() if marker.is_file() else None
        committed = json.loads(marker_bytes)["files"] if marker_bytes else {}
        for name, digest in committed.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe PPO commit path")
            copy(local / relative, remote / relative, digest)
        # Validator batches are individually atomic and must survive preemption
        # during update zero, before a full validation report can be committed.
        paths = ([*local.glob("plate_checkpoint*.pt"), *local.glob("**/.batches/**/*.json")]
                 if checkpoints_only else local.rglob("*"))
        for path in paths:
            if path.suffix in (".tmp", ".uploading") or path.name in (".ppo.lock", ".ppo_commit.json") or not path.is_file():
                continue
            name = str(path.relative_to(local))
            if name in committed:
                continue
            if marker_bytes and (path.match("model_*.pt") or path.parent.name == "validation"):
                continue
            copy(path, remote / name)
        if marker_bytes:
            remote.mkdir(parents=True, exist_ok=True)
            temporary = remote / ".ppo_commit.json.uploading"
            temporary.write_bytes(marker_bytes)
            temporary.replace(remote / ".ppo_commit.json")
    volume.commit()


WARP_CACHE_LOCAL = "/root/.cache/warp"
WARP_CACHE_VOLUME = f"{VOLUME_MOUNT}/_cache/warp"
WARP_CACHE_SAVE_S = 900  # all kernels (incl. the held-out eval's) are compiled by then


def _copy_new(src: str, dst: str) -> int:
    """Copy files under src that dst lacks (warp cache entries are content-addressed)."""
    import shutil

    copied = 0
    for root, _, files in os.walk(src):
        for name in files:
            target = os.path.join(dst, os.path.relpath(os.path.join(root, name), src))
            if not os.path.exists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(os.path.join(root, name), target)
                copied += 1
    return copied


def _warp_cache(direction: str) -> None:
    """Restore/save compiled warp kernels: a cold start compiles for 2-3 min with the GPU idle.

    Warp compiles into container-local disk (its cache writes use links/renames the
    Volume rejects); the Volume only keeps a copy between runs.
    """
    try:
        if direction == "in" and os.path.isdir(WARP_CACHE_VOLUME):
            print(f"warp cache: restored {_copy_new(WARP_CACHE_VOLUME, WARP_CACHE_LOCAL)} files", flush=True)
        elif direction == "out" and os.path.isdir(WARP_CACHE_LOCAL):
            copied = _copy_new(WARP_CACHE_LOCAL, WARP_CACHE_VOLUME)
            if copied:
                volume.commit()
            print(f"warp cache: saved {copied} new files", flush=True)
    except Exception as exc:  # the cache is an optimisation only
        print(f"WARNING warp cache {direction} failed:", repr(exc), flush=True)


def _run(argv: list[str], gl: str, inputs: list[str], outputs: list[str]) -> None:
    env = os.environ | {"MUJOCO_GL": gl, "PYOPENGL_PLATFORM": gl, "WARP_CACHE_PATH": WARP_CACHE_LOCAL}
    _stage_in([*inputs, *outputs])  # outputs too, so a resumed run sees its checkpoints
    _warp_cache("in")
    stop = threading.Event()

    def syncer() -> None:
        next_full_sync = time.monotonic() + COMMIT_EVERY_S
        latest = [Path(REMOTE_PAS) / rel / name for rel in outputs
                  for name in ("plate_checkpoint.pt", ".ppo_commit.json")]
        published = {}
        cache_save_at = time.monotonic() + WARP_CACHE_SAVE_S
        while not stop.wait(CHECKPOINT_POLL_S):
            if cache_save_at is not None and time.monotonic() >= cache_save_at:
                _warp_cache("out")
                cache_save_at = None
            try:
                batches = [p for rel in outputs for p in (Path(REMOTE_PAS) / rel).glob("**/.batches/**/*.json")]
                observed = {p: p.stat().st_mtime_ns for p in [*latest, *batches] if p.is_file()}
                if time.monotonic() >= next_full_sync:
                    _stage_out(outputs)
                    next_full_sync = time.monotonic() + COMMIT_EVERY_S
                elif observed != published:
                    _stage_out(outputs, checkpoints_only=True)
                published = observed
            except Exception as exc:  # a failed sync must not kill training
                print("WARNING output sync failed:", repr(exc), flush=True)

    thread = threading.Thread(target=syncer, daemon=True)
    thread.start()
    print("$", shlex.join(argv), flush=True)
    try:
        returncode = subprocess.call(argv, cwd=REMOTE_PAS, env=env)
    finally:
        stop.set()
        thread.join()
        _warp_cache("out")
        _stage_out(outputs)
        print(f"outputs synced to {VOLUME_NAME}: {outputs}", flush=True)
    if returncode:
        raise RuntimeError(f"command exited with {returncode}")


@app.function(gpu="H100", volumes={VOLUME_MOUNT: volume}, timeout=24 * 3600, cpu=8.0, memory=65536)
def train(cmd: str, gl: str = "egl", inputs: list[str] | None = None, outputs: list[str] | None = None) -> None:
    """Run ``python <cmd>`` from physical-ai-studio/ on the GPU."""
    argv = shlex.split(cmd)
    if argv and Path(argv[0]).name.startswith("python"):
        argv = argv[1:]
    _run([sys.executable, *argv], gl, inputs or [], outputs or [])


@app.function(gpu="H100", volumes={VOLUME_MOUNT: volume}, timeout=1800)
def smoke_check(gl: str = "egl", inputs: list[str] | None = None) -> None:
    """GPU, torch, warp, mujoco_warp, native MuJoCo rendering and team imports."""
    script = r"""
import subprocess, torch, warp, mujoco, mujoco_warp, numpy as np
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip())
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
warp.init(); print("warp", warp.__version__, "mujoco", mujoco.__version__, "mujoco_warp ok")
import mjlab.tasks.duplo_grasp.plate_env, twocam_scene, vis_distil  # team + vendored code imports
try:
    import twocam_vision, twocam_distill; print("twocam_distill imports ok")
except Exception as exc:
    print("WARNING twocam_distill import failed:", repr(exc))
scene = "artifacts/duplo_inspection/twocam/plate_scene.xml"
model = mujoco.MjModel.from_xml_path(scene)
data = mujoco.MjData(model); mujoco.mj_forward(model, data)
try:  # only needed for videos; the student renders with mujoco_warp's CUDA ray tracer
    with mujoco.Renderer(model, 240, 320) as renderer:
        renderer.update_scene(data, camera="cam_low"); rgb = renderer.render()
    print("native render (MUJOCO_GL)", rgb.shape, "mean", float(rgb.mean()))
except Exception as exc:
    print("WARNING native OpenGL render unavailable (fine for training):", repr(exc))
wm = mujoco_warp.put_model(model); wd = mujoco_warp.put_data(model, data, nworld=64)
mujoco_warp.step(wm, wd); print("mujoco_warp step on 64 worlds ok")
print("SMOKE OK")
"""
    _run([sys.executable, "-c", script], gl, inputs or [], [])


@app.function(timeout=600)
def wandb_check(entity: str, project: str) -> str:
    """Log a short test run with the injected W&B secret; return its URL (CPU only)."""
    import wandb

    print("WANDB_BASE_URL =", os.environ.get("WANDB_BASE_URL", "<unset: api.wandb.ai>"))
    print("WANDB_API_KEY set:", bool(os.environ.get("WANDB_API_KEY")))
    run = wandb.init(entity=entity, project=project, group="modal-smoke", name="modal-wandb-smoke",
                     job_type="smoke", config={"source": "modal_train.py::wandb_smoke"})
    for step in range(5):
        wandb.log({"smoke/value": step * step}, step=step)
    url = run.url
    run.finish()
    print("logged 5 steps to", url)
    return url


def _command_paths(cmd: str) -> list[str]:
    """``artifacts/...`` paths named in the command (``--x PATH`` or ``--x=PATH``)."""
    paths = []
    for token in shlex.split(cmd):
        value = token.split("=", 1)[1] if token.startswith("-") and "=" in token else token
        if value.startswith("artifacts/"):
            paths.append(value.rstrip("/"))
    return paths


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _sync(paths: list[str]) -> None:
    """Upload existing local ``artifacts/...`` paths to the same place on the Volume."""
    todo = []
    for rel in dict.fromkeys(paths):
        local = LOCAL_PAS / rel
        if not local.exists():
            print(f"  skip (not local, e.g. an output dir): {rel}")
            continue
        if local.is_dir() and (size := _dir_bytes(local)) > MAX_SYNC_DIR_BYTES:
            raise SystemExit(f"{rel} is {size / 2**30:.1f} GiB; name the files you need with --sync instead")
        todo.append((local, "/" + str(Path(rel).relative_to("artifacts"))))
    with volume.batch_upload(force=True) as batch:
        for local, remote in todo:
            print(f"  upload {local.relative_to(LOCAL_PAS)} -> {VOLUME_NAME}:{remote}")
            if local.is_dir():
                batch.put_directory(local, remote)
            else:
                batch.put_file(local, remote)


def _flag(cmd: str, name: str, default: str | None = None) -> str | None:
    """Value of ``--name X`` / ``--name=X`` in the command."""
    tokens = shlex.split(cmd)
    for i, token in enumerate(tokens):
        if token == name and i + 1 < len(tokens):
            return tokens[i + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]
    return default


def _distill_checks(cmd: str, wandb_secret: str) -> None:
    """Fail fast on twocam_distill.py train settings before uploading or paying for a GPU."""
    if "twocam_distill.py" not in cmd or " train" not in f" {cmd}":
        return
    num_envs = int(_flag(cmd, "--num-envs", "512"))
    if num_envs < 384 or num_envs % 2:
        raise SystemExit("twocam_distill.py train needs an even --num-envs >= 384 (2 worlds per clip, 192 clips)")
    output = _flag(cmd, "--output")
    if not output:
        raise SystemExit("give twocam_distill.py an explicit --output under artifacts/ (it is also the W&B run name)")
    if output.rstrip("/") in PROTECTED_OUTPUTS:
        raise SystemExit(f"{output} belongs to a local run; fetching it back would overwrite it. Pick another --output")
    if _flag(cmd, "--logger", "wandb") == "wandb" and not wandb_secret:
        raise SystemExit("twocam_distill.py logs to W&B: pass --wandb-secret wandb (see the module docstring)")


def _options(gpu: str, wandb_secret: str) -> dict:
    if gpu not in GPUS:
        raise SystemExit(f"--gpu must be one of {sorted(GPUS)}")
    options: dict = {"gpu": GPUS[gpu]}
    if wandb_secret:
        options["secrets"] = [modal.Secret.from_name(wandb_secret)]
    return options


@app.local_entrypoint()
def main(
    cmd: str,
    gpu: str = "H100",
    sync: str = "",
    no_sync: bool = False,
    wandb_secret: str = "",
    gl: str = "egl",
):
    """Upload the inputs the command names, then run it on ``--gpu``.

    ``--sync a,b`` uploads extra ``artifacts/...`` paths (e.g. files a config refers to).
    ``--wandb-secret wandb`` injects the Modal secret of that name (WANDB_API_KEY ...).
    ``--gl osmesa`` if the smoke test shows EGL rendering does not work on Modal.
    """
    _distill_checks(cmd, wandb_secret)
    extra = [p.strip().rstrip("/") for p in sync.split(",") if p.strip()]
    defaults = [p for script, paths in SCRIPT_INPUTS.items() if script in cmd for p in paths]
    output = _flag(cmd, "--output")
    outputs = [output.rstrip("/")] if output and output.startswith("artifacts/") else []
    inputs = [p for p in (*ALWAYS_SYNC, *defaults, *_command_paths(cmd), *extra) if p not in outputs]
    if not no_sync:
        _sync(inputs)
    print(f"Running on {GPUS.get(gpu, gpu)}: {cmd}")
    train.with_options(**_options(gpu, wandb_secret)).remote(cmd, gl, inputs, outputs)
    print(f"Done. Fetch outputs with: uvx modal volume get {VOLUME_NAME} <path under artifacts/> <local dir>")


@app.local_entrypoint()
def smoke(gpu: str = "H100", gl: str = "egl"):
    """Upload the twocam scene + meshes and run the environment check on ``--gpu``."""
    inputs = [*ALWAYS_SYNC, "artifacts/duplo_inspection/twocam/plate_scene.xml", "artifacts/duplo_inspection/twocam/scene.xml"]
    _sync(inputs)
    smoke_check.with_options(gpu=GPUS[gpu]).remote(gl, inputs)


@app.local_entrypoint()
def wandb_smoke(wandb_secret: str = "wandb", entity: str = "fsandco", project: str = "so101-duplo-inspection"):
    """Check that a Modal container can log to W&B with the secret (no GPU, no uploads)."""
    url = wandb_check.with_options(secrets=[modal.Secret.from_name(wandb_secret)]).remote(entity, project)
    print("W&B OK:", url)
