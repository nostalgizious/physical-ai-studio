# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Modal gate without credentials, remote calls, uploads or GPUs."""

import importlib.util
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


class Claims(dict):
    def put(self, key, value, *, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


class ImageStub:
    def __getattr__(self, _):
        return lambda *args, **kwargs: self


class FunctionStub:
    def __init__(self, function):
        self.local = function
        self.spawn = Mock(side_effect=AssertionError("Unexpected remote launch"))
        self.remote = Mock(side_effect=AssertionError("Unexpected remote call"))


@pytest.fixture
def handoff():
    claims, volume = Claims(), Mock()
    volume.with_mount_options.return_value = volume
    app = SimpleNamespace(function=lambda **_: FunctionStub, local_entrypoint=lambda: lambda function: function)
    exceptions = {
        name: type(name, (Exception,), {})
        for name in (
            "InvalidError",
            "NotFoundError",
            "AuthError",
            "SerializationError",
            "PermissionDeniedError",
        )
    }
    modal = SimpleNamespace(
        Image=SimpleNamespace(debian_slim=lambda **_: ImageStub()),
        App=lambda *args, **kwargs: app,
        Volume=SimpleNamespace(from_name=lambda *args, **kwargs: volume),
        Dict=SimpleNamespace(from_name=Mock(return_value=claims)),
        is_local=lambda: False,
        exception=SimpleNamespace(**exceptions),
        FunctionCall=SimpleNamespace(from_id=Mock()),
        current_function_call_id=lambda: "fc-worker",
    )
    path = Path(__file__).with_name("modal_train.py")
    module_spec = importlib.util.spec_from_file_location("modal_handoff_test_subject", path)
    module = importlib.util.module_from_spec(module_spec)
    with patch.dict(sys.modules, {"modal": modal}):
        module_spec.loader.exec_module(module)
    module.test_claims, module.test_volume = claims, volume
    return module


@pytest.fixture
def staged(handoff, tmp_path, monkeypatch):
    spec = handoff._finetune_spec(handoff.FINETUNE_STUDENT, handoff.FINETUNE_OUTPUT, 499, 48)
    root = tmp_path / "volume"
    for rel in handoff.RIG_INPUTS:
        path = root / Path(rel).relative_to("artifacts")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"input")
    meshes = root / Path(handoff.ALWAYS_SYNC[0]).relative_to("artifacts")
    meshes.mkdir(parents=True)
    (meshes / "arm.stl").write_bytes(b"mesh")
    scene = root / Path(handoff.RIG_INPUTS[0]).relative_to("artifacts")
    scene.write_text('<mujoco><asset><mesh file="../rollouts/assets/arm.stl"/></asset></mujoco>')
    monkeypatch.setattr(handoff, "VOLUME_MOUNT", str(root))
    return spec, root


def save_final(staged, *, with_eval=True):
    spec, root = staged
    cases = spec["expected_cases"]
    checkpoint = root / Path(spec["student_checkpoint"]).relative_to("artifacts")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iter": spec["expected_iteration"],
            "student_state_dict": {"weight": torch.zeros(1)},
            "teacher_state_dict": {},
            "infos": {"no_reference": True, "heightmap_source": "rgb", "teacher_timing": "state",
                      "camera_profile": "studio-cad4bf20", "camera_every": 1},
        },
        checkpoint,
    )
    evaluation = root / Path(spec["evaluation_path"]).relative_to("artifacts")
    if with_eval:
        evaluation.parent.mkdir(parents=True, exist_ok=True)
        # Zero success is complete evidence too: the handoff has no accuracy threshold.
        evaluation.write_text(
            json.dumps({
                "student": {
                    "cases": cases,
                    "endpoints": 0,
                    "rate": 0.0,
                    "decisions": 1500,
                    "per_case": [0] * cases,
                    "per_case_views": [0] * cases,
                    "mean_position_error_m": 0.01,
                    "views_held_mean": 0.0,
                    "all_views_rate": 0.0,
                    "complete_and_all_views_rate": 0.0,
                    "mean_episode_s": 120.0,
                }
            })
        )
    return checkpoint, evaluation


def test_early_checkpoint_does_not_unlock_final_handoff(handoff, staged):
    checkpoint, _ = save_final(staged, with_eval=False)
    checkpoint.rename(checkpoint.with_name("model_498.pt"))
    result = handoff._finetune_snapshot(*staged)
    assert not result["ready"]
    assert result["latest_committed_iteration"] == 498
    assert any("model_499.pt" in reason for reason in result["reasons"])


def test_final_checkpoint_before_its_eval_does_not_unlock_gpu(handoff, staged):
    save_final(staged, with_eval=False)
    result = handoff.finetune_gate.local(staged[0], True, False, 60, 12)
    assert not result["ready"]
    handoff.finetune_train.spawn.assert_not_called()
    assert not handoff.test_claims


def test_complete_final_eval_unlocks_without_performance_cutoff(handoff, staged):
    save_final(staged)
    result = handoff._finetune_snapshot(*staged)
    assert result["ready"]
    assert result["student"]["cases"] == 48
    assert result["student"]["endpoint_rate"] == 0.0


@pytest.mark.parametrize(
    "defect", ["stale", "partial_json", "missing_cases", "wrong_count", "wrong_iter", "wrong_contract", "wrong_rig"]
)
def test_stale_aborted_or_wrong_final_evidence_is_rejected(handoff, staged, defect):
    checkpoint, evaluation = save_final(staged)
    if defect == "stale":
        os.utime(evaluation, ns=(1, 1))
    elif defect == "partial_json":
        evaluation.write_text('{"student":')
    elif defect in ("missing_cases", "wrong_count"):
        report = json.loads(evaluation.read_text())
        if defect == "missing_cases":
            report["student"]["per_case"].pop()
        else:
            report["student"]["cases"] = 47
        evaluation.write_text(json.dumps(report))
    else:
        saved = torch.load(checkpoint, weights_only=True)
        if defect == "wrong_iter":
            saved["iter"] = 498
        elif defect == "wrong_rig":
            saved["infos"]["camera_profile"] = "previous-mount"
        else:
            saved["infos"]["teacher_timing"] = "clock"
        torch.save(saved, checkpoint)
        os.utime(evaluation, ns=(checkpoint.stat().st_mtime_ns + 1, checkpoint.stat().st_mtime_ns + 1))
    assert not handoff._finetune_snapshot(*staged)["ready"]


def test_readonly_preflight_does_not_claim_upload_or_dispatch(handoff, staged, monkeypatch):
    save_final(staged)
    monkeypatch.setattr(handoff, "_sync", Mock(side_effect=AssertionError("Unexpected upload")))
    result = handoff.finetune_gate.local(staged[0], True, True, 60, 12)
    assert result["ready"]
    assert not handoff.test_claims
    handoff.modal.Dict.from_name.assert_called_once_with(handoff.FINETUNE_CLAIMS)
    handoff.finetune_train.spawn.assert_not_called()
    handoff.test_volume.commit.assert_not_called()


def test_explicit_intermediate_verifies_student_between_distillation_evaluations(handoff, staged):
    spec, root = staged
    checkpoint, _ = save_final(staged, with_eval=False)
    spec["intermediate"] = True
    spec["inputs"].remove(spec["evaluation_path"])
    report = handoff._finetune_snapshot(spec, root)
    assert report["ready"] and report["student"]["distillation_evaluation"] == "not_recorded"
    assert report["student"]["cases"] == 0
    checkpoint.write_bytes(b"partial checkpoint")
    assert not handoff._finetune_snapshot(spec, root)["ready"]


def test_wait_keeps_gpu_unallocated_until_complete_eval(handoff, staged, monkeypatch):
    save_final(staged, with_eval=False)
    handoff.finetune_train.spawn = Mock(return_value=SimpleNamespace(object_id="fc-test"))

    def complete_eval(_):
        handoff.finetune_train.spawn.assert_not_called()
        assert not handoff.test_claims
        save_final(staged)

    monkeypatch.setattr(handoff.time, "sleep", complete_eval)
    result = handoff.finetune_gate.local(staged[0], False, True, 60, 12)
    assert result["function_call_id"] == "fc-test"
    handoff.finetune_train.spawn.assert_called_once()


def test_duplicate_launch_is_rejected_by_atomic_dict_outside_volume(handoff, staged):
    save_final(staged)
    spawn = Mock(return_value=SimpleNamespace(object_id="fc-test"))
    handoff._dispatch_finetune(staged[0], handoff.test_claims, spawn)
    with pytest.raises(RuntimeError, match="already reserved"):
        handoff._dispatch_finetune(staged[0], handoff.test_claims, spawn)
    spawn.assert_called_once()


def test_definite_predispatch_failure_allows_clean_retry(handoff, staged):
    spawn = Mock(side_effect=handoff.modal.exception.InvalidError("invalid dispatch"))
    with pytest.raises(handoff.modal.exception.InvalidError):
        handoff._dispatch_finetune(staged[0], handoff.test_claims, spawn)
    assert not handoff.test_claims
    spawn.side_effect, spawn.return_value = None, SimpleNamespace(object_id="fc-retry")
    assert handoff._dispatch_finetune(staged[0], handoff.test_claims, spawn)["function_call_id"] == "fc-retry"


def test_uncertain_dispatch_failure_retains_reservation(handoff, staged):
    with pytest.raises(ConnectionError):
        handoff._dispatch_finetune(staged[0], handoff.test_claims, Mock(side_effect=ConnectionError("unknown outcome")))
    assert staged[0]["output"] in handoff.test_claims
    assert handoff.test_claims[staged[0]["output"]]["state"] == "dispatch_uncertain"


def test_pending_handoff_without_wait_does_not_dispatch(handoff, staged):
    with pytest.raises(RuntimeError, match="not ready"):
        handoff.finetune_gate.local(staged[0], False, False, 60, 12)
    assert not handoff.test_claims
    handoff.finetune_train.spawn.assert_not_called()


def test_wait_timeout_does_not_reserve_or_dispatch(handoff, staged, monkeypatch):
    monkeypatch.setattr(handoff.time, "monotonic", Mock(side_effect=[0, 3601]))
    with pytest.raises(TimeoutError, match="no GPU"):
        handoff.finetune_gate.local(staged[0], False, True, 60, 1)
    assert not handoff.test_claims
    handoff.finetune_train.spawn.assert_not_called()


def test_preflight_reports_existing_reservation_readonly(handoff, staged):
    save_final(staged)
    handoff.test_claims[staged[0]["output"]] = {"owner": "another", "state": "running"}
    result = handoff.finetune_gate.local(staged[0], True, False, 60, 12)
    assert not result["ready"] and result["blocked"]
    assert result["reservation"]["state"] == "running"
    handoff.finetune_train.spawn.assert_not_called()


@pytest.mark.parametrize("fails", [False, True])
def test_worker_stages_native_command_and_retains_ownership_on_failure(handoff, staged, monkeypatch, tmp_path, fails):
    save_final(staged)
    spec = staged[0]
    claim = handoff._claim_finetune(spec, handoff.test_claims)
    monkeypatch.setattr(handoff, "REMOTE_PAS", str(tmp_path / "container"))
    run = Mock(side_effect=RuntimeError("trainer failed") if fails else None)
    monkeypatch.setattr(handoff, "_run", run)
    if fails:
        with pytest.raises(RuntimeError, match="trainer failed"):
            handoff.finetune_train.local(spec, claim["owner"])
    else:
        handoff.finetune_train.local(spec, claim["owner"])
    argv, gl, inputs, outputs = run.call_args.args
    assert argv[1:4] == ["examples/duplo_inspection/twocam_ppo.py", "train", "--reward-mode"]
    assert gl == "egl" and inputs == spec["inputs"] and outputs == [spec["output"]]
    assert handoff.test_claims[spec["output"]]["state"] == ("failed" if fails else "complete")
    assert handoff.test_claims[spec["output"]]["function_call_id"] == "fc-worker"


def test_existing_output_or_missing_mesh_prevents_dispatch(handoff, staged):
    save_final(staged)
    output = staged[1] / Path(staged[0]["output"]).relative_to("artifacts")
    output.mkdir()
    result = handoff._finetune_snapshot(*staged)
    assert not result["ready"] and result["blocked"]
    output.rmdir()
    next(staged[1].rglob("arm.stl")).unlink()
    assert not handoff._finetune_snapshot(*staged)["ready"]


def test_entrypoint_uses_exact_native_command_and_all_inputs(handoff):
    handoff.finetune_gate.remote = Mock(return_value={"ready": False})
    handoff.finetune(preflight_only=True)
    spec, preflight, wait, _, _ = handoff.finetune_gate.remote.call_args.args
    assert preflight and not wait
    assert spec["command"] == (
        "examples/duplo_inspection/twocam_ppo.py train --reward-mode milestone "
        f"--student-checkpoint {handoff.FINETUNE_STUDENT} --output {handoff.FINETUNE_OUTPUT}"
    )
    assert all(path in spec["inputs"] for path in (*handoff.RIG_INPUTS, *handoff.ALWAYS_SYNC))
    assert spec["student_checkpoint"] in spec["inputs"] and spec["evaluation_path"] in spec["inputs"]


@pytest.mark.parametrize(
    "output",
    [
        "artifacts/duplo_inspection/twocam",
        "../artifacts/ppo",
        "/tmp/ppo",
        "artifacts/duplo_inspection/twocam/vision_student_rgb_noref_contact_h100_dec06/ppo",
    ],
)
def test_output_cannot_overwrite_or_nest_student_run(handoff, output):
    with pytest.raises(ValueError):
        handoff._finetune_spec(handoff.FINETUNE_STUDENT, output, 499, 48)


def test_same_invocation_reentry_stages_existing_output_but_same_owner_second_call_fails(
    handoff, staged, monkeypatch, tmp_path,
):
    save_final(staged)
    spec, root = staged
    claim = handoff._claim_finetune(spec, handoff.test_claims)
    monkeypatch.setattr(handoff, "REMOTE_PAS", str(tmp_path / "container"))
    run = Mock(side_effect=RuntimeError("preempted"))
    monkeypatch.setattr(handoff, "_run", run)
    with pytest.raises(RuntimeError, match="preempted"):
        handoff.finetune_train.local(spec, claim["owner"])
    (root / Path(spec["output"]).relative_to("artifacts")).mkdir()
    run.side_effect = None
    handoff.finetune_train.local(spec, claim["owner"])
    assert run.call_count == 2
    assert run.call_args.args[0][-3:] == ["--resume", "--run-owner", claim["owner"]]
    monkeypatch.setattr(handoff.modal, "current_function_call_id", lambda: "fc-other")
    with pytest.raises(RuntimeError, match="different invocation"):
        handoff.finetune_train.local(spec, claim["owner"])
    assert run.call_count == 2


def test_ppo_checkpoint_and_validation_batches_publish_before_full_sync_atomically(handoff, monkeypatch, tmp_path):
    monkeypatch.setattr(handoff, "REMOTE_PAS", str(tmp_path / "local"))
    monkeypatch.setattr(handoff, "VOLUME_MOUNT", str(tmp_path / "volume"))
    output = "artifacts/ppo"
    local = tmp_path / "local" / output
    local.mkdir(parents=True)
    files = {"model_0.pt": b"native optimizer state", "baseline_student.pt": b"frozen baseline", "run.json": b"{}"}
    for name, data in files.items():
        (local / name).write_bytes(data)
    batch = local / "validation/.batches/hash/0.json"
    batch.parent.mkdir(parents=True)
    batch.write_text('{"rows": [1]}')
    (local / "model_1.tmp").write_bytes(b"unfinished")
    marker = {"version": 1, "checkpoint": "model_0.pt", "files": {
        name: hashlib.sha256(data).hexdigest() for name, data in files.items()
    }}
    (local / ".ppo_commit.json").write_text(json.dumps(marker))
    handoff._stage_out([output], checkpoints_only=True)
    remote = tmp_path / "volume/ppo"
    assert json.loads((remote / ".ppo_commit.json").read_text()) == marker
    assert (remote / "model_0.pt").read_bytes() == files["model_0.pt"]
    assert (remote / batch.relative_to(local)).is_file()
    assert not (remote / "model_1.tmp").exists()
    handoff.test_volume.commit.assert_called_once()
    # Corrupt a newly announced model. A failed copy cannot advance the commit
    # pointer or leave a partially published native checkpoint behind.
    (local / "model_1.pt").write_bytes(b"partial")
    marker["checkpoint"] = "model_1.pt"
    marker["files"]["model_1.pt"] = hashlib.sha256(b"complete").hexdigest()
    (local / ".ppo_commit.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="changed before publication"):
        handoff._stage_out([output], checkpoints_only=True)
    assert json.loads((remote / ".ppo_commit.json").read_text())["checkpoint"] == "model_0.pt"
    assert not (remote / "model_1.pt").exists()
    assert not (remote / "model_1.pt.uploading").exists()
    handoff.test_volume.commit.assert_called_once()


@pytest.fixture
def wide_staged(handoff, staged):
    root = staged[1]
    spec = handoff._finetune_spec(
        "artifacts/duplo_inspection/twocam/student_wide_clock/model_499.pt",
        "artifacts/duplo_inspection/twocam/ppo_wide_clock", 499, 96,
        teacher_checkpoint="artifacts/duplo_inspection/twocam/teacher_wide/plate_checkpoint_000355.pt",
        references="artifacts/duplo_inspection/twocam/bank_wide/references.npz", progress_clock=True,
    )
    references = root / Path(spec["references"]).relative_to("artifacts")
    references.parent.mkdir(parents=True)
    references.write_bytes(b"exact wide reference bank")
    teacher = root / Path(spec["teacher_checkpoint"]).relative_to("artifacts")
    teacher.parent.mkdir(parents=True)
    torch.save({"bank_sha256": hashlib.sha256(references.read_bytes()).hexdigest()}, teacher)
    checkpoint, evaluation = save_final((spec, root))
    saved = torch.load(checkpoint, weights_only=True)
    saved["infos"]["progress_clock"] = True
    torch.save(saved, checkpoint)
    os.utime(evaluation, ns=(checkpoint.stat().st_mtime_ns + 1, checkpoint.stat().st_mtime_ns + 1))
    return spec, root


def test_wide_rig_uses_exact_inputs_and_reports_progress_clock_readonly(handoff, wide_staged):
    spec, root = wide_staged
    assert f"--teacher-checkpoint {spec['teacher_checkpoint']}" in spec["command"]
    assert f"--references {spec['references']}" in spec["command"]
    assert spec["teacher_checkpoint"] in spec["inputs"] and spec["references"] in spec["inputs"]
    assert handoff.RIG_INPUTS[1] not in spec["inputs"] and handoff.RIG_INPUTS[2] not in spec["inputs"]
    result = handoff.finetune_gate.local(spec, True, False, 60, 12)
    assert result["ready"]
    assert result["student"]["cases"] == 96 and result["student"]["progress_clock"] is True
    assert result["teacher_checkpoint"] == spec["teacher_checkpoint"]
    assert result["references"] == spec["references"]
    assert result["input_provenance"]["teacher_bank"] == "verified"
    assert not handoff.test_claims
    handoff.finetune_train.spawn.assert_not_called()
    handoff.test_volume.commit.assert_not_called()


def test_wide_rig_checks_recorded_student_input_digests(handoff, wide_staged):
    spec, root = wide_staged
    checkpoint = root / Path(spec["student_checkpoint"]).relative_to("artifacts")
    evaluation = root / Path(spec["evaluation_path"]).relative_to("artifacts")
    saved = torch.load(checkpoint, weights_only=True)
    for key, rel in (("bank_sha256", spec["references"]), ("teacher_sha256", spec["teacher_checkpoint"])):
        saved["infos"][key] = hashlib.sha256((root / Path(rel).relative_to("artifacts")).read_bytes()).hexdigest()
    torch.save(saved, checkpoint)
    os.utime(evaluation, ns=(checkpoint.stat().st_mtime_ns + 1, checkpoint.stat().st_mtime_ns + 1))
    result = handoff._finetune_snapshot(spec, root)
    assert result["ready"]
    assert result["input_provenance"]["checked_student_fields"] == ["bank_sha256", "teacher_sha256"]


@pytest.mark.parametrize("missing", ["teacher_checkpoint", "references"])
def test_wide_rig_preflight_requires_selected_input_files(handoff, wide_staged, missing):
    spec, root = wide_staged
    (root / Path(spec[missing]).relative_to("artifacts")).unlink()
    result = handoff._finetune_snapshot(spec, root)
    assert not result["ready"]
    assert f"Not committed yet: {spec[missing]}" in result["reasons"]


@pytest.mark.parametrize("expected", [None, False, True])
def test_legacy_checkpoint_defaults_to_no_progress_clock(handoff, staged, expected):
    save_final(staged)
    spec, root = staged
    if expected is not None:
        spec["expected_progress_clock"] = expected
    result = handoff._finetune_snapshot(spec, root)
    assert result["ready"] is (expected is not True)
    if expected is True:
        assert any("progress_clock" in reason for reason in result["reasons"])
    else:
        assert result["student"]["progress_clock"] is False


@pytest.mark.parametrize("defect", ["teacher_bank", "student_bank", "student_teacher", "clock", "report_clock"])
def test_wide_preflight_rejects_wrong_input_or_progress_contract(handoff, wide_staged, defect):
    spec, root = wide_staged
    checkpoint = root / Path(spec["student_checkpoint"]).relative_to("artifacts")
    evaluation = root / Path(spec["evaluation_path"]).relative_to("artifacts")
    if defect == "teacher_bank":
        teacher = root / Path(spec["teacher_checkpoint"]).relative_to("artifacts")
        torch.save({"bank_sha256": "another-bank"}, teacher)
    elif defect == "report_clock":
        report = json.loads(evaluation.read_text())
        report["progress_clock"] = False
        evaluation.write_text(json.dumps(report))
    else:
        saved = torch.load(checkpoint, weights_only=True)
        key = {"student_bank": "bank_sha256", "student_teacher": "teacher_sha256", "clock": "progress_clock"}[defect]
        saved["infos"][key] = False if defect == "clock" else "another-source"
        torch.save(saved, checkpoint)
    os.utime(evaluation, ns=(checkpoint.stat().st_mtime_ns + 1, checkpoint.stat().st_mtime_ns + 1))
    result = handoff._finetune_snapshot(spec, root)
    assert not result["ready"]
    expected = "progress_clock" if defect in ("clock", "report_clock") else "different" if defect.startswith("student_") else "exact reference bank"
    assert any(expected in reason for reason in result["reasons"])


def test_explicit_default_inputs_keep_legacy_command_identity_and_clock_expectation_is_gate_only(handoff):
    original = handoff._finetune_spec(handoff.FINETUNE_STUDENT, handoff.FINETUNE_OUTPUT, 499, 48)
    explicit = handoff._finetune_spec(
        handoff.FINETUNE_STUDENT, handoff.FINETUNE_OUTPUT, 499, 48,
        teacher_checkpoint=handoff.RIG_INPUTS[2], references=handoff.RIG_INPUTS[1], progress_clock=False,
    )
    assert explicit["command"] == original["command"]
    assert explicit["inputs"] == original["inputs"]
    assert explicit["expected_progress_clock"] is False


def test_entrypoint_threads_wide_inputs_and_clock_expectation_to_cpu_gate(handoff):
    handoff.finetune_gate.remote = Mock(return_value={"ready": False})
    handoff.finetune(
        preflight_only=True, expected_cases=96,
        teacher_checkpoint="artifacts/duplo_inspection/twocam/wide/teacher.pt",
        references="artifacts/duplo_inspection/twocam/wide/references.npz", progress_clock=True,
    )
    spec = handoff.finetune_gate.remote.call_args.args[0]
    assert spec["teacher_checkpoint"].endswith("wide/teacher.pt")
    assert spec["references"].endswith("wide/references.npz")
    assert spec["expected_progress_clock"] is True and spec["expected_cases"] == 96


def test_pending_finetune_uses_durable_calls_for_both_checkpoint_wait_and_training(handoff):
    gate = Mock(object_id="fc-gate")
    gate.get.return_value = {"function_call_id": "fc-ppo"}
    handoff.finetune_gate.spawn = Mock(return_value=gate)
    handoff.finetune(wait=True)
    _, preflight, wait, _, _ = handoff.finetune_gate.spawn.call_args.args
    assert wait and not preflight
    handoff.finetune_gate.remote.assert_not_called()
    gate.get.assert_called_once_with()
    handoff.modal.FunctionCall.from_id.assert_called_once_with("fc-ppo")
    handoff.modal.FunctionCall.from_id.return_value.get.assert_called_once_with()


def test_wide_pilot_has_a_separate_output_and_uses_the_physical_reward(handoff):
    import shlex

    handoff.finetune_gate.remote = Mock(return_value={"ready": False})
    handoff.finetune(student_checkpoint="artifacts/wide_run/model_0.pt", expected_iteration=0,
                     intermediate=True, pilot=True, preflight_only=True)
    spec = handoff.finetune_gate.remote.call_args.args[0]
    assert spec["output"] == "artifacts/wide_run_ppo_pilot_from0" and spec["intermediate"]
    cmd = shlex.split(spec["command"])
    assert cmd[cmd.index("--updates") + 1] == "16"
    assert cmd[cmd.index("--reward-mode") + 1] == "milestone"
    assert cmd[cmd.index("--test-cases") + 1] == "16"
