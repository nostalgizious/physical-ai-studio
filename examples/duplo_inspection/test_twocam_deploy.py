# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for physical observations, recurrent handoff and checkpoint selection."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
import torch
import twocam_checkpoint as checkpoints
import twocam_export
import twocam_rgb_replay
from twocam_deploy import Controller, ReplayConfig, replay, wrist_tensor
from twocam_deploy_contract import ACTION_CLIP, CTRL_HIGH, CTRL_LOW, DELTA_SCALE, JOINT_NAMES
from twocam_progress_clock import ProgressClock


class Recorder:
    hidden_size = 3
    contract = {"camera_every": 1}

    def __init__(self):
        self.steps = []
        self.action = np.array([[3.0, -3.0, 1.0, -1.0, 0.5, 0.0]], dtype=np.float32)

    def step(self, heightmap, wrist, proprio, clock, hidden):
        self.steps.append((proprio.copy(), clock.copy(), hidden.copy()))
        return self.action, hidden + 1


def test_handoff_limits_previous_applied_and_end_of_decision_clock():
    actor = Recorder()
    ctrl = Controller(actor)
    q = np.array([1.90, 0.2, -0.3, 0.4, -0.5, 0.9], dtype=np.float32)
    qdot = np.array([0.1, 0.2, 0.3, -0.1, -0.3, 0.6], dtype=np.float32)
    inputs = (np.zeros((1, 6, 64, 64), np.uint8), np.zeros((1, 3, 48, 64), np.uint8))
    with pytest.raises(RuntimeError, match="handoff"):
        ctrl.step_inputs(*inputs, q, qdot)
    ctrl.reset(q)
    clock = ProgressClock(1, "cpu")
    expected = q + np.clip(actor.action[0], -ACTION_CLIP, ACTION_CLIP) * np.asarray(DELTA_SCALE, np.float32)
    target = ctrl.step_inputs(*inputs, q, qdot)
    np.testing.assert_allclose(target, np.clip(expected, CTRL_LOW, CTRL_HIGH), atol=1e-7)
    np.testing.assert_allclose(ctrl.raw_target, expected)
    vec, feature, hidden = actor.steps[-1]
    np.testing.assert_array_equal(vec[0], np.r_[q, qdot * 0.3, q * 0])
    np.testing.assert_array_equal(feature, clock.features().numpy())
    np.testing.assert_array_equal(hidden, np.zeros_like(hidden))
    applied = (q + target) / 2
    ctrl.set_applied(applied)
    ctrl.step_inputs(*inputs, q, qdot)
    clock.update(torch.from_numpy(qdot[None]))
    vec, feature, hidden = actor.steps[-1]
    np.testing.assert_allclose(vec[0, 12:], (applied - q) / DELTA_SCALE)
    np.testing.assert_array_equal(feature, clock.features().numpy())
    np.testing.assert_array_equal(hidden, np.ones_like(hidden))
    ctrl.reset(q)
    np.testing.assert_array_equal(ctrl.step_inputs(*inputs, q, qdot), target)
    for left, right in zip(actor.steps[0], actor.steps[-1], strict=True):
        np.testing.assert_array_equal(left, right)
    actor.action[0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        ctrl.step_inputs(*inputs, q, qdot)
    with pytest.raises(RuntimeError, match="handoff"):
        ctrl.step_inputs(*inputs, q, qdot)


def test_wrist_area_resize_preserves_entire_rgb_frame_and_channel_order():
    image = np.zeros((72, 128, 3), np.uint8)
    image[:36, :64, 0] = 255
    image[36:, 64:, 2] = 127
    out = wrist_tensor(image)
    assert out.shape == (1, 3, 48, 64) and out.dtype == np.uint8
    np.testing.assert_array_equal(out[0, :, 2, 2], [255, 0, 0])
    np.testing.assert_array_equal(out[0, :, -2, -2], [0, 0, 127])
    with pytest.raises(ValueError, match="16:9"):
        wrist_tensor(np.zeros((480, 640, 3), np.uint8))


def test_deployment_joint_order_and_bounds_match_the_training_scene():
    scene = Path(__file__).resolve().parents[2] / "artifacts/duplo_inspection/twocam/plate_scene.xml"
    actuators = ElementTree.parse(scene).findall("./actuator/position")
    assert tuple(node.get("joint") for node in actuators) == JOINT_NAMES
    np.testing.assert_allclose(
        np.array([node.get("ctrlrange").split() for node in actuators], float).T, (CTRL_LOW, CTRL_HIGH)
    )


def test_replay_uses_calibrated_named_joints_timestamps_and_episode_resets(tmp_path, monkeypatch):
    camera_input = (np.zeros((1, 6, 64, 64), np.uint8), np.zeros((1, 3, 48, 64), np.uint8))
    monkeypatch.setattr(Controller, "images", lambda self, *rgb: camera_input)
    actor = Recorder()
    actor.action.fill(0)
    monkeypatch.setattr(twocam_export, "load_actor", lambda *args: actor)
    normalized = np.arange(6) * 5 + 10

    class Recorded:
        fps = 30
        episodes = {0: {"length": 6}, 1: {"length": 6}}
        info = {"features": {"observation.state": {"names": [name + ".pos" for name in reversed(JOINT_NAMES)]}}}

        def __init__(self, root, *, include_state):
            assert include_state
            self.rows = {
                (ep, frame): {"observation.state": (normalized + frame)[::-1]}
                for ep in self.episodes
                for frame in range(6)
            }

        def images(self, ep, frame, names):
            return dict.fromkeys(names), {"episode_timestamp_s": frame / self.fps}

        def close(self):
            pass

    monkeypatch.setattr(twocam_rgb_replay, "StudioRGB", Recorded)
    joint = {"normalized_points": [0, 100], "radian_points": [0, 1], "safe_rad": [0, 1], "max_velocity_rad_s": 1}
    calibration = tmp_path / "rig.json"
    calibration.write_text(json.dumps({"joint_calibration": dict.fromkeys(JOINT_NAMES, joint)}))
    checkpoint = tmp_path / "source.pt"
    checkpoint.write_bytes(b"test source")
    result = replay(ReplayConfig(tmp_path, checkpoint, backend="torch", hardware_config=calibration))
    assert result["episodes"] == [0, 1] and result["decisions"] == 6
    for first in (0, 3):
        positions, _, hidden = actor.steps[first]
        np.testing.assert_allclose(positions[0, :6], normalized * 0.01)
        np.testing.assert_array_equal(positions[0, 6:], 0)
        np.testing.assert_array_equal(hidden, 0)
        np.testing.assert_allclose(actor.steps[first + 1][0][0, 6:12], 0.09, atol=1e-6)


def test_prepare_uses_matching_run_and_complete_student_evaluation(tmp_path, monkeypatch):
    import wandb

    name = "vision_student_test"
    run_dir = f"artifacts/duplo_inspection/twocam/{name}"
    local_volume = tmp_path / "volume"
    source = local_volume / checkpoints.volume_path(run_dir)
    (source / "eval").mkdir(parents=True)
    identity = {"entity": "team", "project": "experiment", "run_id": "test123"}
    (source / "wandb_run.json").write_text(json.dumps(identity))
    rig = {"eval_envs": "96", "references": run_dir + "/bank.npz", "teacher_checkpoint": run_dir + "/teacher.pt"}
    run = SimpleNamespace(
        config={"log_dir": run_dir, "train_cfg": {"rig": rig}},
        entity="team",
        project="experiment",
        id="test123",
        path=("team", "experiment", "test123"),
    )
    monkeypatch.setattr(wandb, "Api", lambda **kwargs: SimpleNamespace(run=lambda _: run))
    for it, cases, success in ((50, 96, 0.50), (100, 96, 0.25), (150, 1, 1.0)):
        torch.save({"iter": it, "student_state_dict": {"test": torch.tensor(it)}}, source / f"model_{it}.pt")
        data = {"cases": cases, "rate": 1.0, "views_held_mean": 5.0, "complete_and_all_views_rate": success}
        (source / "eval" / f"eval_{it:05d}.json").write_text(json.dumps({"student": data}))
    monkeypatch.setattr(
        checkpoints, "modal_files", lambda remote: {p.name: {} for p in (local_volume / remote).iterdir()}
    )

    def download(remote, dest):
        path = local_volume / remote
        if path.is_dir():
            assert dest.is_dir()  # Modal needs an existing directory to preserve remote filenames.
            shutil.copytree(path, dest / path.name)
        else:
            shutil.copy(path, dest)

    monkeypatch.setattr(checkpoints, "download", download)
    monkeypatch.setattr(checkpoints, "export_actor", lambda checkpoint, output: output.mkdir(parents=True))
    result = checkpoints.prepare("team/experiment/test123", "best", tmp_path / "local")
    assert result["iteration"] == 50 and result["held_out_student"]["cases"] == 96
    assert Path(result["checkpoint"]).is_file()
    (source / "wandb_run.json").write_text(json.dumps({**identity, "run_id": "other"}))
    with pytest.raises(ValueError, match="run ID"):
        checkpoints.prepare("team/experiment/test123", "50", tmp_path / "local")
