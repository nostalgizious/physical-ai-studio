# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Verify the deployed camera student's reference isolation and sequence contract."""

# ruff: file-ignore[implicit-namespace-package, undocumented-public-function, missing-type-function-argument, missing-return-type-undocumented-public-function, magic-value-comparison, assert, import-outside-top-level]
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from plate_student import (
    DeploymentState,
    RawCameraController,
    RecurrentCameraStudent,
    encoder_observation,
    infer_action,
    split_episodes,
)


def actor() -> RecurrentCameraStudent:
    torch.manual_seed(3)
    return RecurrentCameraStudent(7, torch.full((6,), -2.0), torch.full((6,), 2.0), hidden=12, chunk_steps=16).eval()


class MeasuredExtractor:
    """Controlled camera detector outputs for deployment gate regression tests."""

    def __init__(self, *, visible: bool = True, ambiguous: bool = False) -> None:
        """Configure visible and ambiguous camera evidence."""
        self.visible, self.ambiguous = visible, ambiguous
        self.target = None

    @staticmethod
    def jaw_midpoint(joints: np.ndarray) -> np.ndarray:
        """Return a measured hover above the synthetic surface."""
        return np.r_[joints[:2], 0.08]

    @staticmethod
    def cue_from_joints(joints: np.ndarray) -> np.ndarray:
        """Derive a new XY cue from encoders.

        Returns:
            Synthetic measured XY.
        """
        return joints[:2]

    def features(self, _packet: dict, color: str | None, cue: np.ndarray, joints: np.ndarray) -> np.ndarray:
        """Produce controlled measured target evidence.

        Returns:
            Seven sensor features.
        """
        assert color is None
        if self.visible:
            self.target = SimpleNamespace(xyz=np.r_[cue, 0.02], confidence=1.0, support=30)
        return np.r_[cue, joints[:5]].astype(np.float32)

    def reset(self) -> None:
        """Clear the previous measured object identity."""
        self.target = None


def test_absolute_chunks_respect_hardware_bounds_and_carry_memory():
    model = actor()
    with torch.no_grad():
        model.commands.weight.normal_(std=0.2)
    camera, encoders = torch.ones(2, 5, 7), torch.zeros(2, 5, 12)
    whole, logits, _ = model(camera, encoders)
    first, _, memory = model(camera[:, :2], encoders[:, :2])
    second, _, _ = model(camera[:, 2:], encoders[:, 2:], memory)
    torch.testing.assert_close(whole, torch.cat((first, second), dim=1))
    assert whole.shape == (2, 5, 16, 6)
    assert logits.shape == (2, 5)
    assert torch.all(whole >= -2)
    assert torch.all(whole <= 2)
    reset_memory, _, _ = model(camera[:, 2:], encoders[:, 2:])
    assert not torch.allclose(second, reset_memory)


def test_counterfactual_reference_bank_cannot_change_deployment(tmp_path, monkeypatch):
    import plate_student

    def forbidden_harness(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Deployment attempted to query a teacher or physical environment")

    monkeypatch.setattr(plate_student, "make_env", forbidden_harness)
    monkeypatch.setattr(plate_student, "teacher_action", forbidden_harness)
    model = actor()
    with torch.no_grad():
        model.commands.weight.normal_(std=0.2)
    camera = np.full((1, 7), 0.2, dtype=np.float32)
    joints, velocity = np.full((1, 6), 0.1, dtype=np.float32), np.zeros((1, 6), dtype=np.float32)
    reference_path = tmp_path / "references.npz"
    np.savez(reference_path, controls=np.zeros((3, 20, 4, 6)), phase=np.full((3, 21), "approach"))
    baseline, _ = infer_action(model, camera, joints, velocity, DeploymentState())
    # Scatter commands, clips, phases, lengths and object reference positions.
    # Deployment has no reference-bank argument and opens no reference file.
    np.savez(
        reference_path,
        controls=np.random.default_rng(2).normal(size=(19, 8, 4, 6)),
        phase=np.full((19, 9), "handoff"),
        qpos=np.full((19, 9, 13), 1000),
    )
    changed, _ = infer_action(model, camera, joints, velocity, DeploymentState())
    np.testing.assert_array_equal(baseline, changed)
    reference_path.unlink()
    absent, _ = infer_action(model, camera, joints, velocity, DeploymentState())
    np.testing.assert_array_equal(baseline, absent)
    assert set(inspect.signature(model.forward).parameters) == {"camera", "encoders", "memory"}
    assert not any("reference" in name or "nominal" in name or "phase" in name for name in model.state_dict())


def test_encoders_exclude_objects_and_reject_nonfinite_measurements():
    q, v = np.zeros((2, 6)), np.ones((2, 6))
    assert encoder_observation(q, v).shape == (2, 12)
    with pytest.raises(ValueError, match="6"):
        encoder_observation(np.zeros((2, 48)), np.zeros((2, 48)))
    q[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        encoder_observation(q, v)


def test_completion_holds_the_previous_actually_issued_target():
    model = actor()
    with torch.no_grad():
        model.completion.weight.zero_()
        model.completion.bias.fill_(20)
    state = DeploymentState()
    camera = np.zeros((1, 7), dtype=np.float32)
    joints = np.zeros((1, 6), dtype=np.float32)
    first, _ = infer_action(model, camera, joints, joints, state, completion_streak=2)
    second, _ = infer_action(model, camera + 2, joints + 1, joints, state, completion_streak=2)
    np.testing.assert_array_equal(second, np.broadcast_to(first[:, -1:], second.shape))
    assert state.stopped.all()


def test_split_prevents_placement_and_layout_identity_leakage():
    episodes = [
        {"placement_id": "a", "layout_seed": 1},
        {"placement_id": "a", "layout_seed": 2},
        {"placement_id": "b", "layout_seed": 2},
        {"placement_id": "c", "layout_seed": 3},
        {"placement_id": "d", "layout_seed": 4},
    ]
    train, valid, metadata = split_episodes(episodes, 0.3, 12)
    assert train
    assert valid
    assert set(metadata["train_placements"]).isdisjoint(metadata["validation_placements"])
    assert set(metadata["train_layouts"]).isdisjoint(metadata["validation_layouts"])
    assert {0, 1, 2} <= set(train) or {0, 1, 2} <= set(valid)


def test_raw_camera_loss_holds_last_command_and_freezes_memory():
    model = actor()
    controller = RawCameraController(model, [MeasuredExtractor()])
    packet = {
        "depth": np.ones((1, 2, 4, 4), dtype=np.float32),
        "depth_rgb": np.ones((1, 2, 4, 4, 3), dtype=np.uint8) * 100,
        "wrist_rgb": np.ones((1, 4, 4, 3), dtype=np.uint8) * 100,
    }
    joints = np.ones((1, 6), dtype=np.float32) * 0.1
    first, _ = controller.act(packet, joints, joints * 0)
    memory = controller.state.memory.clone()
    cue = controller.extractors[0].student_initial_cue.copy()
    blackout = {
        "depth": packet["depth"] * np.nan,
        "depth_rgb": packet["depth_rgb"] * 0,
        "wrist_rgb": packet["wrist_rgb"] * 0,
    }
    hold, probability = controller.act(blackout, joints + 1, joints * 0)
    np.testing.assert_array_equal(hold, np.broadcast_to(first[:, -1:], hold.shape))
    torch.testing.assert_close(memory, controller.state.memory)
    np.testing.assert_array_equal(cue, controller.extractors[0].student_initial_cue)
    assert probability[0] == 0
    assert not controller.sensor_available[0]
    saturated = {"depth": np.zeros_like(packet["depth"]), "depth_rgb": packet["depth_rgb"],
                 "wrist_rgb": np.full_like(packet["wrist_rgb"], 255)}
    hold, probability = controller.act(saturated, joints - 0.5, joints * 0)
    np.testing.assert_array_equal(hold, np.broadcast_to(first[:, -1:], hold.shape))
    assert probability[0] == 0
    torch.testing.assert_close(memory, controller.state.memory)


def test_initial_blackout_holds_measured_joint_targets():
    controller = RawCameraController(actor(), [MeasuredExtractor(visible=False)])
    packet = {
        "depth": np.full((1, 2, 4, 4), np.nan, dtype=np.float32),
        "wrist_rgb": np.zeros((1, 4, 4, 3), dtype=np.uint8),
    }
    joints = np.full((1, 6), 0.3, dtype=np.float32)
    hold, _ = controller.act(packet, joints, joints * 0)
    np.testing.assert_array_equal(hold, np.broadcast_to(joints[:, None], hold.shape))
    assert controller.status[0] == "reacquire_hover"


@pytest.mark.parametrize("ambiguous", [False, True])
def test_missing_or_ambiguous_initial_target_requires_explicit_reacquisition(ambiguous):
    extractor = MeasuredExtractor(visible=ambiguous, ambiguous=ambiguous)
    controller = RawCameraController(actor(), [extractor])
    packet = {"depth": np.ones((1, 2, 4, 4)), "wrist_rgb": np.ones((1, 4, 4, 3)) * 100}
    joints = np.full((1, 6), 0.2, dtype=np.float32)
    first, _ = controller.act(packet, joints, joints * 0)
    second, _ = controller.act(packet, joints + 0.2, joints * 0)
    np.testing.assert_array_equal(first, np.broadcast_to(joints[:, None], first.shape))
    np.testing.assert_array_equal(first, second)
    assert controller.status[0] == "reacquire_hover"
    assert not controller.acquired[0]


def test_new_hover_retry_discards_identity_memory_and_old_servo_history():
    extractor = MeasuredExtractor()
    controller = RawCameraController(actor(), [extractor])
    packet = {"depth": np.ones((1, 2, 4, 4)), "wrist_rgb": np.ones((1, 4, 4, 3)) * 100}
    joints = np.full((1, 6), 0.2, dtype=np.float32)
    controller.act(packet, joints, joints * 0)
    assert controller.acquired[0]
    assert controller.state.memory is not None
    controller.reset_for_hover(joints + 0.1)
    assert not controller.acquired[0]
    assert controller.state.memory is None
    assert controller.state.last_issued is None
    assert extractor.target is None
    assert not hasattr(extractor, "student_initial_cue")
    controller.act(packet, joints + 0.1, joints * 0)
    np.testing.assert_array_equal(extractor.student_initial_cue, (joints + 0.1)[0, :2])
    assert controller.acquired[0]
