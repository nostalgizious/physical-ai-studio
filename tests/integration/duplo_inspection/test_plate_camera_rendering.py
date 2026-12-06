# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Real six-object RGB/depth acquisition, identity, and episode isolation checks.

Run with MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 and
PYTHONPATH=examples/duplo_inspection using the MuJoCo-enabled interpreter.
"""

# ruff: file-ignore[implicit-namespace-package, magic-value-comparison, assert]

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from examples.duplo_inspection.plate_scene import sample_layout
from examples.duplo_inspection.plate_vision import FEATURE_DIM, PlateCameras, augment

_SCENE = Path(__file__).resolve().parents[3] / "artifacts/duplo_inspection/plate/scene.xml"
# FK gives an initial measured hover at (.235, 0, .087), independently of layout.
_JOINTS = np.array([0.10940166, -0.92905451, 0.94979010, 0.83579908, 1.71876634, 0.56])


@pytest.fixture
def cameras() -> Iterator[PlateCameras]:
    """Reuse a real EGL camera rig for each isolated test.

    Yields:
        A persistent camera rig with no shared tracker history.
    """
    if not _SCENE.is_file():
        pytest.skip("Generate the six-brick plate scene before running camera integration tests")
    with PlateCameras(_SCENE) as rig:
        yield rig


def _capture(rig: PlateCameras, seed: int, slot: int, yaw: float = 0) -> tuple[dict, object, np.ndarray]:
    target = np.array([0.235, 0, 0.0096, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    layout = sample_layout(target, seed, target_slot=slot)
    qpos = np.r_[_JOINTS, layout.poses.ravel()]
    return rig.capture(qpos, layout.colors), layout, qpos


@pytest.mark.parametrize("slot", [0, 1, 2, 3, 4, 5])
def test_auto_target_color_from_measured_hover_and_pixels(cameras: PlateCameras, slot: int) -> None:
    """All inventory appearances are inferred near the measured starting jaws."""
    raw, layout, qpos = _capture(cameras, 3100 + slot, slot)
    extractor = cameras.make_extractor()
    cue = extractor.cue_from_joints(_JOINTS)
    values = extractor.features(raw, None, cue, _JOINTS)
    assert values.shape == (FEATURE_DIM,)
    assert np.isfinite(values).all()
    assert extractor.color == layout.colors[0]
    assert extractor.target is not None
    assert np.linalg.norm(extractor.target.xyz[:2] - qpos[6:8]) < 0.010


@pytest.mark.parametrize("yaw", [0, np.pi])
def test_white_target_with_marked_or_unmarked_side(cameras: PlateCameras, yaw: float) -> None:
    """A white target remains visible when the one printed face points away."""
    raw, _layout, _qpos = _capture(cameras, 3701, 5, yaw)
    extractor = cameras.make_extractor()
    extractor.features(raw, None, extractor.cue_from_joints(_JOINTS), _JOINTS)
    assert extractor.color == "white_checker"
    assert extractor.target is not None
    assert np.linalg.norm(extractor.target.xyz[:2] - [0.235, 0]) < 0.010


def test_identical_images_distinct_red_cues_and_independent_histories(cameras: PlateCameras) -> None:
    """The selected red identity follows measured cue and cannot leak across envs."""
    raw, layout, _qpos = _capture(cameras, 4137, 0)
    red_positions = [pose[:2] for pose, color in zip(layout.poses, layout.colors, strict=True) if color == "red"]
    estimates = []
    for cue in red_positions:
        extractor = cameras.make_extractor()
        # The packet is literally unchanged in all counterfactual queries.
        extractor.features(raw, "red", cue, _JOINTS)
        assert extractor.target is not None
        estimates.append(extractor.target.xyz[:2].copy())
        assert np.linalg.norm(estimates[-1] - cue) < 0.012
    assert np.linalg.norm(estimates[0] - estimates[1]) > 0.020
    blank = cameras.make_extractor()
    blank.features(augment(raw, "blackout"), None, red_positions[0], _JOINTS)
    assert blank.target is None
    with pytest.raises(ValueError, match="single environment"):
        blank.features({key: np.stack([value, value]) for key, value in raw.items()}, None, red_positions[0], _JOINTS)


def test_packet_truth_metadata_and_live_renderer_state_cannot_change_encoding(cameras: PlateCameras) -> None:
    """Only supplied pixels, calibration, measured cue, and encoders affect policy features."""
    raw, _layout, qpos = _capture(cameras, 4843, 3)
    cue = cameras.make_extractor().cue_from_joints(_JOINTS)
    expected = cameras.make_extractor().features(raw, None, cue, _JOINTS)
    raw["qpos"] = qpos + 100
    raw["target_body_id"] = np.array([999])
    cameras.data.qpos[:] = qpos + 0.1
    actual = cameras.make_extractor().features(raw, None, cue, _JOINTS)
    np.testing.assert_array_equal(expected, actual)


def test_blackout_retains_decaying_track_and_reset_discards_it(cameras: PlateCameras) -> None:
    """Dropout exposes stale confidence rather than silently reacquiring another red."""
    raw, _layout, _qpos = _capture(cameras, 4173, 0)
    extractor = cameras.make_extractor()
    cue = extractor.cue_from_joints(_JOINTS)
    first = extractor.features(raw, None, cue, _JOINTS)
    lost = extractor.features(augment(raw, "blackout"), None, cue, _JOINTS)
    np.testing.assert_array_equal(first[257:260], lost[257:260])
    assert 0 < lost[256] < first[256]
    assert lost[265] == 0
    assert lost[266] > 0
    extractor.reset()
    empty = extractor.features(augment(raw, "blackout"), None, cue, _JOINTS)
    np.testing.assert_array_equal(empty, np.zeros(FEATURE_DIM))


def test_empty_orange_plate_and_robot_cannot_acquire_yellow_or_white(cameras: PlateCameras) -> None:
    """Geometric range excludes the plate and robot even when colors overlap."""
    raw, layout, qpos = _capture(cameras, 5319, 3)
    poses = qpos[6:].reshape(6, 7)
    poses[:, :2] = [0.8, 0.8]
    raw = cameras.capture(qpos, layout.colors)
    for color in (None, "yellow", "white_checker"):
        extractor = cameras.make_extractor()
        values = extractor.features(raw, color, extractor.cue_from_joints(_JOINTS), _JOINTS)
        assert extractor.target is None
        assert not values[336:].any()


def test_batch_matches_single_capture(cameras: PlateCameras) -> None:
    """Render buffers and display appearances do not mix across batch members."""
    _raw, first, q1 = _capture(cameras, 6451, 0)
    _raw, second, q2 = _capture(cameras, 6452, 5)
    batch = cameras.capture(np.stack([q1, q2]), [first.colors, second.colors])
    for index, (qpos, layout) in enumerate(((q1, first), (q2, second))):
        single = cameras.capture(qpos, layout.colors)
        for key, image in single.items():
            np.testing.assert_array_equal(batch[key][index], image)


@pytest.mark.parametrize("slot", [0, 3])
def test_identity_survives_open_close_lift_and_regrasp(cameras: PlateCameras, slot: int) -> None:
    """Changing jaw opening cannot predict spurious target motion toward another red."""
    source = _SCENE.parent.parent / "multiview/references.npz"
    if not source.is_file():
        pytest.skip("The measured reference rollout is needed for long-track regression")
    with np.load(source, allow_pickle=False) as bank:
        poses = bank["qpos"][15, : int(bank["lengths"][15]) : 4].copy()
    layout = sample_layout(poses[0, 6:13], 2001, target_slot=slot)
    extractor = cameras.make_extractor()
    cue = extractor.cue_from_joints(poses[0, :6])
    errors = []
    for pose in poses:
        # True scene poses are confined to capture and the assertion below.
        packet = cameras.capture(np.r_[pose, layout.poses[1:].ravel()], layout.colors)
        values = extractor.features(packet, None, cue, pose[:6])
        assert extractor.target is not None
        assert values[265] == 1
        errors.append(np.linalg.norm(extractor.target.xyz - pose[6:9]))
    assert max(errors) < 0.030
    assert np.quantile(errors, 0.95) < 0.020
