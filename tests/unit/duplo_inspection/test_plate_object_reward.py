"""CPU checks for the target-object-only plate reward."""

import math

import pytest
import torch

from mjlab.tasks.duplo_grasp.plate_object_reward import score_plate_object_transition


DT = 0.08


def state(x: float = 0, angle: float = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor([[x, 0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]], dtype=torch.float64),
    )


def score(
    previous: tuple[torch.Tensor, torch.Tensor],
    current: tuple[torch.Tensor, torch.Tensor],
    reference_previous: tuple[torch.Tensor, torch.Tensor],
    reference_current: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return score_plate_object_transition(
        *previous, *current, *reference_previous, *reference_current, dt=DT
    )


def test_stationary_object_gets_no_motion_credit_when_reference_moves() -> None:
    fixed = state()
    scored = score(fixed, fixed, fixed, state(0.04))
    assert scored["object_motion_progress"].item() == pytest.approx(0, abs=1e-12)


def test_signed_motion_rewards_correct_direction_above_still_and_reverse() -> None:
    start, target = state(), state(0.04)
    correct = score(start, target, start, target)
    still = score(start, start, start, target)
    reverse = score(start, state(-0.04), start, target)
    assert correct["object_motion_progress"].item() > 0
    assert still["object_motion_progress"].item() == pytest.approx(0, abs=1e-12)
    assert reverse["object_motion_progress"].item() < 0


def test_stationary_reference_has_no_motion_progress_even_when_object_moves() -> None:
    fixed = state()
    scored = score(fixed, state(0.04), fixed, fixed)
    assert scored["object_motion_progress"].item() == pytest.approx(0, abs=1e-12)


def test_quaternion_sign_and_angular_direction_are_invariant_and_signed() -> None:
    start, target = state(), state(angle=0.2)
    reverse = score(start, state(angle=-0.2), start, target)
    correct = score(start, target, start, target)
    negated_target = (target[0], -target[1])
    negated_start = (start[0], -start[1])
    equivalent = score(negated_start, negated_target, negated_start, negated_target)
    assert correct["object_motion_progress"].item() > 0
    assert reverse["object_motion_progress"].item() < 0
    for key in ("object_orientation_error_rad", "object_motion_progress", "reward_rate"):
        torch.testing.assert_close(correct[key], equivalent[key])


def test_native_weighted_terms_add_to_rate_and_physical_step() -> None:
    start, target = state(), state(0.04, 0.2)
    scored = score(start, target, start, target)
    names = ("object_pose", "object_orientation_penalty", "object_motion_progress")
    torch.testing.assert_close(scored["object_pose_rate"], 6 * scored["object_pose_score"])
    torch.testing.assert_close(
        scored["object_orientation_penalty_rate"],
        -3 * scored["object_orientation_penalty"],
    )
    torch.testing.assert_close(
        scored["object_motion_progress_rate"], 4 * scored["object_motion_progress"]
    )
    torch.testing.assert_close(scored["reward_rate"], sum(scored[f"{n}_rate"] for n in names))
    torch.testing.assert_close(scored["reward_step"], sum(scored[f"{n}_step"] for n in names))
    torch.testing.assert_close(scored["reward_step"], scored["reward_rate"] * DT)
    assert not scored["object_failure"].item()


def test_object_only_cutoffs_and_unstable_state() -> None:
    start = state()
    at_limit = score(start, state(0.08, 0.5), start, start)
    assert not at_limit["object_failure"].item()
    beyond = score(start, state(0.081), start, start)
    assert beyond["object_failure"].item()
    unstable = score_plate_object_transition(*start, *start, *start, *start, stable=torch.tensor([False]))
    assert unstable["object_failure"].item()
    assert unstable["reward_step"].item() == 0
    malformed = score(start, (torch.tensor([[float("nan"), 0.0, 0.0]]), start[1]), start, start)
    assert malformed["object_failure"].item()
    assert torch.isfinite(malformed["reward_step"]).all()
