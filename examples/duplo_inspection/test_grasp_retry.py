# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Focused CPU tests for the measured grasp/retry contract."""

from grasp_retry import GraspRetryProtocol


def sample(t, z, *, fixed=False, moving=False, table=False, phase="lift_0"):
    return {
        "time_s": t,
        "brick_pos_m": [0.23, 0.0, z],
        "forceful_contacts": {"fixed_jaw": fixed, "moving_jaw": moving, "table": table},
        "phase": phase,
    }


def test_failed_lift_requires_supported_settle_and_explicit_fresh_retry():
    protocol = GraspRetryProtocol(max_attempts=2)
    assert protocol.start_attempt(sample(0.0, 0.020, table=True, phase="approach_0")) == 1
    protocol.observe(sample(0.10, 0.021, fixed=True, moving=True, table=True))
    protocol.observe(sample(0.30, 0.019))
    status = protocol.finish_attempt()
    assert status["state"] == "await_support"
    assert not protocol.request_retry({"command": "retry_grasp", "request_id": "too-soon", "attempt_id": 1})["accepted"]
    protocol.observe(sample(0.40, 0.020, fixed=True, table=True, phase="recover"))
    assert protocol.status()["state"] == "recover"
    for i in range(12):
        protocol.observe(sample(0.50 + i * 0.02, 0.020, table=True, phase="settle"))
    assert protocol.status()["state"] == "retry_available"
    assert (
        protocol.request_retry({"command": "retry_grasp", "request_id": "stale", "attempt_id": 0})["reason"]
        == "stale_attempt_id"
    )
    decision = protocol.request_retry({"command": "retry_grasp", "request_id": "vla-1", "attempt_id": 1})
    assert decision["accepted"] and decision["attempt_id"] == 2
    assert not protocol.request_retry({"command": "retry_grasp", "request_id": "vla-1", "attempt_id": 1})["accepted"]
    assert protocol.events[0]["outcome"] == "failed_lift"
    assert protocol.events[0]["retry_request_id"] == "vla-1"


def test_sideways_start_success_requires_sustained_bilateral_lift():
    protocol = GraspRetryProtocol()
    protocol.start_attempt(sample(0.0, 0.011, table=True, phase="approach"))
    # Clearance is relative to the observed sideways pose, not an upright height.
    for i in range(12):
        protocol.observe(sample(0.10 + i * 0.02, 0.061, fixed=True, moving=True))
    assert protocol.finish_attempt()["state"] == "success"
    assert protocol.status()["lift_evidence_s"] >= 0.20
    assert not protocol.request_retry({"command": "retry_grasp", "request_id": "bad", "attempt_id": 1})["accepted"]
    # A deliberate supported release after a successful lift retains success.
    protocol.observe(sample(0.40, 0.011, table=True, phase="release_0"))
    assert protocol.status()["state"] == "success"
    assert protocol.events[0]["outcome"] == "success"


def test_interrupted_or_one_jaw_lift_fails_and_exhaustion_blocks_retry():
    protocol = GraspRetryProtocol(max_attempts=1)
    protocol.start_attempt(sample(0.0, 0.025, table=True))
    for i in range(8):
        protocol.observe(sample(0.02 + i * 0.02, 0.080, fixed=True, moving=True))
    protocol.observe(sample(0.18, 0.080, fixed=True))
    for i in range(8):
        protocol.observe(sample(0.20 + i * 0.02, 0.080, fixed=True, moving=True))
    assert protocol.finish_attempt()["state"] == "await_support"
    protocol.observe(sample(0.40, 0.025, table=True, phase="recover"))
    assert protocol.status()["state"] == "exhausted"
    assert protocol.events[0]["outcome"] == "failed_lift"
    assert (
        protocol.request_retry({"command": "retry_grasp", "request_id": "vla", "attempt_id": 1})["reason"]
        == "exhausted"
    )


def test_release_phase_cannot_be_finished_as_a_failed_lift():
    protocol = GraspRetryProtocol()
    protocol.start_attempt(sample(0.0, 0.020, table=True, phase="approach"))
    protocol.observe(sample(0.10, 0.020, table=True, phase="release_0"))
    try:
        protocol.finish_attempt()
    except RuntimeError as error:
        assert "commanded lift" in str(error)
    else:
        raise AssertionError("A planned release was classified as a grasp attempt")
    assert protocol.events[0]["outcome"] == "in_progress"


def test_a_drop_at_the_end_of_a_previously_successful_lift_fails():
    protocol = GraspRetryProtocol()
    protocol.start_attempt(sample(0.0, 0.012, table=True))
    for i in range(14):
        protocol.observe(sample(0.06 + i * 0.02, 0.08, fixed=True, moving=True))
    assert protocol.status()["state"] == "success"
    protocol.observe(sample(0.35, 0.018, table=True))
    assert protocol.finish_attempt()["state"] != "success"
    assert protocol.events[-1]["outcome"] == "failed_lift"


def test_a_block_sliding_at_constant_height_is_unsettled():
    protocol = GraspRetryProtocol()
    protocol.start_attempt(sample(0.0, 0.02, table=True))
    protocol.finish_attempt(sample(0.1, 0.02, table=True))
    for i in range(30):
        moving = sample(0.12 + 0.02 * i, 0.02, table=True, phase="recover")
        moving["brick_pos_m"][0] += 0.003 * i
        protocol.observe(moving)
    assert protocol.status()["state"] == "await_support"
