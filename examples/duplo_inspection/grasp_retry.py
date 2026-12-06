# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Measured grasp outcome and explicit VLA retry gate for the Duplo trial.

The protocol only interprets observations and authorizes attempts. Robot motion
and camera inspection remain the caller's responsibility. A retry decision is
an instruction to begin a new attempt from the latest observed pose, never an
actuator command. The caller may hand off a stable hover to the VLA only after
the separate six-view inspection succeeds; a grasp success alone is insufficient.
"""

from __future__ import annotations

from math import dist, isfinite


def retry_decision(command: dict, attempt: int, state: str, seen: set[str]) -> str:
    """Authorize a unique request for the current, supported attempt."""
    request_id = command.get("request_id")
    if command.get("command") != "retry_grasp" or not isinstance(request_id, str) or not request_id:
        return "invalid_command"
    if request_id in seen:
        return "duplicate_request"
    seen.add(request_id)
    if command.get("attempt_id") != attempt:
        return "stale_attempt_id"
    return "authorized" if state == "retry_available" else state


class GraspRetryProtocol:
    """Require sustained physical lift evidence and a safe supported retry."""

    def __init__(
        self,
        max_attempts: int = 3,
        lift_clearance_m: float = 0.045,
        lift_hold_s: float = 0.20,
        settle_hold_s: float = 0.20,
        settle_motion_m: float = 0.004,
    ) -> None:
        if max_attempts < 1 or min(lift_clearance_m, lift_hold_s, settle_hold_s, settle_motion_m) <= 0:
            raise ValueError("Attempt budget and physical thresholds must be positive")
        self.max_attempts = max_attempts
        self.lift_clearance_m = lift_clearance_m
        self.lift_hold_s = lift_hold_s
        self.settle_hold_s = settle_hold_s
        self.settle_motion_m = settle_motion_m
        self.events: list[dict] = []
        self._attempt_id = 0
        self._active = False
        self._finished = False
        self._succeeded = False
        self._start_z: float | None = None
        self._last: dict | None = None
        self._lift_start: float | None = None
        self._lift_command_seen = False
        self._best_lift_s = 0.0
        self._settle_samples: list[tuple[float, tuple[float, ...]]] = []
        self._request_ids: set[str] = set()

    @staticmethod
    def _sample(observation: dict) -> dict:
        contacts = observation["forceful_contacts"]
        position = observation["brick_pos_m"]
        sample = {
            "time_s": float(observation["time_s"]),
            "block_center_z_m": float(position[2]),
            "brick_pos_m": tuple(float(x) for x in position),
            "fixed_jaw": bool(contacts["fixed_jaw"]),
            "moving_jaw": bool(contacts["moving_jaw"]),
            "table": bool(contacts["table"]),
            "phase": str(observation["phase"]),
        }
        if len(sample["brick_pos_m"]) != 3 or not all(isfinite(x) for x in (sample["time_s"], *sample["brick_pos_m"])):
            raise ValueError("Observation time and 3D block position must be finite")
        return sample

    def start_attempt(self, observation: dict) -> int:
        """Start the initial attempt, or one already authorized by request_retry."""
        if self._active or (self.events and self._start_z is not None):
            raise RuntimeError("An attempt is already active or has not been authorized")
        if self._attempt_id == 0:
            self._attempt_id = 1
        sample = self._sample(observation)
        self._start_z = sample["block_center_z_m"]
        self._active = True
        self._finished = False
        self._succeeded = False
        self._last = None
        self._lift_start = None
        self._lift_command_seen = False
        self._best_lift_s = 0.0
        self._settle_samples = []
        self.events.append({
            "attempt_id": self._attempt_id,
            "start_z_m": self._start_z,
            "samples": [],
            "outcome": "in_progress",
        })
        self.observe(observation)
        return self._attempt_id

    def observe(self, observation: dict) -> dict:
        """Consume one ordered physical sample, including settling after a failed lift."""
        if not self._active and not self._finished:
            raise RuntimeError("Start an attempt before observing")
        sample = self._sample(observation)
        if self._last is not None and sample["time_s"] <= self._last["time_s"]:
            raise ValueError("Observation timestamps must increase")
        self._last = sample
        self.events[-1]["samples"].append(sample)
        relative_lift = sample["block_center_z_m"] - self._start_z
        if self._active and sample["phase"].startswith("lift"):
            self._lift_command_seen = True
        lift_evidence = (
            sample["phase"].startswith("lift")
            and relative_lift >= self.lift_clearance_m
            and sample["fixed_jaw"]
            and sample["moving_jaw"]
            and not sample["table"]
        )
        if self._active and lift_evidence:
            if self._lift_start is None:
                self._lift_start = sample["time_s"]
            self._best_lift_s = max(self._best_lift_s, sample["time_s"] - self._lift_start)
            self._succeeded = sample["time_s"] - self._lift_start >= self.lift_hold_s - 1e-9
            self.events[-1]["outcome"] = "success" if self._succeeded else "in_progress"
        else:
            self._lift_start = None
            if self._active:
                self._succeeded = False
                self.events[-1]["outcome"] = "in_progress"

        supported_and_free = sample["table"] and not sample["fixed_jaw"] and not sample["moving_jaw"]
        if self._finished and not self._succeeded and supported_and_free:
            position = sample["brick_pos_m"]
            if any(dist(position, p) > self.settle_motion_m for _, p in self._settle_samples):
                self._settle_samples.clear()
            self._settle_samples.append((sample["time_s"], position))
            while len(self._settle_samples) > 1 and self._settle_samples[1][0] < sample["time_s"] - self.settle_hold_s:
                self._settle_samples.pop(0)
        else:
            self._settle_samples = []
        return self.status()

    def finish_attempt(self, observation: dict | None = None) -> dict:
        """Close the commanded lift. A planned release is never a failed attempt."""
        if not self._active:
            raise RuntimeError("No active attempt to finish")
        if observation is not None:
            sample = self._sample(observation)
            if sample["time_s"] > self._last["time_s"]:
                self.observe(observation)
        if not self._lift_command_seen:
            raise RuntimeError("A commanded lift must be observed before finishing a grasp attempt")
        self._active = False
        self._finished = True
        if not self._succeeded:
            self.events[-1]["outcome"] = "failed_lift"
        return self.status()

    def status(self) -> dict:
        """Actionable state for the VLA and human evaluator."""
        if self._attempt_id == 0:
            state, action = "ready_to_attempt", "start_grasp"
        elif self._start_z is None:
            state, action = "ready_to_attempt", "start_grasp"
        elif self._active:
            state, action = ("success", "continue_inspection") if self._succeeded else ("in_progress", "finish_lift")
        elif self._succeeded:
            state, action = "success", "continue_inspection"
        elif not self._last["table"]:
            state, action = "await_support", "recover_object_to_table"
        elif self._last["fixed_jaw"] or self._last["moving_jaw"]:
            state, action = "recover", "open_jaws_on_supported_object"
        elif self._attempt_id >= self.max_attempts:
            state, action = "exhausted", "stop_and_report"
        elif self._settled():
            state, action = "retry_available", "await_vla_retry_grasp"
        else:
            state, action = "await_support", "wait_for_supported_settle"
        return {
            "state": state,
            "attempt_id": self._attempt_id or None,
            "attempts_remaining": self.max_attempts - self._attempt_id,
            "retry_available": state == "retry_available",
            "next_action": action,
            "relative_lift_m": None if self._last is None else self._last["block_center_z_m"] - self._start_z,
            "lift_evidence_s": self._best_lift_s,
            "settled_s": self._settle_samples[-1][0] - self._settle_samples[0][0] if self._settle_samples else 0.0,
        }

    def _settled(self) -> bool:
        samples = self._settle_samples
        return bool(samples and samples[-1][0] - samples[0][0] >= self.settle_hold_s - 1e-9)

    def request_retry(self, command: dict) -> dict:
        """Authorize only a fresh, explicit VLA retry for this failed attempt."""
        reason = retry_decision(command, self._attempt_id, self.status()["state"], self._request_ids)
        if reason == "authorized":
            old_attempt = self._attempt_id
            self._attempt_id += 1
            self._start_z = None
            self._finished = False
            self._last = None
            self._settle_samples = []
            self.events[-1]["retry_request_id"] = command["request_id"]
            return {
                "accepted": True,
                "reason": "authorized",
                "previous_attempt_id": old_attempt,
                "attempt_id": self._attempt_id,
                "status": self.status(),
            }
        return {"accepted": False, "reason": reason, "status": self.status()}
