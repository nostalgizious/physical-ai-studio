# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Robot-computable progress clock for the reference-free camera student.

Without the reference, a student that holds an inspection view sees the same
inputs every decision. The state-timed teacher's label switches from "hold" to
"move on" once the arm has been still for ``hold_dwell_decisions`` (3), so the
student learns the average of the two, which is to stay. This clock fills the
student's ``clock`` slot (66 inputs, zero for ``--no-reference``) with signals
any controller can compute from its own joint encoders, in sim and on the SO-101:

* ``still``: consecutive decisions with every arm joint (0-4) slower than
  ``STILL_RAD_S``, the arm threshold the teacher's state progress uses
* ``holds``: completed still runs of at least ``HOLD_DECISIONS`` this episode
* ``elapsed``: seconds since the episode started (the VLA handoff on the robot)

Call ``update(qvel)`` once per 80 ms decision, after the decision's motion, and
``reset(ids)`` at each new episode. ``features()`` is the student input.
"""

from __future__ import annotations

import torch

DECISION_S = 0.08
STILL_RAD_S = 0.5
HOLD_DECISIONS = 3
STILL_CENTERS = torch.arange(0.0, 16.0)  # decisions, 0-1.2 s; sigma 0.6
HOLD_CENTERS = torch.arange(0.0, 12.0)  # completed holds; sigma 0.4
ELAPSED_CENTERS_S = torch.arange(0.0, 75.1, 2.5)  # 31 bumps; sigma 1.5 s
CLOCK_DIM = 66  # the student's existing clock slot


def _bumps(value: torch.Tensor, centers: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-0.5 * ((value[:, None] - centers.to(value.device)[None]) / sigma).square())


def progress_clock_features(still: torch.Tensor, holds: torch.Tensor, elapsed_s: torch.Tensor) -> torch.Tensor:
    """[E] counters -> [E, 66] student clock input (bumps plus scaled values, zero padded)."""
    still, holds, elapsed_s = still.float(), holds.float(), elapsed_s.float()
    features = torch.cat((
        _bumps(still, STILL_CENTERS, 0.6), (still.clamp(max=50) / 25)[:, None],
        _bumps(holds, HOLD_CENTERS, 0.4), (holds / 10)[:, None],
        _bumps(elapsed_s, ELAPSED_CENTERS_S, 1.5), (elapsed_s / 60)[:, None],
    ), -1)
    return torch.cat((features, features.new_zeros(len(features), CLOCK_DIM - features.shape[1])), -1)


class ProgressClock:
    def __init__(self, num_envs: int, device):
        self.still = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.holds = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.elapsed_s = torch.zeros(num_envs, device=device)

    def reset(self, ids: torch.Tensor, elapsed_s: torch.Tensor | float = 0.0) -> None:
        """Reset the handoff counters, optionally restoring measured runtime elapsed time."""
        self.still[ids] = 0
        self.holds[ids] = 0
        self.elapsed_s[ids] = elapsed_s

    def update(self, qvel: torch.Tensor) -> None:
        """One decision: ``qvel`` [E, >=5] measured joint velocities (rad/s) at its end."""
        still = qvel[:, :5].abs().amax(-1) < STILL_RAD_S
        self.still = torch.where(still, self.still + 1, torch.zeros_like(self.still))
        self.holds += (self.still == HOLD_DECISIONS).long()
        self.elapsed_s += DECISION_S

    def features(self) -> torch.Tensor:
        return progress_clock_features(self.still, self.holds, self.elapsed_s)


assert progress_clock_features(torch.zeros(1), torch.zeros(1), torch.zeros(1)).shape[1] == CLOCK_DIM
