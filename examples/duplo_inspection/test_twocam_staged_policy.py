# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""A refused release must keep the jaws closed through the subsequent regrasp."""

import numpy as np
import pytest
import torch

from twocam_staged_policy import LATER_PHASES, StagedInspection


@pytest.mark.parametrize("refusal", ["camera", "kinematics"])
def test_release_is_individual_and_retains_the_parked_pose(tmp_path, refusal):
    class Kinematics:
        def lowered_placement(self, goal, depth):
            return goal

        def centered_opening(self, closed, opening):
            if refusal == "kinematics" and closed[0] > 0:
                raise ValueError("No centred opening within tolerance")
            opened = closed.copy()
            opened[1] -= .01
            opened[5] = float(opening)
            return opened

    class FixturePolicy(StagedInspection):
        def __init__(self):
            self.kinematics = Kinematics()

        def acquisition_goals(self, encoders, heightmap):
            return encoders[:, None, :].expand(-1, 4, -1), [True, True]

        def presentation_goals(self, encoders):
            return encoders[:, None, :].expand(-1, 2, -1)

    goals = np.zeros((2, len(LATER_PHASES), 6), dtype=np.float32)
    goals[0, :, 0], goals[1, :, 0] = -.3, .3
    goals[:, :, 5], goals[:, 2, 5] = .16, .6
    path = tmp_path / "placement.npy"
    np.save(path, goals)
    sensors = {"proprio": torch.zeros(2, 18), "heightmap": torch.zeros(2, 6, 64, 64, dtype=torch.uint8),
               "wrist": torch.zeros(2, 3, 48, 64, dtype=torch.uint8)}
    sensors["proprio"][:, 4] = torch.tensor([-.1, .1])
    sensors["proprio"][:, 5] = .16
    policy = FixturePolicy()
    stream = policy.commands(sensors, through="full", placement_goals=path,
                             support_gate=lambda _: torch.tensor([True, refusal != "camera"]))
    frames = {}
    decision = next(stream)
    while True:
        if decision.last_in_stage:
            frames[decision.stage] = decision.target.clone()
        sensors["proprio"][:, :6] = decision.target
        try:
            decision = stream.send(sensors)
        except StopIteration:
            break
    assert policy.release_requested.tolist() == [True, False]
    assert torch.isclose(frames["release"][0, 5], torch.tensor(.6))
    assert torch.isclose(frames["release"][0, 1], torch.tensor(-.01))
    for stage in ("release", "withdraw", "close_second", "handoff"):
        torch.testing.assert_close(frames[stage][1], frames["support_6mm"][1])
