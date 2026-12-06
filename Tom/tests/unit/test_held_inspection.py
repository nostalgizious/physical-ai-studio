"""Regression cases for one-sided defect visibility and the held-brick color badge."""

import unittest

import numpy as np

from Tom.held_inspection.brick_color import held_color
from Tom.held_inspection.model import combine
from Tom.held_inspection.surface_model import surface_score


class HeldInspectionTest(unittest.TestCase):
    def test_surface_score_averages_five_interior_cells_per_view(self) -> None:
        maps = np.zeros((2, 32, 32), dtype=np.float32)
        maps[:, 0, :] = 1000
        maps[0, 2:8, 3] = [1, 2, 3, 4, 5, 6]
        maps[1, 10:15, 4] = 7
        np.testing.assert_allclose(surface_score(maps), [4, 7])
        self.assertEqual(surface_score(maps[0]), 4)

    def test_either_view_can_alert_but_both_must_clear(self) -> None:
        for scores, expected in (
            ({"wrist": -1.0, "side": 0.2}, 0.2),
            ({"wrist": 0.2, "side": -1.0}, 0.2),
            ({"side": 0.0}, 0.0),
            ({"wrist": 0.3}, 0.3),
            ({"wrist": -0.1, "side": -0.8}, -0.1),
            ({"side": -0.1}, None),
            ({"wrist": -0.1}, None),
            ({}, None),
        ):
            with self.subTest(scores=scores):
                self.assertEqual(combine(scores), expected)

    def test_color_requires_consistent_evidence(self) -> None:
        for wrist, side, expected in (
            ({"color": "Blue"}, {"color": "Blue"}, "Blue"),
            (None, {"color": "Red"}, "Red"),
            ({"color": "White"}, {"color": None}, "White"),
            ({"color": "Yellow"}, {"color": "Red"}, "Uncertain"),
            ({"color": None}, None, "Uncertain"),
            (None, None, None),
        ):
            with self.subTest(wrist=wrist, side=side):
                self.assertEqual(held_color({"wrist": wrist, "side": side}), expected)
