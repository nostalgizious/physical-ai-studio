"""Temporal evidence for live, replay and full-recording inspection."""

import unittest

from Tom.held_inspection.temporal import VideoScore


class VideoScoreTest(unittest.TestCase):
    def test_short_spike_does_not_flip_but_sustained_evidence_switches_both_ways(self) -> None:
        history = VideoScore()
        for i in range(20):
            score = 0.6 if i == 12 else -0.3
            verdict = history.update(i / 10, (score, -0.5), score, "Blue")
            self.assertEqual(verdict.state, "clear")
        for i in range(20, 50):
            verdict = history.update(i / 10, (-0.4, 0.5), 0.5, "Blue")
        self.assertEqual((verdict.state, verdict.text), ("alert", "Anomaly - side"))
        self.assertEqual(history.update(5, (-0.4, -0.5), -0.4, "Blue").state, "alert")
        for i in range(51, 80):
            verdict = history.update(i / 10, (-0.4, -0.5), -0.4, "Blue")
        self.assertEqual(verdict.state, "clear")

    def test_average_depends_on_elapsed_time(self) -> None:
        for hz in (5, 10, 30):
            history = VideoScore()
            history.update(0, (-1, -1), -1, "Blue")
            for n in range(1, hz + 1):
                verdict = history.update(n / hz, (1, -1), 1, "Blue")
            self.assertAlmostEqual(verdict.score, 1 - 2 * 2 ** (-1 / history.HALF_LIFE_S))

    def test_missing_view_never_clears_and_missing_target_forgets(self) -> None:
        history = VideoScore()
        history.update(0, (-1, -1), -1, "Red")
        self.assertEqual(history.update(0.1, (0.1, None), 0.1, "Red").state, "incomplete")
        self.assertIsNone(history.update(0.2, (-1, None), None, "Red").score)
        self.assertEqual(history.update(0.3, (None, None), None, None).state, "no_target")
        self.assertEqual(history.update(0.4, (None, 0.2), 0.2, "Red").state, "alert")

    def test_reset_on_color_change_source_reset_or_time_gap(self) -> None:
        history = VideoScore()
        history.update(0, (-1, -1), -1, "Red")
        self.assertEqual(history.update(0.1, (0.2, None), 0.2, "Blue").score, 0.2)
        self.assertEqual(history.update(4, (-1, -1), -1, "Blue").score, -1)
        history.reset()
        self.assertEqual(history.update(0, (1, 1), 1, "Blue").score, 1)
