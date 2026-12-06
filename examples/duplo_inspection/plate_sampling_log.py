# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Local diagnostics for the six-brick corpus survival sampler.

``measure`` returns plain scalars and paths. The training loop owns W&B and
logs both at its current update, avoiding a second, mismatched W&B step.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


PHASE_BINS = 20


def _array(value):
    """Copy a tensor to host memory without retaining a training graph."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _scalar(value) -> float:
    return float(_array(value))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class SurvivalLogger:
    """Measure accepted starts and failures against native sampler predictions.

    The environment owns cumulative ``accepted_start_counts`` and
    ``accepted_failure_counts`` (clip x local frame), and cumulative bank,
    fitted, and fallback reset counts. All reported actual rates use the
    increment since the preceding ``measure`` call. The first call includes
    every reset since environment creation.
    """

    def __init__(self, env, output: Path):
        self.env = env
        self.output = Path(output) / "survival_sampling"
        self.output.mkdir(parents=True, exist_ok=True)
        self._previous: dict[str, np.ndarray] = {}
        if getattr(env, "clip_roster", None) is not None:
            self._previous["clip_transitions"] = _array(env.clip_transitions).astype(float, copy=True)

    def _increment(self, name: str) -> np.ndarray:
        current = _array(getattr(self.env, name)).astype(np.float64, copy=True)
        previous = self._previous.get(name)
        self._previous[name] = current
        # A fresh process or counter reset begins a fresh observation window.
        if previous is None or current.shape != previous.shape or np.any(current < previous):
            return current
        return current - previous

    def measure(self, iteration: int, include_plots: bool = False) -> tuple[dict[str, float], dict[str, Path]]:
        sampler = self.env.sampler
        if sampler is None:
            return {}, {}

        # Native metrics includes the sampler's own stored-start share and
        # resets its start counter, so call it exactly once per logging update.
        scalars = {key: _scalar(value) for key, value in sampler.metrics().items()}
        starts = self._increment("accepted_start_counts")
        failure_starts = self._increment("accepted_failure_counts")
        bank = self._increment("bank_start_count").sum()
        fitted = self._increment("fitted_start_count").sum()
        fallback = self._increment("reset_fallback_count").sum()
        accepted = starts.sum()
        choices = bank + fitted
        scalars.update({
            "sampling/accepted_starts": float(accepted),
            "sampling/accepted_frame0_share": float(starts[:, 0].sum() / accepted) if accepted else 0.0,
            "sampling/accepted_intermediate_share": float((accepted - starts[:, 0].sum()) / accepted)
            if accepted
            else 0.0,
            "sampling/accepted_stored_share": float(bank / choices) if choices else 0.0,
            "sampling/accepted_bank_starts": float(bank),
            "sampling/accepted_fitted_starts": float(fitted),
            "sampling/reset_fallbacks": float(fallback),
            "sampling/failures_from_starts": float(failure_starts.sum()),
        })
        failure_ends = None
        if hasattr(self.env, "failure_end_counts"):
            failure_ends = self._increment("failure_end_counts")
            scalars["sampling/failures_at_ends"] = float(failure_ends.sum())
        if getattr(self.env, "recorded_layouts", None) is not None:
            clutter_starts = float(self._increment("clutter_reference_start_count"))
            recorded_starts = float(self._increment("recorded_layout_start_count"))
            scalars["sampling/clutter_reference_starts"] = clutter_starts
            scalars["sampling/recorded_layout_starts"] = recorded_starts
            scalars["sampling/clutter_reference_share"] = clutter_starts / accepted if accepted else 0.0
            scalars["sampling/recorded_layout_share"] = recorded_starts / accepted if accepted else 0.0

        filled = _array(sampler.filled).astype(bool)
        valid = _array(sampler.valid).astype(bool)
        scalars["bank/occupied_frames"] = float(np.any(filled, axis=1).sum())
        scalars["bank/occupancy_share"] = float(filled.sum() / filled.size) if filled.size else 0.0
        scalars["bank/valid_frame_fill_share"] = float(np.any(filled, axis=1)[valid].mean()) if valid.any() else 0.0
        roster = getattr(self.env, "clip_roster", None)
        if roster is not None:
            transitions = self._increment("clip_transitions")
            cumulative_transitions = self._previous["clip_transitions"]
            delivered = transitions / max(1, transitions.sum())
            actual = np.bincount(_array(sampler.env_clip), minlength=len(transitions))
            planned = 2 * roster.pairs
            scalars.update({
                "allocation/training_clips": len(transitions),
                "allocation/clips_delivering_transitions": int((transitions > 0).sum()),
                "allocation/delivered_transitions": int(transitions.sum()),
                "allocation/min_clip_transitions": int(transitions.min()),
                "allocation/min_resident_worlds": int(actual.min()),
                "allocation/max_resident_worlds": int(actual.max()),
                "allocation/pending_world_switches": int(
                    (_array(roster.target_clip) != _array(sampler.env_clip)).sum()
                ),
                "allocation/last_rebalance": roster.last_rebalance,
                "allocation/transition_share_l1_vs_quota": float(np.abs(delivered - planned / planned.sum()).sum()),
            })

        if not include_plots:
            return scalars, {}

        lengths = _array(sampler.clip_lengths).astype(int)
        offsets = _array(sampler.clip_starts).astype(int)
        bootstraps = _array(sampler.bootstrap_frames).astype(int)
        residence = np.bincount(_array(sampler.env_clip).astype(int), minlength=len(lengths)).astype(float)
        residence /= max(1, residence.sum())
        curves = sampler.frame_curves()
        predicted = _array(curves["start_share"]).astype(float).copy()
        # frame_curves intentionally excludes the fixed bootstrap branch.
        predicted[offsets + bootstraps] += sampler.cfg.frame0_probability * residence
        per_clip = {key: _array(value) for key, value in sampler.per_clip_metrics().items()}
        clip_rows = []
        phase_rows = []
        actual_total = max(1, accepted)
        for index, (clip_id, length, offset) in enumerate(zip(sampler.clip_ids, lengths, offsets, strict=True)):
            usable = length - 1
            local_starts = starts[index, :usable]
            local_failures = failure_starts[index, :usable]
            local_ends = failure_ends[index, :length] if failure_ends is not None else np.zeros(length)
            local_predicted = predicted[offset : offset + usable]
            local_evidence = _array(curves["evidence"])[offset : offset + usable]
            local_survival = _array(curves["survival"])[offset : offset + usable]
            local_bank = _array(curves["bank"])[offset : offset + usable]
            clip_rows.append({
                "clip_id": clip_id,
                "resident_share": residence[index],
                "accepted_starts": local_starts.sum(),
                "accepted_share": local_starts.sum() / actual_total,
                "predicted_share": local_predicted.sum(),
                "failures_from_starts": local_failures.sum(),
                "failures_at_ends": local_ends.sum(),
                "evidence": local_evidence.sum(),
                "mean_survival_observed": np.average(local_survival, weights=local_evidence)
                if local_evidence.sum()
                else np.nan,
                "bank_states": local_bank.sum(),
                "bank_occupied_frames": np.count_nonzero(local_bank),
                "worst_ten_difficulty": per_clip["worst_ten_difficulty"][index],
                "eligible_starts": per_clip["eligible_starts"][index],
                "uncovered_starts": per_clip["uncovered_starts"][index],
                "no_valid_init_fraction": per_clip["no_valid_init_fraction"][index],
            })
            if roster is not None:
                worst = per_clip["worst_frames"][index]
                qualified = worst >= 0
                clip_rows[-1].update({
                    "target_share": roster.shares[index],
                    "target_pairs": roster.pairs[index],
                    "resident_worlds": actual[index],
                    "delivered_transitions": int(transitions[index]),
                    "transition_share": delivered[index],
                    "total_transitions": int(cumulative_transitions[index]),
                    "worst_local_frames": json.dumps(worst[qualified].tolist()),
                    "worst_frame_support": json.dumps(
                        per_clip["worst_frame_support"][index][qualified].round(2).tolist()
                    ),
                })
            for phase in range(PHASE_BINS):
                low = phase * usable // PHASE_BINS
                high = (phase + 1) * usable // PHASE_BINS
                # End frames use the same normalized phase; the terminal frame
                # belongs to the last bin.
                end_low = phase * length // PHASE_BINS
                end_high = (phase + 1) * length // PHASE_BINS
                phase_rows.append({
                    "clip_id": clip_id,
                    "phase_bin": phase,
                    "phase_start": phase / PHASE_BINS,
                    "phase_end": (phase + 1) / PHASE_BINS,
                    "accepted_starts": local_starts[low:high].sum(),
                    "actual_start_share": local_starts[low:high].sum() / actual_total,
                    "predicted_start_share": local_predicted[low:high].sum(),
                    "failures_from_starts": local_failures[low:high].sum(),
                    "failures_at_ends": local_ends[end_low:end_high].sum(),
                    "mean_survival": np.average(local_survival[low:high], weights=local_evidence[low:high])
                    if local_evidence[low:high].sum()
                    else np.nan,
                    "evidence": local_evidence[low:high].sum(),
                    "bank_states": local_bank[low:high].sum(),
                })

        prefix = self.output / f"update_{int(iteration):06d}"
        clip_csv = prefix.with_name(prefix.name + "_clips.csv")
        phase_csv = prefix.with_name(prefix.name + "_phases.csv")
        _write_csv(clip_csv, list(clip_rows[0]), clip_rows)
        _write_csv(phase_csv, list(phase_rows[0]), phase_rows)
        png = prefix.with_suffix(".png")
        self._plot(phase_rows, clip_rows, iteration, png)
        return scalars, {
            "sampling/phase_diagnostics": png,
            "sampling/clip_table_csv": clip_csv,
            "sampling/phase_table_csv": phase_csv,
        }

    @staticmethod
    def _plot(phase_rows: list[dict], clip_rows: list[dict], iteration: int, path: Path) -> None:
        from PIL import Image, ImageDraw, ImageFont

        phases = np.arange(PHASE_BINS)
        grouped = {
            key: np.array([sum(row[key] for row in phase_rows if row["phase_bin"] == phase) for phase in phases])
            for key in (
                "actual_start_share",
                "predicted_start_share",
                "failures_from_starts",
                "failures_at_ends",
                "evidence",
                "bank_states",
            )
        }
        survival = np.array([
            sum(
                row["mean_survival"] * row["evidence"]
                for row in phase_rows
                if row["phase_bin"] == phase and np.isfinite(row["mean_survival"])
            )
            / grouped["evidence"][phase]
            if grouped["evidence"][phase]
            else np.nan
            for phase in phases
        ])
        image = Image.new("RGB", (1200, 920), "#ffffff")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        draw.text((35, 14), f"Six-brick survival sampling | update {iteration}", fill="#17243b", font=font)

        def chart(cell: int, title: str, series: list[tuple[str, np.ndarray, str]], labels=None) -> None:
            left = 45 + (cell % 2) * 600
            top = 50 + (cell // 2) * 285
            x0, y0, x1, y1 = left + 45, top + 30, left + 550, top + 225
            draw.text((left, top), title, fill="#17243b", font=font)
            draw.line([(x0, y0), (x0, y1), (x1, y1)], fill="#788398", width=2)
            maximum = max(
                (float(np.nanmax(values)) for _, values, _ in series if len(values) and np.isfinite(values).any()),
                default=1,
            )
            maximum = max(maximum, 1e-9)
            draw.text((x0 - 37, y0), f"{maximum:.2g}", fill="#526175", font=font)
            draw.text((x0 - 37, y1 - 10), "0", fill="#526175", font=font)
            n = max((len(values) for _, values, _ in series), default=1)
            for legend_index, (name, values, color) in enumerate(series):
                points = []
                for index, value in enumerate(values):
                    if not np.isfinite(value):
                        if len(points) > 1:
                            draw.line(points, fill=color, width=3)
                        points = []
                        continue
                    px = x0 + (index + 0.5) / n * (x1 - x0)
                    py = y1 - float(value) / maximum * (y1 - y0)
                    points.append((px, py))
                if len(points) > 1:
                    draw.line(points, fill=color, width=3)
                elif points:
                    px, py = points[0]
                    draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
                draw.text((x0 + 7 + legend_index * 150, y0 + 5), name, fill=color, font=font)
            if labels:
                for index, label in enumerate(labels):
                    draw.text(
                        (x0 + (index + 0.5) / n * (x1 - x0) - 12, y1 + 8), str(label)[:10], fill="#526175", font=font
                    )
            else:
                draw.text((x0, y1 + 8), "0%", fill="#526175", font=font)
                draw.text((x1 - 28, y1 + 8), "100%", fill="#526175", font=font)

        chart(
            0,
            "Accepted versus predicted start share (%)",
            [
                ("accepted", grouped["actual_start_share"] * 100, "#1676b8"),
                ("predicted", grouped["predicted_start_share"] * 100, "#e58a16"),
            ],
        )
        chart(
            1,
            "Failures by start and end phase",
            [
                ("from start", grouped["failures_from_starts"], "#b73535"),
                ("at end", grouped["failures_at_ends"], "#733f98"),
            ],
        )
        chart(2, "Mean discounted survival where observed", [("survival", survival, "#278753")])
        chart(3, "Pooled outcome evidence", [("outcomes", grouped["evidence"], "#1676b8")])
        chart(4, "Stored policy states", [("states", grouped["bank_states"], "#278753")])
        chart(
            5,
            "Actual versus predicted clip assignment (%)",
            [
                ("accepted", np.array([100 * row["accepted_share"] for row in clip_rows]), "#1676b8"),
                ("predicted", np.array([100 * row["predicted_share"] for row in clip_rows]), "#e58a16"),
            ],
            labels=[row["clip_id"] for row in clip_rows],
        )
        image.save(path)
