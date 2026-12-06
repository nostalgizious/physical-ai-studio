# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate a trajectory-generating program with the sibling MotionDisco/Shinka runner."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from replay_controls import replay_at_station
from shinka.core.wrap_eval import run_shinka_eval


def main() -> None:
    """Ask each candidate to plan, then score its commands in a fresh scene."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program_path", type=Path, default=Path(__file__).with_name("trajectory.py"))
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    args = parser.parse_args()
    scenes = sorted(args.scenes.glob("scene_trial_*.xml"))
    if not scenes:
        parser.error("The scene directory contains no scene_trial_*.xml files")

    def validate(controls: list) -> tuple[bool, str | None]:
        arr = np.asarray(controls)
        valid = arr.ndim == 2 and arr.shape[1] == 6 and 100 <= len(arr) <= 5000 and np.isfinite(arr).all()
        return (True, None) if valid else (False, "Expected finite six-joint commands for 0.5–25 seconds")

    def score(candidates: list) -> dict:
        successes = []
        for scene, controls in zip(scenes, candidates, strict=True):
            model = mujoco.MjModel.from_xml_path(str(scene))
            station = model.site("inspection_station").pos
            measurement = replay_at_station(model, np.asarray(controls), 0.0, station)
            successes.append(measurement["within_15mm_entire_final_half_second"])
        return {"combined_score": float(np.mean(successes)), "held_at_station": successes}

    _, correct, error = run_shinka_eval(
        program_path=str(args.program_path),
        results_dir=str(args.results_dir),
        experiment_fn_name="plan_scene",
        num_runs=len(scenes),
        get_experiment_kwargs=lambda i: {"scene_path": str(scenes[i].resolve())},
        validate_fn=validate,
        aggregate_metrics_fn=score,
    )
    if not correct:
        raise SystemExit(error or "Candidate evaluation failed")


if __name__ == "__main__":
    main()
