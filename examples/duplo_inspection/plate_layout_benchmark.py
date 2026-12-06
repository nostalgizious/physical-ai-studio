# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare live and pooled CPU reset fitting on training-only reference states.

Run from Studio with PYTHONPATH=examples/duplo_inspection:../mjlab/src.
The timings include the real MuJoCo arm collision acceptance, target-conditioned
packing, the cold pool build, and same-clip full-start fallback when necessary.
They exclude policy inference, dynamics stepping and GPU synchronization.
"""

# ruff: file-ignore[implicit-namespace-package, import-outside-top-level, magic-value-comparison, private-member-access, print]

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from plate_scene import LayoutPool


def benchmark(  # ruff: ignore[too-many-locals, too-many-statements] -- self-contained CPU benchmark
    scene: Path,
    references: Path,
    *,
    count: int = 512,
    seed: int = 731,
) -> dict:
    """Time identical continuous fresh-training resets with and without reuse.

    Uses only train-split clips. Three quarters of the cases start at frame zero
    with the teacher's continuous target XY shift and arm hover offsets. The
    remainder use original measured held states, selected above 80 mm to avoid
    confounding the sampler with infeasible near-table reference transitions.

    Returns:
        Cold and warm fitting times, actual fresh draws, pool size and retries.

    Raises:
        ValueError: The reference bank contains no training clips.
    """
    import torch
    from mjlab.tasks.duplo_grasp.plate_env import PlateEnv
    from plate_scene import BODY_NAMES, LayoutPool, sample_layout

    model = mujoco.MjModel.from_xml_path(str(scene))
    body_ids = [model.body(name).id for name in BODY_NAMES]
    physics = SimpleNamespace(sim=SimpleNamespace(mj_model=model), device="cpu")
    env = object.__new__(PlateEnv)
    env.physics = physics
    env._reset_data = mujoco.MjData(model)
    env._robot_geoms = (model.geom_bodyid != 0) & ~np.isin(model.geom_bodyid, body_ids)
    env._obstacle_geoms = np.isin(model.geom_bodyid, body_ids[1:])
    with np.load(references, allow_pickle=False) as bank:
        selected = bank["split"].astype(str) == "train"
        rows = bank["qpos"][selected].astype(float)
        contacts = bank["contacts"][selected]
        lengths = bank["lengths"][selected]
    if not len(rows):
        msg = "Benchmark requires training-split references"
        raise ValueError(msg)
    physics.fixed_tip_geom_id = model.geom("fixed_jaw_sph_tip1").id
    physics.moving_tip_geom_id = model.geom("moving_jaw_sph_tip1").id
    refs = SimpleNamespace(qpos=torch.from_numpy(rows))
    inverse = PlateEnv._make_start_inverse(physics, refs).numpy()

    def cases(draw_seed: int) -> list[tuple[np.ndarray, np.ndarray, int]]:
        rng = np.random.default_rng(draw_seed)
        result = []
        for i in range(count):
            clip = int(rng.integers(len(rows)))
            held = np.flatnonzero(rows[clip, : lengths[clip], 8] > 0.08)
            frame = int(rng.choice(held)) if i % 4 == 0 and len(held) else 0
            start = rows[clip, 0].copy()
            if contacts[clip, 0, 2] and not contacts[clip, 0, :2].any():
                start[6:8] += rng.uniform(-1, 1, 2) * [0.003, 0.008]
            commanded = rng.uniform(-1, 1, 3) * [0.003, 0.003, 0.012]
            start[:4] += np.clip(inverse[clip] @ commanded, -0.2, 0.2)
            reference = rows[clip, frame].copy() if frame else start.copy()
            result.append((reference, start, int(rng.integers(2**31 - 1))))
        return result

    def run(inputs: list[tuple[np.ndarray, np.ndarray, int]], pool: LayoutPool | None) -> dict:
        fallbacks = attempts = 0
        hits_before, misses_before = (pool.hits, pool.misses) if pool else (0, 0)
        started = time.perf_counter()
        for reference, start, layout_seed in inputs:
            accepted = False
            for reset_try, state in enumerate((reference, start)):
                for attempt in range(24):
                    attempts += 1
                    candidate_seed = layout_seed + attempt * 6 * 7907
                    try:  # ruff: ignore[too-many-statements-in-try-clause] -- either fitter has the same retry policy
                        if pool is None:
                            layout = sample_layout(state[6:13], candidate_seed)
                            accepted = env._layout_avoids_arm(layout, state)
                        else:
                            pool.sample(
                                state[6:13],
                                candidate_seed,
                                accept=lambda layout, state=state: env._layout_avoids_arm(layout, state),
                            )
                            accepted = True
                    except ValueError:
                        continue
                    if accepted:
                        break
                if accepted:
                    fallbacks += reset_try
                    break
            if not accepted:
                msg = f"No feasible original clip start for benchmark seed={layout_seed}"
                raise RuntimeError(msg)
        seconds = time.perf_counter() - started
        return {
            "seconds": seconds,
            "ms_per_reset": 1000 * seconds / len(inputs),
            "resets": len(inputs),
            "attempts": attempts,
            "full_start_fallbacks": fallbacks,
            "hits": pool.hits - hits_before if pool else 0,
            "fresh_draws": pool.misses - misses_before if pool else attempts,
            "pool_size": pool.size if pool else 0,
        }

    cold, warm = cases(seed), cases(seed + 1)
    pool = LayoutPool()
    direct_cold, pooled_cold = run(cold, None), run(cold, pool)
    direct_warm, pooled_warm = run(warm, None), run(warm, pool)
    return {
        "scene": str(scene),
        "references": str(references),
        "training_clips": len(rows),
        "seed": seed,
        "capacity": pool.capacity,
        "direct_cold": direct_cold,
        "pooled_cold": pooled_cold,
        "direct_warm": direct_warm,
        "pooled_warm": pooled_warm,
        "cold_speedup": direct_cold["seconds"] / pooled_cold["seconds"],
        "warm_speedup": direct_warm["seconds"] / pooled_warm["seconds"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--rig-geometry", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.rig_geometry:
        from twocam_rig_plate import patched_plate_scene

        patched_plate_scene()
    print(json.dumps(benchmark(args.scene, args.references, count=args.count, seed=args.seed), indent=2))
