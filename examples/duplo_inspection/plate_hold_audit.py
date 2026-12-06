# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Score a constant final servo command from continuous measured mjlab rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from multiview_data import measure_hover
from plate_scene import PLATE_CENTER, PLATE_RADIUS


def audit_hold(archive: Path, original: Path, steps: int) -> dict:
    """Credit only inspections acquired by the nominal deadline, with the original hover tests."""
    trials = json.loads(original.read_text())[archive.stem]["trials"]
    cases = []
    with np.load(archive, allow_pickle=False) as bank:
        q, v, contact, command, valid, time, case_ids, seeds = (
            bank[name]
            for name in (
                "qpos",
                "qvel",
                "all_contacts",
                "applied_controls",
                "valid_state",
                "time_s",
                "case_ids",
                "layout_seed",
            )
        )
        interval = float(bank["sample_interval_s"])
    for i, row in enumerate(trials):
        if int(seeds[i]) != row["layout_seed"]:
            raise ValueError("Rollout and nominal audit layouts differ")
        end = int(valid[i].sum()) - 1
        stop = end + steps
        if stop >= q.shape[1]:
            continue
        if not np.allclose(command[i, end:stop], command[i, end - 1, -1], atol=1e-7, rtol=0):
            raise ValueError(f"Final servo targets changed in case {case_ids[i]}")
        segment = slice(end, stop + 1)
        held = contact[i, segment, 0, :2].all(-1) & ~contact[i, segment, 0, 2] & (q[i, segment, 8] > 0.055)
        _, stable = measure_hover(time[i, segment], q[i, segment], v[i, segment], None, held)
        bystanders = q[i, segment, 13:].reshape(-1, 5, 7)
        wrong_pinched = (
            contact[i, segment, 1:, :2].all(-1) & ~contact[i, segment, 1:, 2] & (bystanders[:, :, 2] > 0.055)
        )
        contained = row["distractor_centers_outside_rim"] == 0 and np.all(
            np.linalg.norm(bystanders[:, :, :2] - PLATE_CENTER, axis=-1) <= PLATE_RADIUS
        )
        acquired = (
            len(row["shots"]) == 6
            and row["views_across_grasps"]
            and len(row["supported_regrasps"]) >= 2
            and not row["wrong_grasp_slots"]
        )
        after = bool(acquired and stable and held.all() and not wrong_pinched.any())
        cases.append({
            "case": int(case_ids[i]),
            "before": row["physical_inspection"],
            "after": after,
            "before_contained": bool(row["physical_inspection"] and not row["distractor_centers_outside_rim"]),
            "after_contained": bool(after and contained),
        })
    return {
        "hold_s": steps * interval,
        "available_cases": len(cases),
        "total_cases": len(trials),
        **{
            field: sum(row[field] for row in cases)
            for field in ("before", "after", "before_contained", "after_contained")
        },
        "gained": sum(not row["before"] and row["after"] for row in cases),
        "lost": sum(row["before"] and not row["after"] for row in cases),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--nominal-audit", type=Path, required=True)
    parser.add_argument("--decisions", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.decisions < 6:
        parser.error("The final hover needs at least 0.48 s of recorded measurements")
    result = audit_hold(args.rollouts, args.nominal_audit, args.decisions)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: value for key, value in result.items() if key != "cases"})
