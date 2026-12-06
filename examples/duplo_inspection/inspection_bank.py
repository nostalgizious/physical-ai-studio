# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Pack upright and externally authorized side-start references for residual PPO."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

STATE_FIELDS = ("qpos", "qvel", "phase", "contacts", "tip_midpoint")


def combine(upright: Path, side: Path, output: Path) -> None:
    """Keep only the successful authorized attempt and its continuous inspection motion."""
    clips, manifest = [], []
    for path, start in ((upright, "upright"), (side, "side_pos_x")):
        with np.load(path, allow_pickle=False) as f:
            headers = {k: f[k] for k in f.files}
        if headers["substeps"] != 4 or headers["physics_timestep_s"] != 0.005:
            raise ValueError(f"Incompatible actuator cadence in {path}")
        for i, n in enumerate(headers["lengths"]):
            if not headers["certified"][i]:
                raise ValueError(f"Inspection has no six-face certificate in {path}, row {i}")
            first = 0
            entry = {"clip_id": int(headers["clip_ids"][i]), "split": str(headers["split"][i]), "start": start}
            if start == "side_pos_x":
                report = json.loads((side.parent / f"{headers['episode_ids'][i]}.json").read_text())
                attempt = report["attempts"][-1]
                if not attempt["bilateral_lift_success"] or not report["full_inspection_certificate"]["ready_for_vla"]:
                    raise ValueError(f"Missing terminal lift or inspection in {report['episode_id']}")
                # The original challenge trace retains the failed attempt and the VLA's actual request.
                # The policy starts only after a fresh authorized attempt to avoid teaching an automatic retry.
                first = round(attempt["start_time_s"] / 0.02)
                if attempt["attempt_index"] and not any(
                    e.get("event") == "retry_gate_observation" and e.get("accepted") for e in report["events"]
                ):
                    raise ValueError("Retry reference has no external authorization")
                if not np.array_equal(headers["contacts"][i, first], [False, False, True]):
                    raise ValueError("Expected supported jaw-clear retry start")
                entry.update(episode=report["episode_id"], start_frame=first, attempt=attempt["attempt_index"])
            row = {k: headers[k][i, first:n].copy() for k in STATE_FIELDS}
            row["controls"] = headers["controls"][i, first : n - 1].copy()
            if row["controls"].shape[0] + 1 != row["qpos"].shape[0]:
                raise ValueError("Control intervals must bracket the measured states")
            clips.append(row)
            manifest.append(entry)
    ids = np.array([r["clip_id"] for r in manifest])
    if len(set(ids)) != len(ids):
        raise ValueError("Each initial placement must have a unique reference ID")
    lengths = np.array([len(r["qpos"]) for r in clips])
    max_states = int(lengths.max())
    arrays = {}
    for key in (*STATE_FIELDS, "controls"):
        padded = [
            np.pad(r[key], [(0, max_states - length), *[(0, 0)] * (r[key].ndim - 1)], mode="edge")
            for r, length in zip(clips, lengths, strict=True)
        ]
        arrays[key] = np.stack(padded)
        if arrays[key].dtype.kind == "f":
            arrays[key] = arrays[key].astype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **arrays,
        lengths=lengths,
        clip_ids=ids,
        split=np.array([r["split"] for r in manifest]),
        start_family=np.array([r["start"] for r in manifest]),
        certified=np.ones(len(ids), bool),
        substeps=4,
        physics_timestep_s=0.005,
    )
    output.with_suffix(".manifest.json").write_text(
        json.dumps(
            {
                "clips": manifest,
                "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (upright, side, output)},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("upright", "side", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    combine(args.upright, args.side, args.output)
