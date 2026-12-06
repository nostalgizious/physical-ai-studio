# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Watch a rig teacher run and exit once it plateaus or worsens.

Every ``--every-min`` minutes the newest checkpoint in ``--run-dir`` is evaluated
(PPO controller only) on the same held-out starts (``--cases`` from case 0, fixed
seed), so successive checkpoints are compared on identical physical starts. The
first evaluation is ``--baseline`` (the checkpoint the run resumed from).

Stop rules (``endpoint`` = target tracked through the whole reference):
* plateau: the last ``--patience`` evaluations beat the earlier best by less than
  ``--min-gain``
* worsening: the last two evaluations are both ``--drop`` or more below the best
* finished: the checkpoint at ``--target-update`` has been evaluated

Results go to ``RUN_DIR/monitor/monitor.jsonl`` (one row per evaluation) and stdout;
the exit line names the best checkpoint.

    PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl <mjlab python> \\
      examples/duplo_inspection/twocam_teacher_monitor.py --run-dir RUN --baseline CKPT ...
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def evaluate(args: argparse.Namespace, checkpoint: Path, output: Path) -> dict:
    command = [
        sys.executable, str(HERE / "twocam_rig_plate.py"), "eval", "--rig-v2",
        "--scene", str(args.scene), "--references", str(args.references), "--reference-split", "eval",
        "--checkpoint", str(checkpoint), "--controllers", "ppo", "--num-envs", str(args.cases),
        "--output", str(output), "--wandb-mode", "disabled",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"eval failed for {checkpoint}:\n{result.stderr[-3000:]}")
    report = json.loads((output / "evaluation.json").read_text())
    scores = report["controllers"]["ppo"]["scores"]
    return {
        "endpoint_rate": scores["all"]["endpoints"] / scores["all"]["cases"],
        "blocked_rate": scores["blocked"]["endpoints"] / max(1, scores["blocked"]["cases"]),
        "uncluttered_rate": scores["uncluttered"]["endpoints"] / max(1, scores["uncluttered"]["cases"]),
        "wrong_grips": scores["all"]["wrong_grips"],
        "cases": scores["all"]["cases"],
    }


def update_of(path: Path) -> int:
    match = re.search(r"(\d+)\.pt$", path.name)
    return int(match.group(1)) if match else -1


def decide(rows: list[dict], args: argparse.Namespace) -> str | None:
    rates = [r["endpoint_rate"] for r in rows]
    best = max(rates)
    if len(rates) > args.patience and max(rates[-args.patience:]) < max(rates[: -args.patience]) + args.min_gain:
        return "plateau"
    if len(rates) >= 3 and all(r <= best - args.drop for r in rates[-2:]):
        return "worsening"
    if rows[-1]["update"] >= args.target_update:
        return "finished"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--target-update", type=int, required=True)
    parser.add_argument("--cases", type=int, default=1024)
    parser.add_argument("--every-min", type=float, default=10.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-gain", type=float, default=0.01)
    parser.add_argument("--drop", type=float, default=0.03)
    args = parser.parse_args()
    monitor = args.run_dir / "monitor"
    monitor.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    pending = [args.baseline]
    while True:
        tick = time.monotonic()
        if not pending:
            checkpoints = sorted(args.run_dir.glob("plate_checkpoint_0*.pt"), key=update_of)
            if checkpoints and (not rows or update_of(checkpoints[-1]) > rows[-1]["update"]):
                pending = [checkpoints[-1]]
        if pending:
            checkpoint = pending.pop()
            update = update_of(checkpoint)
            row = {"update": update, "checkpoint": str(checkpoint), "time": time.strftime("%H:%M:%S"),
                   **evaluate(args, checkpoint, monitor / f"u{update:04d}")}
            rows.append(row)
            with (monitor / "monitor.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            best = max(rows, key=lambda r: r["endpoint_rate"])
            print(f"[{row['time']}] update {update}: endpoint {row['endpoint_rate']:.1%} "
                  f"(blocked {row['blocked_rate']:.1%}, uncluttered {row['uncluttered_rate']:.1%}, "
                  f"wrong grips {row['wrong_grips']}); best {best['endpoint_rate']:.1%} @ {best['update']}", flush=True)
            verdict = decide(rows, args)
            if verdict:
                print(f"STOP {verdict}: best update {best['update']} endpoint {best['endpoint_rate']:.1%} "
                      f"checkpoint {best['checkpoint']}", flush=True)
                return
            if update == update_of(args.baseline):
                continue  # evaluate the first new checkpoint right away
        time.sleep(max(0.0, args.every_min * 60 - (time.monotonic() - tick)))


if __name__ == "__main__":
    main()
