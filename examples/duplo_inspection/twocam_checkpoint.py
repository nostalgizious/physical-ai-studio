# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Fetch a pinned or evaluated distillation checkpoint from Modal and export it locally."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

if __package__:
    from .twocam_export import export_actor, load_actor, sha256
else:
    from twocam_export import export_actor, load_actor, sha256

DEFAULT_RUN = "fsandco/so101-duplo-inspection/xxmnca6w"
ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
VOLUME = "duplo-artifacts"


def volume_path(source: str) -> PurePosixPath:
    parts = PurePosixPath(source).parts
    if "artifacts" not in parts or ".." in parts:
        raise ValueError(f"Expected a two-camera artifact path, got {source!r}")
    relative = PurePosixPath(*parts[parts.index("artifacts") + 1 :])
    if relative.parts[:2] != ("duplo_inspection", "twocam") or len(relative.parts) < 3:
        raise ValueError(f"Path outside the two-camera artifacts: {source!r}")
    return relative


def modal_files(remote):
    result = subprocess.run(
        ["uvx", "modal", "volume", "ls", VOLUME, str(remote), "--json"], check=True, capture_output=True, text=True
    )
    return {PurePosixPath(row["filename"]).name: row for row in json.loads(result.stdout)}


def download(remote, destination):
    subprocess.run(
        ["uvx", "modal", "volume", "get", VOLUME, str(remote), str(destination)], check=True, stdout=sys.stderr
    )


def eval_score(report, expected_cases):
    student = report.get("student", {})
    try:
        score = tuple(float(student[key]) for key in ("complete_and_all_views_rate", "rate", "views_held_mean"))
        cases = int(student["cases"])
    except (TypeError, KeyError, ValueError):
        return None
    if cases != expected_cases or cases <= 0 or not all(math.isfinite(n) for n in score):
        return None
    if not (0 <= score[0] <= score[1] <= 1 and score[2] >= 0):
        return None
    return score


def install_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha256(source) != sha256(dest):
            raise ValueError(f"Existing file differs from downloaded artifact: {dest}")
    else:
        source.replace(dest)


def prepare(run_path, iteration, artifacts, *, fetch_sim_inputs=False):
    import torch
    import wandb

    run = wandb.Api(timeout=30).run(run_path)
    rig = run.config["train_cfg"]["rig"]
    remote = volume_path(run.config["log_dir"])
    local = artifacts / remote
    local.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fetch-", dir=local) as tmp:
        stage = Path(tmp)
        # A W&B display name or output directory can be reused for another run.
        download(remote / "wandb_run.json", stage / "run.json")
        identity = json.loads((stage / "run.json").read_text())
        if (identity["entity"], identity["project"], identity["run_id"]) != (run.entity, run.project, run.id):
            raise ValueError("The run ID on the Modal volume differs from the requested W&B run")
        listing = modal_files(remote)
        numbered = {int(m[1]) for name in listing if (m := re.fullmatch(r"model_(\d+)\.pt", name))}
        evaluated = {}
        if "eval" in listing:
            eval_dir = stage / "evals"
            # Modal treats a missing local destination as a file, even for a remote directory.
            eval_dir.mkdir()
            download(remote / "eval", eval_dir)
            for path in eval_dir.rglob("eval_*.json"):
                match = re.fullmatch(r"eval_(\d+)\.json", path.name)
                if not match or int(match[1]) not in numbered:
                    continue
                report = json.loads(path.read_text())
                score = eval_score(report, int(rig["eval_envs"]))
                if score is not None:
                    evaluated[int(match[1])] = (score, path, report["student"])
        if iteration == "best":
            if not evaluated:
                raise ValueError(
                    "No checkpoint has a matching complete student evaluation yet. "
                    "For an engineering smoke test, pin a published iteration with --iteration N."
                )
            it = max(evaluated, key=lambda n: (evaluated[n][0], n))
        else:
            it = int(iteration)
        filename = f"model_{it}.pt"
        if it not in numbered:
            raise ValueError(f"{filename} is not published. Available iterations: {sorted(numbered)}")
        download(remote / filename, stage / filename)
        checkpoint = local / filename
        saved = torch.load(stage / filename, map_location="cpu", weights_only=True)
        if saved.get("iter") != it or "student_state_dict" not in saved:
            raise ValueError(f"Unexpected iteration or missing student in {filename}")
        del saved
        install_file(stage / filename, checkpoint)
        install_file(stage / "run.json", local / "wandb_run.json")
        summary = None
        if it in evaluated:
            _, path, result = evaluated[it]
            install_file(path, local / "eval" / path.name)
            summary = {k: result[k] for k in ("cases", "rate", "views_held_mean", "complete_and_all_views_rate")}
        sim_inputs = {key: volume_path(rig[key]) for key in ("teacher_checkpoint", "references")}
        if fetch_sim_inputs:
            for key, relative in sim_inputs.items():
                download(relative, stage / key)
                install_file(stage / key, artifacts / relative)
        source_sha = sha256(checkpoint)
        output = artifacts / "duplo_inspection/twocam/deployment" / run.id / f"model_{it}"
        if output.exists():
            manifest = json.loads((output / "manifest.json").read_text())["duplo_export"]
            if manifest["checkpoint"]["sha256"] != source_sha or not manifest["parity"]["openvino_vs_native"]["passed"]:
                raise ValueError(f"Existing export does not match the selected checkpoint: {output}")
            load_actor(output, "openvino")  # verify IR hashes and actual load on reuse
        else:
            export_actor(checkpoint, output)
        selection = {
            "run": "/".join(run.path),
            "iteration": it,
            "selection": iteration,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": source_sha,
            "openvino": str(output),
            "held_out_student": summary,
            "sim_inputs": {k: str(artifacts / v) for k, v in sim_inputs.items()},
        }
        (stage / "selection.json").write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n")
        (stage / "selection.json").replace(output.parent / f"selection_{it}.json")
        return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=DEFAULT_RUN, help="entity/project/run_id")
    parser.add_argument("--iteration", default="best", help="best evaluated, or pin a published iteration")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument(
        "--with-sim-inputs", action="store_true", help="Also fetch the exact teacher and reference bank"
    )
    parser.add_argument("--replay-dataset", type=Path, help="Verify the selected export against a Studio recording")
    feedback = parser.add_mutually_exclusive_group()
    feedback.add_argument("--camera-only", action="store_true", help="Replay RGB with synthetic zero joint feedback")
    feedback.add_argument("--hardware-config", type=Path, help="Replay using the recorded arm's calibrated joints")
    args = parser.parse_args()
    if args.iteration != "best" and not args.iteration.isdecimal():
        parser.error("--iteration must be best or a nonnegative integer")
    if bool(args.replay_dataset) != bool(args.camera_only or args.hardware_config):
        parser.error("--replay-dataset requires exactly one of --camera-only or --hardware-config")
    import torch

    torch.set_num_threads(1)
    selection = prepare(args.run, args.iteration, args.artifacts.resolve(), fetch_sim_inputs=args.with_sim_inputs)
    if args.replay_dataset:
        if __package__:
            from .twocam_deploy import ReplayConfig, replay
        else:
            from twocam_deploy import ReplayConfig, replay
        model = Path(selection["openvino"])
        mode = "camera_only" if args.camera_only else "measured"
        report = model.parent / f"replay_{model.name}_{mode}.json"
        settings = ReplayConfig(
            args.replay_dataset,
            model,
            camera_only=args.camera_only,
            hardware_config=args.hardware_config,
            compare_checkpoint=Path(selection["checkpoint"]),
            report=report,
        )
        selection["replay"] = {"report": str(report), **replay(settings)}
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
