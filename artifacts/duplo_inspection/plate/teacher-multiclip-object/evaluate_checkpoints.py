"""Audit the predeclared resident-pair PPO checkpoints and evaluate the frozen winner."""

import json
import subprocess
import sys
import time
from pathlib import Path

from plate_audit import metrics


HERE = Path(__file__).resolve().parent
PLATE = HERE.parent
STUDIO = PLATE.parents[2]
PLAN = json.loads((HERE / "protocol.json").read_text())
BANK = PLATE / "clutter-references/augmented.npz"
PARENT = PLATE.parent / "multiview/mixed/references.npz"
WARM = PARENT.parent / "ppo/multiview_checkpoint_000180.pt"
EXAMPLES = STUDIO / "examples/duplo_inspection"


def run(args, log):
    with log.open("a", buffering=1) as stream:
        subprocess.run([sys.executable, *map(str, args)], cwd=STUDIO, stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluate(update, fixture, modes, output):
    output.mkdir(exist_ok=True)
    log = output / "evaluation.log"
    checkpoint = HERE / f"plate_checkpoint_{update:06d}.pt"
    while not checkpoint.exists():
        time.sleep(10)
    audit = output / "plate_audit.json"
    if not (output / "evaluation.json").exists():
        cmd = [
            "-m", "mjlab.tasks.duplo_grasp.plate_run", "eval", "--scene", PLATE / "scene.xml",
            "--references", BANK, "--checkpoint", checkpoint, "--num-envs", fixture["cases"],
            "--record-limit", fixture["cases"], "--reference-split", fixture["reference_split"],
            "--seed", fixture["seed"], "--case-offset", fixture["case_offset"],
            "--output", output, "--wandb-mode", "online", "--controllers", *modes,
        ]
        if "warm" in modes:
            cmd += ["--warm-start", WARM, "--parent-references", PARENT]
        run(cmd, log)
    if not audit.exists():
        files = [output / f"{mode}_trajectories.npz" for mode in modes]
        run([EXAMPLES / "plate_audit.py", "--scene", PLATE / "scene.xml", "--rollouts", *files,
             "--workers", 4, "--output", output, "--wandb", "online", "--name", f"multiclip-{output.name}-audit"], log)
    return json.loads(audit.read_text())


def rank(scores, update):
    return (scores["physical_inspections"], scores["inspections_all_distractors_inside"], -scores["wrong_brick_lifts"],
            scores["cleared_and_inspected"], -update)


def main():
    validations = {}
    for update in PLAN["validation"]["checkpoints"]:
        output = HERE / f"validation-{update}"
        report = evaluate(update, PLAN["validation"], ["ppo"], output)
        validations[update] = report["ppo_trajectories"]["summary"]
        (HERE / "validation_scores.json").write_text(json.dumps(validations, indent=2) + "\n")
        print(f"Audited update {update} on validation layouts: {validations[update]}", flush=True)
    best = max(validations, key=lambda n: rank(validations[n], n))
    (HERE / "selected.json").write_text(json.dumps({"update": best, "validation": validations[best]}, indent=2) + "\n")
    final = HERE / "final"
    report = evaluate(best, PLAN["final"], PLAN["final"]["controllers"], final)
    import numpy as np

    scores = {}
    for mode in PLAN["final"]["controllers"]:
        name = f"{mode}_trajectories"
        with np.load(final / f"{name}.npz", allow_pickle=False) as data:
            new = np.asarray(data["clip_ids"], dtype=int) >= 200000
        trials = report[name]["trials"]
        scores[mode] = {
            "all": report[name]["summary"],
            "original_references": metrics([row for row, flag in zip(trials, new, strict=True) if not flag]),
            "clutter_references": metrics([row for row, flag in zip(trials, new, strict=True) if flag]),
        }
    (HERE / "final_scores.json").write_text(json.dumps({"selected_update": best, "controllers": scores}, indent=2) + "\n")
    run([EXAMPLES / "plate_video.py", "--scene", PLATE / "scene.xml", "--rollouts", final / "ppo_trajectories.npz",
         "--audit", final / "plate_audit.json", "--output", final / "videos", "--wandb", "online"], final / "evaluation.log")


if __name__ == "__main__":
    main()
