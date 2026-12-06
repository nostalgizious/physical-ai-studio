"""Select on validation and compare the frozen selection on fresh, paired plate layouts.

Run from Studio with the simulation environment and its usual PYTHONPATH.
"""

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from plate_wandb import track


ROOT = Path(__file__).resolve().parent
PLATE = ROOT.parent
STUDIO = PLATE.parents[2]
PRIOR = PLATE / "teacher-inspection-prior"
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
FINAL = PROTOCOL["final"]
REFERENCES = PLATE.parent / "multiview/mixed/references.npz"
ORIGINAL = PLATE.parent / "multiview/mixed/ppo/multiview_checkpoint_000180.pt"


def read(path):
    return json.loads(path.read_text())


def save(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def rank(entry):
    m = entry["scores"]
    return (
        m["physical_inspections"],
        m["inspections_all_distractors_inside"],
        -m["wrong_brick_lifts"],
        m["cleared_and_inspected"],
        -entry["update"],
    )


def selection():
    records = []
    groups = [
        (ROOT, PROTOCOL["validation"]["checkpoints"], ["ppo", "acquisition"]),
        (PRIOR, PROTOCOL["supplementary_training"]["validation_checkpoints"], ["ppo"]),
    ]
    for directory, updates, modes in groups:
        for step in updates:
            validation = directory / f"validation-{step}"
            config = read(validation / "evaluation.json")
            if config["seed"] != PROTOCOL["validation"]["seed"] or config["training_update"] != step:
                raise ValueError(f"Unexpected validation fixture in {validation}")
            report = read(validation / "plate_audit.json")
            for mode in ["warm", *modes] if directory == ROOT and step == 120 else modes:
                label = "frozen" if directory == PRIOR else mode
                base = PLATE / "teacher" if directory == ROOT and step == 120 else directory
                summary = report[f"{mode}_trajectories"]["summary"]
                if summary["cases"] != PROTOCOL["validation"]["cases"]:
                    raise ValueError(f"Incomplete validation in {validation}")
                records.append(
                    dict(
                        label=label,
                        mode=mode,
                        update=step,
                        checkpoint=str(base / f"plate_checkpoint_{step:06d}.pt"),
                        scores=summary,
                    )
                )
    chosen = {f"{r['label']}_120": r for r in records if r["update"] == 120 and r["label"] != "frozen"}
    for label in ("ppo", "acquisition", "frozen"):
        candidates = [r for r in records if r["label"] == label and (label == "frozen" or r["update"] > 120)]
        chosen[f"selected_{label}"] = max(candidates, key=rank)
    base80 = next(row for row in records if row["label"] == "frozen" and row["update"] == 80)
    check = PLATE / PROTOCOL["regrasp_feedback_check"]["validation_directory"]
    correction = read(check / "plate_audit.json")["recenter_trajectories"]["summary"]
    config = read(check / "evaluation.json")
    if config["seed"] != PROTOCOL["validation"]["seed"] or correction["cases"] != PROTOCOL["validation"]["cases"]:
        raise ValueError("Regrasp feedback validation conditions differ")
    feedback = dict(base80, label="recenter", mode="recenter", scores=correction)
    records.append(feedback)
    if (
        correction["physical_inspections"] >= base80["scores"]["physical_inspections"] + 2
        and correction["wrong_brick_lifts"] <= base80["scores"]["wrong_brick_lifts"]
    ):
        chosen["selected_recenter"] = feedback
    result = {
        "validation": records,
        "chosen": chosen,
        "strongest_longer_on_validation": max(
            (k for k in chosen if k.startswith("selected_")), key=lambda k: rank(chosen[k])
        ),
    }
    path = ROOT / "selection.json"
    if path.exists() and read(path) != result:
        raise ValueError("The locked selection disagrees with the supplied validation scores")
    if not path.exists():
        save(path, result)
    return result


def run_command(args, log):
    with log.open("a", buffering=1) as handle:
        subprocess.run([sys.executable, "-u", *map(str, args)], check=True, stdout=handle, stderr=subprocess.STDOUT)


def evaluate(chosen):
    groups = defaultdict(list)
    for name, info in chosen.items():
        groups[info["checkpoint"]].append((name, info["mode"]))
    paths = {}
    for checkpoint, entries in groups.items():
        folder = ROOT / "final" / (Path(checkpoint).parent.name + "-" + Path(checkpoint).stem.split("_")[-1])
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "evaluation.log"
        modes = [m for _, m in entries]
        if not (folder / "evaluation.json").exists():
            run_command(
                [
                    "-m",
                    "mjlab.tasks.duplo_grasp.plate_run",
                    "eval",
                    "--scene",
                    PLATE / "scene.xml",
                    "--references",
                    REFERENCES,
                    "--warm-start",
                    ORIGINAL,
                    "--checkpoint",
                    checkpoint,
                    "--reference-split",
                    FINAL["reference_split"],
                    "--case-offset",
                    FINAL["case_offset"],
                    "--seed",
                    FINAL["seed"],
                    "--num-envs",
                    FINAL["cases"],
                    "--record-limit",
                    FINAL["cases"],
                    "--controllers",
                    *modes,
                    "--wandb-mode",
                    "online",
                    "--output",
                    folder,
                ],
                log,
            )
        meta = read(folder / "evaluation.json")
        if (
            meta["seed"] != FINAL["seed"]
            or meta["num_envs"] != FINAL["cases"]
            or set(meta["controllers"]) != set(modes)
        ):
            raise ValueError(f"Unexpected final evaluation configuration in {folder}")
        if not (folder / "plate_audit.json").exists():
            run_command(
                [
                    STUDIO / "examples/duplo_inspection/plate_audit.py",
                    "--scene",
                    PLATE / "scene.xml",
                    "--rollouts",
                    *[folder / f"{m}_trajectories.npz" for m in modes],
                    "--output",
                    folder,
                    "--workers",
                    6,
                    "--wandb",
                    "online",
                    "--name",
                    f"teacher-final-{folder.name}",
                ],
                log,
            )
        for name, mode in entries:
            paths[name] = (folder, mode)
    return paths


def paired(paths):
    fixtures, outcomes, totals, by_support, sources = None, {}, {}, {}, {}
    for name, (folder, mode) in paths.items():
        filename = folder / f"{mode}_trajectories.npz"
        with np.load(filename, allow_pickle=False) as a:
            current = {
                k: a[k]
                for k in (
                    "case_ids",
                    "clip_ids",
                    "layout_seed",
                    "colors",
                    "start_dz_m",
                    "target_mass_scale",
                    "layout_poses",
                    "target_pulse_force_n",
                )
            }
            current.update(qpos=a["qpos"][:, 0], qvel=a["qvel"][:, 0])
        if fixtures is None:
            fixtures = current
        elif any(not np.array_equal(v, fixtures[k]) for k, v in current.items()):
            raise ValueError(f"Unpaired starting conditions for {name}")
        audit = read(folder / "plate_audit.json")[f"{mode}_trajectories"]
        rows = audit["trials"]
        if len(rows) != FINAL["cases"] or not np.array_equal([r["layout_seed"] for r in rows], current["layout_seed"]):
            raise ValueError(f"Physical audit does not cover all cases for {name}")
        outcomes[name] = np.array([r["physical_inspection"] for r in rows], dtype=int)
        totals[name] = audit["summary"]
        up = 1 - 2 * np.square(current["qpos"][:, 10:12]).sum(1)
        by_support[name] = {
            label: [int(outcomes[name][mask].sum()), int(mask.sum())]
            for label, mask in {"studs_up": up > 0.7, "sideways": abs(up) <= 0.7, "studs_down": up < -0.7}.items()
            if mask.any()
        }
        sources[name] = str(filename.relative_to(STUDIO))
    clips = np.unique(fixtures["clip_ids"])
    if len(clips) != 24 or len(set(fixtures["layout_seed"].tolist())) != FINAL["cases"]:
        raise ValueError("Final batch must cover 24 held-out placements and distinct layouts")
    rng = np.random.default_rng(74131)
    draws = rng.integers(len(clips), size=(10000, len(clips)))
    differences = {}
    for name in outcomes:
        differences[name] = {}
        for base in ("warm_120", "ppo_120", "acquisition_120"):
            difference = outcomes[name] - outcomes[base]
            per_clip = np.array([difference[fixtures["clip_ids"] == clip].mean() for clip in clips])
            ci = np.quantile(100 * per_clip[draws].mean(1), [0.025, 0.975])
            differences[name][base] = dict(
                gains=int(sum(difference > 0)),
                losses=int(sum(difference < 0)),
                delta_pp=round(float(100 * difference.mean()), 2),
                paired_95pct_cluster_bootstrap_pp=ci.round(2).tolist(),
            )
    return dict(
        summary=totals,
        comparisons=differences,
        by_initial_orientation=by_support,
        rollouts=sources,
        paired_cases=FINAL["cases"],
        unique_held_out_reference_placements=len(clips),
        start_dz_mm=[float(fixtures["start_dz_m"].min() * 1000), float(fixtures["start_dz_m"].max() * 1000)],
    )


if __name__ == "__main__":
    frozen = selection()
    results = paired(evaluate(frozen["chosen"]))
    save(ROOT / "comparison.json", results)
    with track(
        ROOT / "final",
        "longer-teachers-paired-inspections",
        {"seed": FINAL["seed"], "cases": FINAL["cases"]},
        stage="comparison",
        mode="online",
    ) as run:
        for step in sorted({entry["update"] for entry in frozen["validation"]}):
            vals = {
                f"validation/{entry['label']}/{k}": v
                for entry in frozen["validation"]
                if entry["update"] == step
                for k, v in entry["scores"].items()
            }
            run.log(vals, step=step)
        run.log({f"final/{name}/{k}": v for name, row in results["summary"].items() for k, v in row.items()}, step=601)
