# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Camera student for the two-camera rig: BC, then DAgger, on the rig-v2 teacher.

The student itself is the team's ``plate_student.py`` (recurrent camera GRU,
recorded camera frontend from README "Recorded cameras for the plate student":
low and high RealSense views at the photo-fitted aim, 96x72 depth+colour, 64x48
wrist RGB, 352 features + 12 encoders). This launcher only swaps in what is
rig-specific; the team's files are not modified:

* handoff labels and the audit use the rig's inspection: faces credited from
  ``cam_low``/``cam_high`` at the recorded aim (``REQUIRED_FACES``; the underside
  is not visible from the rig), one supported regrasp (the rig plan has one), and
  a still, studs-up two-jaw hover at the rig handoff 12 cm above the yellow plate
  (the team version requires six faces, two regrasps and its own station, so on
  the rig it labels every episode as a failure)
* ``collect`` also writes ``rig_audit.json`` (per-episode audit, manifest order)
* ``eval`` also writes ``rig_audit.json`` for the student's rollouts
* ``dagger`` runs rounds of collect -> fit -> held-out eval. Round 0 is pure BC
  (teacher-driven episodes). The share of each round's episodes that the latest
  student drives (DAgger, teacher labels on the student's states) ramps linearly
  to 100% at ``--ramp-fraction`` of the rounds and stays there.

    cd physical-ai-studio
    PYTHONPATH=examples/duplo_inspection:../mjlab/src MUJOCO_GL=egl <mjlab python> \\
      examples/duplo_inspection/twocam_student.py dagger \\
      --scene artifacts/duplo_inspection/twocam/plate_scene.xml \\
      --references artifacts/duplo_inspection/twocam/bank/references.npz \\
      --teacher-checkpoint TEACHER.pt --output artifacts/duplo_inspection/twocam/student
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve()
CAMERAS = ("cam_low", "cam_high")
REQUIRED_FACES = ("+x", "-x", "+y", "-y", "+z")
# Median end of the 240 bank references (spread <4 mm); studs tilt there is 10-12 deg.
RIG_HANDOFF_M = np.array([0.1822, -0.0287, 0.1123])
HOVER_WINDOW_S = 0.48
HOVER_POSITION_M = 0.025
HOVER_TILT_DEG = 20.0
LIFT_Z_M = 0.055
_SCENE: Path | None = None
_MODEL: mujoco.MjModel | None = None
AUDITS: list[dict] = []


def aimed_model(scene: Path) -> mujoco.MjModel:
    """The rig scene with cam_low/cam_high at the README's recorded (photo-fitted) aim."""
    from plate_vision import RECORDED_OPTICS

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    center = data.geom_xpos[model.geom("plate_floor").id].copy()
    for name, (offset, right, up, fovy) in zip(CAMERAS, RECORDED_OPTICS, strict=True):
        camera = model.camera(name)
        camera.pos[:] = center + np.asarray(offset)
        camera.fovy[0] = fovy
        rotation = np.column_stack((right, up, np.cross(right, up)))
        mujoco.mju_mat2Quat(camera.quat, rotation.ravel())
    return model


def _model() -> mujoco.MjModel:
    global _MODEL
    if _MODEL is None:
        if _SCENE is None:
            raise RuntimeError("scene path not set")
        _MODEL = aimed_model(_SCENE)
    return _MODEL


def studs_tilt_deg(quat: np.ndarray) -> np.ndarray:
    x, y = quat[..., 1], quat[..., 2]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def rig_hover(time: np.ndarray, qpos: np.ndarray, qvel: np.ndarray, airborne: np.ndarray) -> bool:
    """A still, studs-up two-jaw hold at the rig handoff over the last 0.48 s."""
    first = max(0, int(np.searchsorted(time, time[-1] - HOVER_WINDOW_S + 1e-5, side="right")) - 1)
    tail = slice(first, None)
    positions = qpos[tail, 6:9]
    return bool(
        time[-1] - time[first] >= HOVER_WINDOW_S - 1e-5
        and airborne[tail].all()
        and np.linalg.norm(positions - RIG_HANDOFF_M, axis=1).max() <= HOVER_POSITION_M
        and studs_tilt_deg(qpos[tail, 9:13]).max() <= HOVER_TILT_DEG
        and np.linalg.norm(positions[:, None] - positions[None], axis=-1).max() <= 0.003
        and np.linalg.norm(qvel[tail, 6:9], axis=-1).max() <= 0.02
        and np.linalg.norm(qvel[tail, 9:12], axis=-1).max() <= 0.30
        and np.abs(qvel[tail, :6]).max() <= 0.20
    )


def rig_audit(model, times, qpos, qvel, contacts) -> tuple[np.ndarray, dict]:
    """Per-decision handoff labels and an episode audit for one six-brick rollout.

    ``contacts`` is [T, 6, 3] (fixed jaw, moving jaw, support) per brick, target first.
    """
    from multiview_data import contiguous, regrasp_windows
    from plate_audit import sustained
    from twocam_planner import make_visibility

    target = contacts[:, 0]
    airborne = target[:, 0] & target[:, 1] & ~target[:, 2] & (qpos[:, 8] > LIFT_Z_M)
    releases, reacquired = regrasp_windows(times, target, airborne)
    data = mujoco.MjData(model)
    visions = {camera: make_visibility(model, camera) for camera in CAMERAS}
    first_seen: dict[str, float] = {}
    seen_by: dict[str, list[str]] = {}
    still = np.abs(qvel[:, :6]).max(axis=1) <= 0.20
    for group in contiguous(still & airborne):
        for vision in visions.values():
            vision.reset()
        for i in group:
            data.qpos[:] = qpos[i]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_camlight(model, data)
            for camera, vision in visions.items():
                for face, obs in vision.update(data, time=float(times[i])).items():
                    if obs.passed and vision.dwell[face] + 1e-8 >= vision.min_dwell:
                        first_seen.setdefault(face, float(times[i]))
                        if camera not in seen_by.setdefault(face, []):
                            seen_by[face].append(camera)
    bystanders_z = qpos[:, 13:].reshape(len(qpos), 5, 7)[:, :, 2]
    wrong = contacts[:, 1:, :2].all(-1) & ~contacts[:, 1:, 2] & (bystanders_z > LIFT_Z_M)
    wrong_slots = [j + 1 for j, column in enumerate(wrong.T) if sustained(times, column, 0.16)]
    wrong_at = min((times[g[0]] + 0.16 for column in wrong.T for g in sustained(times, column, 0.16)), default=np.inf)
    labels = np.zeros(len(times), dtype=np.float32)
    missing = [face for face in REQUIRED_FACES if face not in first_seen]
    if not missing and reacquired:
        ready_after = max(max(first_seen[f] for f in REQUIRED_FACES), reacquired[0] + 0.24)
        for i in np.flatnonzero(airborne & (times >= ready_after - 1e-7) & (times < wrong_at - 1e-7)):
            window = slice(None, i + 1)
            labels[i] = rig_hover(times[window], qpos[window], qvel[window], airborne[window])
    from twocam_scene import YELLOW_CENTER

    off_plate = np.linalg.norm(qpos[:, 13:].reshape(len(qpos), 5, 7)[:, :, :2] - np.asarray(YELLOW_CENTER), axis=-1) > 0.090
    end = qpos[-1]
    audit = {
        "target_lift": bool(sustained(times, airborne)),
        "supported_regrasps": len(releases),
        "faces_seen": sorted(first_seen),
        "faces_seen_by": seen_by,
        "missing_faces": missing,
        "wrong_brick_slots": wrong_slots,
        "inspection": bool(labels.any() and not wrong_slots),
        "first_ready_s": float(times[np.argmax(labels)]) if labels.any() else None,
        "end_station_error_m": float(np.linalg.norm(end[6:9] - RIG_HANDOFF_M)),
        "end_studs_tilt_deg": float(studs_tilt_deg(end[9:13])),
        "bystanders_off_plate": int(off_plate[-1].sum()),
    }
    return labels, audit


def rig_handoff_labels(model, times, qpos, qvel, contacts, camera="inspection"):
    """Drop-in for ``plate_student.physical_handoff_labels`` on the rig."""
    labels, audit = rig_audit(_model(), times, qpos, qvel, contacts)
    AUDITS.append(audit)
    return labels


def summarize(rows: list[dict]) -> dict:
    count = max(1, len(rows))
    lifts = sum(bool(r["target_lift"]) for r in rows)
    inspections = sum(bool(r["inspection"]) for r in rows)
    return {
        "cases": len(rows),
        "target_lift": lifts,
        "inspection": inspections,
        "regrasped": sum(r["supported_regrasps"] >= 1 for r in rows),
        "all_faces": sum(not r["missing_faces"] for r in rows),
        "wrong_brick_lifts": sum(bool(r["wrong_brick_slots"]) for r in rows),
        "inspection_rate": inspections / count,
        "lift_rate": lifts / count,
    }


def _audit_rollout(job):
    global _SCENE
    scene, row = job
    _SCENE = scene
    labels, audit = rig_audit(_model(), row["time_s"], row["qpos"], row["qvel"], row["all_contacts"])
    return audit


def audit_rollouts(scene: Path, path: Path, workers: int = 8) -> list[dict]:
    with np.load(path, allow_pickle=False) as saved:
        qpos, qvel, contacts, times = saved["qpos"], saved["qvel"], saved["all_contacts"], saved["time_s"]
        trials = saved["trial_ids"]
    jobs = [(scene, {"qpos": qpos[i], "qvel": qvel[i], "all_contacts": contacts[i], "time_s": times[i]})
            for i in range(len(qpos))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_audit_rollout, jobs))
    for case, row in zip(trials, rows, strict=True):
        row["case_id"] = int(case)
    return rows


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n")


def run_team(argv: list[str]) -> None:
    """``plate_student`` collect/fit/eval with the rig handoff labels, plus rig audits."""
    global _SCENE
    import plate_student

    plate_student.physical_handoff_labels = rig_handoff_labels
    sys.argv = [str(Path(plate_student.__file__)), *argv]
    mode = argv[0]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--output", type=Path)
    known, _ = parser.parse_known_args(argv[1:])
    _SCENE = known.scene
    plate_student.main()
    if mode == "collect":
        manifest = json.loads((known.output / "collection.json").read_text())
        rows = [dict(audit, case_id=episode["case_id"]) for audit, episode in zip(AUDITS, manifest["episodes"], strict=True)]
        write_json(known.output / "rig_audit.json", {"summary": summarize(rows), "trials": rows})
    elif mode == "eval":
        rows = audit_rollouts(known.scene, known.output / "rollouts.npz")
        write_json(known.output / "rig_audit.json", {"summary": summarize(rows), "trials": rows})


# ---------------------------------------------------------------- DAgger rounds
def _launch(argv: list[str], log: Path) -> subprocess.Popen:
    stream = log.open("w")
    return subprocess.Popen([sys.executable, str(HERE), *argv], stdout=stream, stderr=subprocess.STDOUT)


def _wait(processes: list[tuple[subprocess.Popen, Path]]) -> None:
    for process, log in processes:
        if process.wait():
            raise RuntimeError(f"{log} failed:\n{log.read_text()[-3000:]}")


def _shards(offset: int, total: int, shards: int) -> list[tuple[int, int]]:
    sizes = [total // shards + (k < total % shards) for k in range(shards)]
    result, start = [], offset
    for size in sizes:
        if size:
            result.append((start, size))
            start += size
    return result


def dagger(args: argparse.Namespace) -> None:
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    common = ["--scene", str(args.scene), "--references", str(args.references), "--teacher-checkpoint",
              str(args.teacher_checkpoint), "--rig-v2", "--batch-size", str(args.batch_size),
              "--camera-every", str(args.camera_every), "--wandb-mode", "disabled"]
    datasets: list[Path] = []
    student: Path | None = None
    next_case = args.case_offset
    ramp_rounds = max(1.0, args.ramp_fraction * args.rounds)
    progress = out / "dagger.jsonl"
    # Teacher on the same held-out starts as every student evaluation, same rig audit.
    teacher_eval = out / "teacher_eval"
    if args.teacher_eval and not (teacher_eval / "rig_audit.json").exists():
        jobs = []
        for k, (offset, count) in enumerate(_shards(0, args.eval_trials, args.eval_shards)):
            shard = teacher_eval / f"shard{k}"
            shard.mkdir(parents=True, exist_ok=True)
            jobs.append((_launch(["collect", *common, "--profile", "recorded", "--split", "eval", "--seed",
                                  str(args.eval_seed), "--case-offset", str(offset), "--trials", str(count),
                                  "--output", str(shard)], shard / "log.txt"), shard / "log.txt"))
        _wait(jobs)
        rows = [row for k in range(len(jobs)) for row in json.loads((teacher_eval / f"shard{k}/rig_audit.json").read_text())["trials"]]
        write_json(teacher_eval / "rig_audit.json", {"summary": summarize(rows), "trials": rows})
        print("teacher held-out", summarize(rows), flush=True)
    # Resume after the last round recorded in dagger.jsonl; a partial round is redone.
    done = len(progress.read_text().splitlines()) if progress.exists() else 0
    for r in range(done):
        round_dir = out / f"round{r:02d}"
        for shard in sorted(round_dir.glob("bc*")) + sorted(round_dir.glob("dagger*")):
            manifest = json.loads((shard / "collection.json").read_text())
            datasets.append(shard)
            next_case = max(next_case, 1 + max(e["case_id"] for e in manifest["episodes"]))
        student = round_dir / "fit" / "student.pt"
    if done:
        print(f"resuming at round {done}: {len(datasets)} datasets, next case {next_case}", flush=True)
    for r in range(done, args.rounds):
        started = time.monotonic()
        round_dir = out / f"round{r:02d}"
        if round_dir.exists():
            import shutil

            shutil.rmtree(round_dir)
        fraction = 0.0 if student is None else min(1.0, r / ramp_rounds)
        total = args.bc_episodes if r == 0 else args.round_episodes
        n_dagger = int(round(fraction * total))
        n_bc = total - n_dagger
        # One GPU: split the shard budget between teacher- and student-driven episodes.
        bc_shards = 0 if not n_bc else args.shards if not n_dagger else min(args.shards - 1, max(1, round(args.shards * n_bc / total)))
        jobs = []
        for kind, count, extra, shards in (
            ("bc", n_bc, ["--profile", "recorded"], bc_shards),
            ("dagger", n_dagger, ["--student-checkpoint", str(student), "--teacher-mix", "0"], args.shards - bc_shards),
        ):
            if not count:
                continue
            for k, (offset, size) in enumerate(_shards(next_case, count, shards)):
                shard = round_dir / f"{kind}{k}"
                shard.mkdir(parents=True, exist_ok=True)
                jobs.append((_launch(["collect", *common, *extra, "--split", "train", "--seed", str(args.seed),
                                      "--case-offset", str(offset), "--trials", str(size), "--output", str(shard)],
                                     shard / "log.txt"), shard / "log.txt"))
                datasets.append(shard)
            next_case += count
        _wait(jobs)
        collected = time.monotonic()
        final = r == args.rounds - 1
        fit_dir = round_dir / "fit"
        fit_dir.mkdir(parents=True, exist_ok=True)
        fit_argv = ["fit", "--datasets", *map(str, datasets), "--epochs", str(args.final_epochs if final else args.epochs),
                    "--hidden", str(args.hidden), "--lookahead", str(args.lookahead), "--device", args.fit_device,
                    "--seed", str(args.seed + r), "--log-every", "10", "--output", str(fit_dir), "--wandb-mode", "disabled"]
        _wait([(_launch(fit_argv, fit_dir / "log.txt"), fit_dir / "log.txt")])
        student = fit_dir / "student.pt"
        fitted = time.monotonic()
        summary = None
        if args.eval_trials and (final or r % args.eval_every == 0):
            eval_dir = round_dir / "eval"
            jobs = []
            for k, (offset, count) in enumerate(_shards(0, args.eval_trials, args.eval_shards)):
                shard = eval_dir / f"shard{k}"
                shard.mkdir(parents=True, exist_ok=True)
                jobs.append((_launch(["eval", *common, "--student-checkpoint", str(student), "--seed", str(args.eval_seed),
                                      "--case-offset", str(offset), "--trials", str(count), "--duration",
                                      str(args.eval_duration), "--output", str(shard)], shard / "log.txt"), shard / "log.txt"))
            _wait(jobs)
            rows = [row for k in range(len(jobs)) for row in json.loads((eval_dir / f"shard{k}/rig_audit.json").read_text())["trials"]]
            summary = summarize(rows)
            write_json(eval_dir / "rig_audit.json", {"summary": summary, "trials": rows})
        training = json.loads((fit_dir / "training.json").read_text())
        best = min(training["history"], key=lambda row: row["validation_loss"])
        row = {"round": r, "dagger_fraction": fraction, "bc_episodes": n_bc, "dagger_episodes": n_dagger,
               "datasets": len(datasets), "training_episodes": training["training_episodes"],
               "best_epoch": best["epoch"], "validation_rmse_rad": best["validation_command_rmse_rad"],
               "collect_s": round(collected - started), "fit_s": round(fitted - collected),
               "eval_s": round(time.monotonic() - fitted), "student": str(student), "eval": summary}
        with progress.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in {"collect", "fit", "eval"}:
        run_team(sys.argv[1:])
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    audit = sub.add_parser("audit", help="Rig audit of plate_student eval rollouts.npz files")
    audit.add_argument("--scene", type=Path, required=True)
    audit.add_argument("--rollouts", type=Path, nargs="+", required=True)
    run = sub.add_parser("dagger")
    run.add_argument("--scene", type=Path, required=True)
    run.add_argument("--references", type=Path, required=True)
    run.add_argument("--teacher-checkpoint", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--rounds", type=int, default=10)
    run.add_argument("--ramp-fraction", type=float, default=0.5, help="Share of rounds by which 100%% of episodes are DAgger")
    run.add_argument("--bc-episodes", type=int, default=128)
    run.add_argument("--round-episodes", type=int, default=48)
    run.add_argument("--shards", type=int, default=6)
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--camera-every", type=int, default=2)
    run.add_argument("--epochs", type=int, default=60)
    run.add_argument("--final-epochs", type=int, default=150)
    run.add_argument("--hidden", type=int, default=192)
    run.add_argument("--lookahead", type=int, default=5)
    run.add_argument("--fit-device", default="cuda:0")
    run.add_argument("--eval-trials", type=int, default=48)
    run.add_argument("--eval-shards", type=int, default=6)
    run.add_argument("--eval-every", type=int, default=1)
    run.add_argument("--eval-duration", type=float, default=40.0)
    run.add_argument("--eval-seed", type=int, default=90210)
    run.add_argument("--teacher-eval", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--case-offset", type=int, default=0)
    run.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    if args.mode == "audit":
        for path in args.rollouts:
            rows = audit_rollouts(args.scene, path)
            print(path, json.dumps(summarize(rows)))
            write_json(path.with_name("rig_audit.json"), {"summary": summarize(rows), "trials": rows})
        return
    dagger(args)


if __name__ == "__main__":
    main()
