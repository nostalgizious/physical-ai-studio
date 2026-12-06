# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: file-ignore[implicit-namespace-package, missing-type-function-argument, missing-return-type-undocumented-public-function, undocumented-public-function, global-statement, too-many-locals, too-many-branches, literal-membership, magic-value-comparison, unnecessary-collection-call, unnecessary-assign, raise-vanilla-args, raw-string-in-exception, f-string-in-exception, print]
"""Generate and certify additive six-body, native MuJoCo inspection references."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from plate_audit import MeasuredContacts, audit_row
from plate_scene import sample_layout, set_appearance

FIELDS = ("qpos", "qvel", "phase", "contacts", "tip_midpoint", "controls")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def init_worker(scene, bank_path):
    global MODEL, BANK, MONITOR, TIPS
    MODEL = mujoco.MjModel.from_xml_path(str(scene))
    with np.load(bank_path, allow_pickle=False) as f:
        BANK = {key: f[key] for key in (*FIELDS, "lengths", "clip_ids", "split", "start_family")}
    MONITOR = MeasuredContacts(MODEL)
    TIPS = [MODEL.geom(name).id for name in ("fixed_jaw_sph_tip1", "moving_jaw_sph_tip1")]


def simulate(job):
    attempt, source, layout_seed, slot = job
    tic = time.monotonic()
    length = int(BANK["lengths"][source])
    layout = sample_layout(BANK["qpos"][source, 0, 6:13], layout_seed, target_slot=slot)
    set_appearance(MODEL, layout.colors)
    data = mujoco.MjData(MODEL)
    data.qpos[:6] = BANK["qpos"][source, 0, :6]
    data.qpos[6:] = layout.poses.ravel()
    data.qvel[:12] = BANK["qvel"][source, 0]
    data.ctrl[:] = data.qpos[:6]
    mujoco.mj_forward(MODEL, data)
    initial_qpos, initial_qvel, initial_ctrl = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()
    qpos = np.empty((length, 48), dtype=np.float64)
    qvel = np.empty((length, 42), dtype=np.float64)
    contacts = np.empty((length, 6, 3), dtype=bool)
    tips = np.empty((length, 3), dtype=np.float64)
    controls = BANK["controls"][source, : length - 1].copy()
    for k in range(length):
        qpos[k], qvel[k] = data.qpos, data.qvel
        contacts[k] = MONITOR.read(MODEL, data)[0]
        tips[k] = data.geom_xpos[TIPS].mean(0)
        if k < length - 1:
            for command in controls[k]:
                data.ctrl[:] = command
                mujoco.mj_step(MODEL, data)
            mujoco.mj_forward(MODEL, data)
    time_s = np.arange(length, dtype=np.float64) * 0.02
    row = dict(
        time_s=time_s,
        qpos=qpos,
        qvel=qvel,
        contacts=contacts[:, 0],
        all_contacts=contacts,
        ctrl=np.concatenate((initial_ctrl[None], controls[:, -1])),
        colors=layout.colors,
        layout_seed=layout_seed,
        start_dz_m=0.0,
    )
    report = audit_row(MODEL, row)
    good = bool(report["physical_inspection"] and report["distractor_centers_outside_rim"] == 0)
    metadata = dict(
        attempt=attempt,
        source_index=int(source),
        source_clip_id=int(BANK["clip_ids"][source]),
        source_split=str(BANK["split"][source]),
        source_family=str(BANK["start_family"][source]),
        layout_seed=int(layout_seed),
        target_slot=int(slot),
        colors=list(layout.colors),
        initial_blockers=int(layout.blocker_count),
        accepted=good,
        elapsed_s=time.monotonic() - tic,
        audit=report,
    )
    if good:
        native = dict(
            qpos=qpos,
            qvel=qvel,
            controls=controls,
            contacts=contacts[:, 0],
            all_contacts=contacts,
            tip_midpoint=tips,
            time_s=time_s,
            initial_qpos=initial_qpos,
            initial_qvel=initial_qvel,
            initial_ctrl=initial_ctrl,
        )
        return metadata, native
    return metadata, None


def replay(native):
    data = mujoco.MjData(MODEL)
    data.qpos[:] = native["initial_qpos"]
    data.qvel[:] = native["initial_qvel"]
    data.ctrl[:] = native["initial_ctrl"]
    mujoco.mj_forward(MODEL, data)
    err = 0.0
    for k, commands in enumerate(native["controls"]):
        err = max(
            err,
            float(np.max(np.abs(data.qpos - native["qpos"][k]))),
            float(np.max(np.abs(data.qvel - native["qvel"][k]))),
        )
        for command in commands:
            data.ctrl[:] = command
            mujoco.mj_step(MODEL, data)
    err = max(
        err,
        float(np.max(np.abs(data.qpos - native["qpos"][-1]))),
        float(np.max(np.abs(data.qvel - native["qvel"][-1]))),
    )
    return err


def pack(original, accepted, output):
    with np.load(original, allow_pickle=False) as f:
        old = {key: f[key] for key in f.files}
    count = len(accepted)
    max_length = max(old["qpos"].shape[1], *(len(n["qpos"]) for _, n in accepted))
    new = {}
    for field in FIELDS:
        parts = []
        for meta, native in accepted:
            if field in ("qpos", "qvel"):
                value = native[field][:, : 13 if field == "qpos" else 12].astype(old[field].dtype)
            elif field == "contacts":
                value = native["contacts"]
            elif field == "tip_midpoint":
                value = native[field].astype(old[field].dtype)
            else:
                value = old[field][meta["source_index"], : len(native["qpos"]) - (field == "controls")]
            pad = max_length - len(value) - (field == "controls")
            parts.append(np.pad(value, [(0, pad), *([(0, 0)] * (value.ndim - 1))], mode="edge"))
        base = old[field]
        if base.shape[1] < max_length - (field == "controls"):
            base = np.pad(
                base,
                [(0, 0), (0, max_length - (field == "controls") - base.shape[1]), *([(0, 0)] * (base.ndim - 2))],
                mode="edge",
            )
        new[field] = np.concatenate((base, np.stack(parts)))
    new.update(
        lengths=np.r_[old["lengths"], [len(n["qpos"]) for _, n in accepted]],
        clip_ids=np.r_[old["clip_ids"], np.arange(200000, 200000 + count)],
        split=np.r_[old["split"], [m["source_split"] for m, _ in accepted]],
        start_family=np.r_[old["start_family"], [m["source_family"] for m, _ in accepted]],
        certified=np.r_[old["certified"], np.ones(count, bool)],
        substeps=old["substeps"],
        physics_timestep_s=old["physics_timestep_s"],
    )
    np.savez_compressed(output / "augmented.npz", **new)
    np.savez_compressed(
        output / "references.npz",
        **{key: value[len(old["clip_ids"]) :] if value.ndim else value for key, value in new.items()},
    )
    native_arrays = {}
    for key in ("qpos", "qvel", "controls", "contacts", "all_contacts", "tip_midpoint", "time_s"):
        vals = []
        for _, n in accepted:
            v = n[key]
            vals.append(np.pad(v, [(0, max_length - len(n["qpos"])), *([(0, 0)] * (v.ndim - 1))], mode="edge"))
        native_arrays[key] = np.stack(vals)
    native_arrays.update(
        lengths=np.array([len(n["qpos"]) for _, n in accepted]),
        clip_ids=np.arange(200000, 200000 + count),
        source_clip_id=np.array([m["source_clip_id"] for m, _ in accepted]),
        split=np.array([m["source_split"] for m, _ in accepted]),
        start_family=np.array([m["source_family"] for m, _ in accepted]),
        colors=np.array([m["colors"] for m, _ in accepted]),
        layout_seed=np.array([m["layout_seed"] for m, _ in accepted]),
        initial_qpos=np.stack([n["initial_qpos"] for _, n in accepted]),
        initial_qvel=np.stack([n["initial_qvel"] for _, n in accepted]),
        initial_ctrl=np.stack([n["initial_ctrl"] for _, n in accepted]),
        valid_state=np.arange(max_length)[None, :] < np.array([len(n["qpos"]) for _, n in accepted])[:, None],
        substeps=np.array(4),
        physics_timestep_s=np.array(0.005),
    )
    np.savez_compressed(output / "native_full.npz", **native_arrays)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.references, allow_pickle=False) as f:
        split, family = f["split"], f["start_family"]
    groups = {
        (s, f): np.flatnonzero((split == s) & (family == f))
        for s in ("train", "eval")
        for f in ("upright", "side_pos_x")
    }
    rng = np.random.default_rng(args.seed)
    attempts, accepted = [], []
    if args.resume:
        attempts = json.loads((args.output / "attempts.json").read_text())
        jobs = [
            (m["attempt"], m["source_index"], m["layout_seed"], m["target_slot"]) for m in attempts if m["accepted"]
        ]
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_worker,
            initargs=(args.scene, args.references),
        ) as pool:
            accepted = list(pool.map(simulate, jobs))
        if not all(m["accepted"] and n is not None for m, n in accepted):
            raise RuntimeError("A logged accepted trajectory failed regeneration")
    targets = {("train", "upright"): 20, ("train", "side_pos_x"): 4, ("eval", "upright"): 4, ("eval", "side_pos_x"): 2}
    for _ in range(0 if args.resume else args.max_batches):
        jobs = []
        for group, target in targets.items():
            missing = target - sum((m["source_split"], m["source_family"]) == group for m, _ in accepted)
            for _ in range(max(0, min(args.batch_per_group, missing * 2))):
                source = int(rng.choice(groups[group]))
                # Unique layout seed; cycle target appearances and blocker-density proposal.
                layout_seed = int(rng.integers(1, 2**31 // 6)) * 6 + (len(attempts) + len(jobs)) % 6
                jobs.append((len(attempts) + len(jobs), source, layout_seed, (len(attempts) + len(jobs)) % 6))
        if not jobs:
            break
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_worker,
            initargs=(args.scene, args.references),
        ) as pool:
            for meta, native in pool.map(simulate, jobs):
                group = (meta["source_split"], meta["source_family"])
                if (
                    native is not None
                    and sum((m["source_split"], m["source_family"]) == group for m, _ in accepted) < targets[group]
                ):
                    accepted.append((meta, native))
                elif native is not None:
                    meta["accepted"] = False
                    meta["rejection_reason"] = "partition_quota_filled"
                attempts.append(meta)
                print(
                    f"attempt {meta['attempt']} {group} {meta['source_clip_id']} "
                    f"{'PASS' if meta['accepted'] else 'fail'} faces={meta['audit']['geometrically_visible_faces']} "
                    f"regrasps={len(meta['audit']['supported_regrasps'])} "
                    f"hover={meta['audit']['stable_oriented_hover']} "
                    f"rim={meta['audit']['distractor_centers_outside_rim']}",
                    flush=True,
                )
        (args.output / "attempts.json").write_text(json.dumps(attempts, indent=2) + "\n")
        if len(accepted) == sum(targets.values()):
            break
    if len(accepted) != sum(targets.values()):
        raise RuntimeError("Fewer than 30 certified references; inspect attempts.json and rerun")
    init_worker(args.scene, args.references)
    replay_errors = {}
    for m, n in accepted:
        set_appearance(MODEL, m["colors"])
        replay_errors[str(m["attempt"])] = replay(n)
    if max(replay_errors.values()) > 1e-9:
        raise RuntimeError(f"Native replay mismatch: {max(replay_errors.values())}")
    with TemporaryDirectory(dir=args.output) as stage:
        staging = Path(stage)
        pack(args.references, accepted, staging)
        for name in ("native_full.npz", "references.npz", "augmented.npz"):
            (staging / name).replace(args.output / name)
    manifest = dict(
        generator="plate_references.py",
        generator_sha256=sha(Path(__file__)),
        seed=args.seed,
        physics_timestep_s=0.005,
        substeps=4,
        native_exact_replay_max_error=max(replay_errors.values()),
        files={
            str(p): sha(p)
            for p in (
                args.scene,
                args.references,
                args.output / "augmented.npz",
                args.output / "references.npz",
                args.output / "native_full.npz",
            )
        },
        counts={
            f"{s}/{f}": sum((m["source_split"], m["source_family"]) == (s, f) for m, _ in accepted) for s, f in targets
        },
        clips=[m for m, _ in accepted],
        attempts=len(attempts),
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("accepted", len(accepted), "attempts", len(attempts), "replay error", max(replay_errors.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("artifacts/duplo_inspection/plate/scene.xml"))
    parser.add_argument(
        "--references",
        type=Path,
        default=Path("artifacts/duplo_inspection/multiview/mixed/references.npz"),
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/duplo_inspection/plate/clutter-references"))
    parser.add_argument("--seed", type=int, default=86510279)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-per-group", type=int, default=6)
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--resume", action="store_true", help="Regenerate only accepted jobs in attempts.json")
    run(parser.parse_args())
