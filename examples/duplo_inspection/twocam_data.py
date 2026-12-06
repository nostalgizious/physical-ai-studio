# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Generate and certify two-camera rig inspection trajectories in bulk.

Each clip spawns the brick at a random position (disc of ``--spawn-radius`` around
the yellow plate centre) and yaw (+-45 deg covers every orientation of a 2x2
brick), runs ``TwoCamTrial`` (pick, two held views, quarter-turn set-down on the
yellow plate, regrasp, two held views, direct studs-up handoff 12 cm above the
plate) and certifies the *measured* rollout:

* physics: two acquired grasps, a supported release, a still two-jaw hover at the
  station (``TwoCamTrial.metrics``)
* cameras: every face credited by ray-tested visibility (``FaceVisibility`` at
  1920x1080 for the D415s) on the measured state at the end of each view hold,
  plus the top face from ``cam_high`` in the pre-pick view

Clutter is deliberately absent from the references: the residual PPO teacher
(``twocam_rig_plate.py``) adds five bricks around the target at every reset and
learns the clearing push itself. Static already-sorted bricks (0-3 per sorting
plate) are randomised per clip for camera realism and saved with the clip.

Nothing is tuned per clip, with one fixed fallback: bricks off the plate centre are
pinched with the moving jaw on the centre side (``SIGNED_JAW_RADIUS``), and a clip
whose signed plan fails certification is re-planned once with the unsigned pinch
(row ``replanned_unsigned``). Output (``--output``): ``audit.json`` with a row per
clip, ``clips/NNNN.npz`` per clip, and ``references.npz`` in the format of
``multiview_data.py`` (certified clips; every fifth clip is ``eval``).

    python twocam_data.py --trials 200 --workers 12 --output ../../artifacts/duplo_inspection/twocam/bank
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from face_visibility import FACE_NAMES
from multiview_data import ContactGroups
from twocam_planner import CAMERAS, TwoCamTrial, make_visibility
from twocam_scene import BRICK_HALF_Z, PLATE_FLOOR_Z, YELLOW_CENTER, place_sorted_bricks

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "artifacts/duplo_inspection/twocam/scene.xml"
# Faces the rig must credit. The underside (-z) is reported but not required:
# from 12 cm above the yellow plate neither left-side camera can see the
# fingertip face (best normal cosine 0.24 vs the 0.55 threshold).
REQUIRED_FACES = ("+x", "-x", "+y", "-y", "+z")
# Inner face of the yellow rim (plate_yellow_rim_* boxes 84 mm out, 1.5 mm half-thick)
# and the brick's footprint half-width: spawns whose footprint would cut into the rim,
# minus RIM_MARGIN, are redrawn (a 2x2 brick fits anywhere within 60 mm of the centre).
PLATE_INNER_RADIUS = 0.0825
BRICK_HALF_XY = 0.0159
RIM_MARGIN = 0.002


class RigContacts(ContactGroups):
    """Team contact groups with this scene's plate geoms as supports."""

    def __init__(self, model: mujoco.MjModel) -> None:
        super().__init__(model)
        self.support |= {i for i in range(model.ngeom) if (model.geom(i).name or "").startswith("plate_")}


def measured_views(model: mujoco.MjModel, qpos: np.ndarray, phase: np.ndarray) -> dict:
    """Face visibility per camera at the last measured sample of every view hold."""
    data = mujoco.MjData(model)
    vision = {camera: make_visibility(model, camera) for camera in CAMERAS}
    report = {}
    for name in dict.fromkeys(p for p in phase if p.startswith("view_")):
        index = int(np.flatnonzero(phase == name)[-1])
        data.qpos[:] = qpos[index]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_camlight(model, data)
        report[name] = {}
        for camera, visibility in vision.items():
            report[name][camera] = {
                face: {"visible_fraction": round(obs.visible_fraction, 3), "normal_dot": round(obs.normal_dot, 3),
                       "visible_pixels": round(obs.visible_pixels, 1)}
                for face, obs in visibility.measure(data).items() if obs.passed
            }
    return report


def generate_one(job: tuple) -> dict:
    scene, clips, index, xy, yaw = job
    started = time.time()
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.qpos0[6:9] = [xy[0], xy[1], PLATE_FLOOR_Z + BRICK_HALF_Z]
    model.qpos0[9:13] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    # Already-sorted bricks on the orange/green plates: static, for camera realism only.
    sorted_poses = place_sorted_bricks(model, np.random.default_rng([index, 7919]))
    row = {"clip_id": index, "spawn_xy_m": list(xy), "spawn_yaw_rad": yaw, "split": "eval" if index % 5 == 0 else "train",
           "sorted_bricks": int(np.isfinite(sorted_poses[:, 0]).sum())}
    result, signed = certify(model, clips, index, sorted_poses, allow_signed=True)
    if signed and not result["certified"]:
        result, _ = certify(model, clips, index, sorted_poses, allow_signed=False)
        result["replanned_unsigned"] = True
    return row | result | {"wall_s": round(time.time() - started, 1)}


def certify(model: mujoco.MjModel, clips: Path, index: int, sorted_poses: np.ndarray, allow_signed: bool) -> tuple[dict, bool]:
    """Run and certify one plan; also return whether any grasp used the signed pinch."""
    try:
        trial = TwoCamTrial(model, seed=index)
    except ValueError as error:  # start hover unreachable even at MIN_HOVER_HEIGHT
        return {"certified": False, "error": "setup: " + repr(error), "failed_phase": None}, False
    trial.allow_signed_jaw = allow_signed
    try:
        metrics = trial.run()
    except Exception as error:  # IK failure etc.: an uncertified clip, not a crash
        return {"certified": False, "error": repr(error),
                "failed_phase": trial.frames[-1]["phase"] if trial.frames else None}, trial.signed_grasps > 0
    frames = trial.frames
    t = np.asarray([0.0] + [f["time"] for f in frames])
    qpos = np.array([trial.initial_qpos] + [f["qpos"] for f in frames])
    qvel = np.array([trial.initial_qvel] + [f["qvel"] for f in frames])
    phase = np.array(["pregrasp"] + [f["phase"] for f in frames])
    # Frames are sampled every 4 physics steps; drop the 0-3 trailing steps after the last frame.
    controls = np.asarray(trial.controls_rad)[: 4 * len(frames)].reshape(-1, 4, 6)
    data, groups = mujoco.MjData(model), RigContacts(model)
    contacts, tips = [], []
    for i in range(len(t)):
        data.qpos[:], data.qvel[:] = qpos[i], qvel[i]
        data.ctrl[:] = controls[max(0, i - 1), -1] if i else qpos[0, :6]
        mujoco.mj_forward(model, data)
        contacts.append(groups.read(model, data))
        tips.append((data.geom_xpos[trial.fixed_id] + data.geom_xpos[trial.moving_id]) * 0.5)
    views = measured_views(model, qpos, phase)
    seen = {face: [f"{view}:{camera}" for view, cams in views.items() for camera, faces in cams.items() if face in faces]
            for face in FACE_NAMES}
    missing = [face for face in REQUIRED_FACES if not seen[face]]
    certified = bool(metrics["success"] and not missing)
    np.savez_compressed(clips / f"{index:04d}.npz", controls=controls.astype("f4"), qpos=qpos.astype("f4"),
                        qvel=qvel.astype("f4"), tip_midpoint=np.asarray(tips, dtype="f4"),
                        contacts=np.array(contacts), phase=phase, time=t.astype("f4"),
                        sorted_brick_poses=sorted_poses.astype("f4"))
    keep = ("success", "acquired_grasps", "supported_release_count", "final_station_error_m", "handoff_studs_tilt_deg",
            "handoff_two_jaw_fraction", "handoff_drift_m", "duration_s")
    return {k: metrics[k] for k in keep} | {
        "certified": certified, "missing_faces": missing, "underside_seen": bool(seen["-z"]), "faces_seen": seen,
        "measured_views": views, "signed_grasps": trial.signed_grasps,
        "grasp_heights_m": [[e["approach_height_m"], e["lift_height_m"]] for e in trial.grasp_events]}, trial.signed_grasps > 0


CLIP_KEYS = ("qpos", "qvel", "contacts", "tip_midpoint", "controls", "phase")


def pack(output: Path, rows: list[dict], parent: Path | None = None, id_offset: int = 10000) -> list[dict]:
    """Write ``references.npz`` (``MultiViewReferences`` layout) from certified clips.

    Clips are edge-padded to the longest; ``controls`` has one row fewer than the
    states (``[C, S-1, 4, 6]``) and ``lengths`` marks the valid states.

    With ``parent`` (an earlier ``references.npz``) the bank is additive: the parent's
    clips come first, unchanged apart from edge padding to a longer horizon, and the
    new clips follow with ``clip_id + id_offset``. ``plate_run --parent-references``
    then accepts teacher checkpoints trained on the parent.
    """
    good = [r for r in rows if r["certified"]]
    if not good:
        return good
    arrays = {key: [] for key in CLIP_KEYS}
    for row in good:
        with np.load(output / "clips" / f"{row['clip_id']:04d}.npz", allow_pickle=False) as data:
            for key in CLIP_KEYS:
                arrays[key].append(data[key])
    lengths = np.array([len(x) for x in arrays["qpos"]])
    split = np.array([r["split"] for r in good])
    clip_ids = np.array([r["clip_id"] for r in good])
    if parent is not None:
        with np.load(parent, allow_pickle=False) as old:
            if int(old["substeps"]) != 4 or float(old["physics_timestep_s"]) != 0.005:
                raise ValueError("parent bank has a different control cadence")
            clip_ids = clip_ids + id_offset
            if np.isin(clip_ids, old["clip_ids"]).any():
                raise ValueError("id_offset collides with parent clip ids")
            for key in CLIP_KEYS:
                parent_len = old["lengths"] - (key == "controls")
                arrays[key] = [x[:n] for x, n in zip(old[key], parent_len, strict=True)] + arrays[key]
            lengths = np.r_[old["lengths"], lengths]
            split = np.r_[old["split"], split]
            clip_ids = np.r_[old["clip_ids"], clip_ids]
            states = max(int(lengths.max()), old["qpos"].shape[1])
    else:
        states = int(lengths.max())
    for key, items in arrays.items():
        target = states - 1 if key == "controls" else states
        arrays[key] = np.stack([np.pad(x, [(0, target - len(x))] + [(0, 0)] * (x.ndim - 1), mode="edge") for x in items])
    np.savez_compressed(output / "references.npz", **arrays, lengths=lengths, split=split, clip_ids=clip_ids,
                        certified=np.ones(len(lengths), dtype=bool), substeps=4, physics_timestep_s=0.005)
    if parent is not None:  # the parent's padded samples must be an exact prefix
        with np.load(parent, allow_pickle=False) as old, np.load(output / "references.npz", allow_pickle=False) as new:
            count = len(old["clip_ids"])
            for key in (*CLIP_KEYS, "lengths", "split", "clip_ids", "certified"):
                before = old[key]
                after = new[key][:count] if before.ndim < 2 else new[key][:count, : before.shape[1]]
                if not np.array_equal(before, after):
                    raise ValueError(f"parent samples changed at {key}")
    return good


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/duplo_inspection/twocam/bank")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--spawn-radius", type=float, default=0.02,
                        help="Brick-centre disc around the plate centre (0.065: the whole plate)")
    parser.add_argument("--pack-only", action="store_true", help="Repack references.npz from audit.json and clips/")
    parser.add_argument("--parent", type=Path, help="Pack additively after this references.npz (see pack)")
    args = parser.parse_args()
    if args.pack_only:
        good = pack(args.output, json.loads((args.output / "audit.json").read_text()), args.parent)
        print(f"packed {len(good)} certified clips into {args.output / 'references.npz'}"
              + (f" after the {args.parent} clips" if args.parent else ""))
        return
    rng = np.random.default_rng(args.seed)
    clips = args.output / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    jobs = []
    corners = BRICK_HALF_XY * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    for i in range(args.trials):
        while True:  # area-uniform in the disc, footprint inside the rim
            radius, angle = args.spawn_radius * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            yaw = float(rng.uniform(-np.pi / 4, np.pi / 4))
            offset = radius * np.array([np.cos(angle), np.sin(angle)])
            turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            if np.linalg.norm(offset + corners @ turn.T, axis=1).max() <= PLATE_INNER_RADIUS - RIM_MARGIN:
                break
        jobs.append((args.scene, clips, i, (YELLOW_CENTER + offset).tolist(), yaw))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(generate_one, jobs):
            rows.append(row)
            status = "OK " if row["certified"] else "-- "
            detail = row.get("error") or (
                f"tilt {row['handoff_studs_tilt_deg']:.1f} deg, station {1000 * row['final_station_error_m']:.1f} mm, "
                f"missing {row['missing_faces']}, underside {row['underside_seen']}")
            print(f"{status}clip {row['clip_id']:4d}: {detail}", flush=True)
    (args.output / "audit.json").write_text(json.dumps(rows, indent=1, default=float) + "\n")
    good = pack(args.output, rows, args.parent)
    reasons = Counter("error" if "error" in r else ("physics" if not r.get("success") else "views")
                      for r in rows if not r["certified"])
    radius = np.array([np.linalg.norm(np.subtract(r["spawn_xy_m"], YELLOW_CENTER)) for r in rows])
    ok = np.array([r["certified"] for r in rows])
    edges = np.arange(0.0, args.spawn_radius + 0.015, 0.015)
    print("certified by radius: " + ", ".join(f"{1000 * lo:.0f}-{1000 * hi:.0f} mm {ok[m].sum()}/{m.sum()}" for lo, hi in
          zip(edges[:-1], edges[1:], strict=True) if (m := (radius >= lo) & (radius < hi)).any()))
    print(f"{len(good)}/{len(rows)} certified; failures {dict(reasons)}; "
          f"splits {dict(Counter(r['split'] for r in good))}; underside seen in {sum(r.get('underside_seen', False) for r in rows)}")


if __name__ == "__main__":
    main()
