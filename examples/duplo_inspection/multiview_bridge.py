# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Replay multiview reference clips and audit native MotionDisco/FARO contacts.

Run from the Studio root with the sibling MotionDisco environment; see the
command printed by ``--help``. This validates contact schedules and physics,
not FARO's fixed-base optimizer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from multiview_data import ContactGroups, certify

ROOT = Path(__file__).resolve().parents[2]
MD = ROOT.parent / "motiondisco"
sys.path.insert(0, str(MD / "examples" / "loco_manipulation"))
sys.path.insert(0, str(MD / "submodules" / "faro" / "src"))
from faro.utils.contact_validation import validate_contact_mode, validate_contact_transition  # noqa: E402
from plan_checks import event_modes, schedule_errors  # noqa: E402
from plan_signature import plan_signature  # noqa: E402

# Native FARO box feature order: top, left, front, right, back, bottom.
LOCAL_FACE = {name: i for i, name in enumerate(("+z", "+y", "+x", "-y", "-x", "-z"), start=1)}
TABLE_ID = 1
FACE_ID = {face: TABLE_ID + local for face, local in LOCAL_FACE.items()}


class _Scene:
    include_robot_ees = True

    class features:
        by_id = {
            TABLE_ID: (("obj", "table"), 1),
            **{fid: (("obj", "duplo_brick"), LOCAL_FACE[face]) for face, fid in FACE_ID.items()},
        }

        @classmethod
        def owner(cls, fid):
            return cls.by_id[fid][0]


def face_from_local(point: np.ndarray) -> str:
    axis = int(np.argmax(np.abs(point)))
    return ("+" if point[axis] >= 0 else "-") + "xyz"[axis]


def frame_contacts(model, data, group):
    """Read actual MuJoCo contacts, including all four collidable studs."""
    brick_body = model.body("duplo_brick").id
    rot = data.xmat[brick_body].reshape(3, 3)
    contacts = {"fixed_jaw": set(), "moving_jaw": set(), "table": set()}
    force = np.empty(6)
    for index, c in enumerate(data.contact[: data.ncon]):
        if c.dist > 0 or (c.geom1 not in group.brick and c.geom2 not in group.brick):
            continue
        brick_geom = c.geom1 if c.geom1 in group.brick else c.geom2
        other = c.geom2 if brick_geom == c.geom1 else c.geom1
        # The first contact-frame axis points from geom1 to geom2.
        normal = np.asarray(c.frame)[:3] * (1 if brick_geom == c.geom1 else -1)
        face = face_from_local(rot.T @ normal)
        if other in group.support:
            contacts["table"].add(face)
        elif other in group.fixed or other in group.moving:
            mujoco.mj_contactForce(model, data, index, force)
            if force[0] > 1e-5:
                contacts["moving_jaw" if other in group.moving else "fixed_jaw"].add(face)
    return contacts


def replay(model, ref, index, length, controls):
    data = mujoco.MjData(model)
    probe = mujoco.MjData(model)
    group = ContactGroups(model)
    data.qpos[:] = ref["qpos"][index, 0]
    data.qvel[:] = ref["qvel"][index, 0]
    data.ctrl[:] = data.qpos[:6]
    mujoco.mj_forward(model, data)
    contact_samples = []
    states, velocities = np.empty((length, model.nq)), np.empty((length, model.nv))
    for frame in range(length):
        if frame:
            for control in controls[frame - 1]:
                data.ctrl[:] = control
                mujoco.mj_step(model, data)
        states[frame], velocities[frame] = data.qpos, data.qvel
        probe.qpos[:], probe.qvel[:], probe.ctrl[:] = data.qpos, data.qvel, data.ctrl
        mujoco.mj_forward(model, probe)
        contact_samples.append(frame_contacts(model, probe, group))
    binary = np.array([[bool(c[key]) for key in ("fixed_jaw", "moving_jaw", "table")] for c in contact_samples])
    disagreements = int(np.any(binary != ref["contacts"][index, :length], axis=1).sum())
    error = float(np.max(np.abs(states - ref["qpos"][index, :length])))
    audit = certify(model, np.arange(length) * 0.02, states, velocities, ref["phase"][index, :length], binary, stride=4)
    return disagreements, error, contact_samples, audit


def mode(contacts, previous):
    def one(channel):
        faces = contacts[channel]
        features = [FACE_ID[f] for f in sorted(faces)]
        if previous and previous[channel] and previous[channel][0] in features:
            return previous[channel]
        return (features[0], 1) if features else ()

    support = contacts["table"]
    obj = (LOCAL_FACE[sorted(support)[0]], TABLE_ID, 1) if support else ()
    if previous and previous["duplo_brick"] and previous["duplo_brick"][0] in {LOCAL_FACE[f] for f in support}:
        obj = previous["duplo_brick"]
    return {"fixed_jaw": one("fixed_jaw"), "moving_jaw": one("moving_jaw"), "duplo_brick": obj}


def faro_mode(m):
    return {
        ("ee", "so101", "fixed_jaw"): m["fixed_jaw"],
        ("ee", "so101", "moving_jaw"): m["moving_jaw"],
        ("obj", "duplo_brick"): m["duplo_brick"],
    }


def feature_schedule(measured):
    """Express a continuous roll between adjacent faces in the single-feature planner format."""
    native = []
    boundaries = []
    for index, current in enumerate(measured):
        if index:
            previous = measured[index - 1]
            crossing = [
                key for key in current if current[key] and previous[key] and current[key][:-1] != previous[key][:-1]
            ]
            if crossing:
                # Native channels require a feature to be released before the next
                # feature is engaged, even on the same continuously held body.
                native.append({key: () if key in crossing else previous[key] for key in current})
                boundaries.append({"before_measured_mode": index, "native_mode": len(native) - 1, "channels": crossing})
        native.append(current)
    return native, boundaries


def plan_scene(scene_path: str, references: str, clip_index: int = 0):
    """Shinka candidate entry point: return saved controls for one scene."""
    with np.load(references, allow_pickle=False) as archive:
        controls = archive["controls"][clip_index]
        length = int(archive["lengths"][clip_index])
    return controls[: length - 1].reshape(-1, 6)


def inspect(scene_path: Path, refs_path: Path, clips: list[int], shinka_dir: Path) -> dict:
    from shinka.core.wrap_eval import run_shinka_eval
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    with np.load(refs_path, allow_pickle=False) as archive:
        # NpzFile lazily inflates a compressed member for every indexed access.
        refs = {key: archive[key] for key in archive.files}
    rows = []
    for i in clips:
        length = int(refs["lengths"][i])
        mismatches, state_error, sampled, physics_audit = replay(
            model, refs, i, length, refs["controls"][i, : length - 1]
        )
        # Compress only identical adjacent actual contact modes; phase stays independently reported.
        modes, spans = [], []
        phases = refs["phase"][i, :length]
        for f, c in enumerate(sampled):
            m = mode(c, modes[-1] if modes else None)
            if not modes or m != modes[-1]:
                modes.append(m)
            faces = {k: sorted(v) for k, v in c.items()}
            if not spans or spans[-1]["actual_contact_faces"] != faces or spans[-1]["phase"] != str(phases[f]):
                spans.append({
                    "first_state": f,
                    "last_state": f,
                    "phase": str(phases[f]),
                    "measured_mode_index": len(modes) - 1,
                    "actual_contact_faces": faces,
                })
            else:
                spans[-1]["last_state"] = f
        native, boundaries = feature_schedule(modes)
        for span in spans:
            measured_index = span["measured_mode_index"]
            span["native_mode_index"] = measured_index + sum(
                b["before_measured_mode"] <= measured_index for b in boundaries
            )
        measured_plan = {k: [m[k] for m in modes] for k in modes[0]}
        plan = {k: [m[k] for m in native] for k in modes[0]}
        faro_errors = []
        for j, m in enumerate(native):
            try:
                validate_contact_mode(_Scene(), faro_mode(m))
                if j:
                    validate_contact_transition(_Scene(), faro_mode(native[j - 1]), faro_mode(m))
            except (ValueError, KeyError) as exc:
                faro_errors.append(f"mode {j}: {exc}")
        rows.append({
            "clip_index": i,
            "clip_id": int(refs["clip_ids"][i]),
            "duration_s": float((length - 1) * 0.02),
            "phase_count": len(set(map(str, phases))),
            "physics_replay_contact_mismatch_states": mismatches,
            "max_qpos_replay_error_rad_or_m": state_error,
            "actual_contact_modes": len(modes),
            "six_face_hover_audit": physics_audit,
            "ambiguous_multi_face_contact_states": sum(sum(len(v) > 1 for v in c.values()) > 0 for c in sampled),
            "face_selection_policy": "retain the prior face while touching it, then choose the first observed face by name. Each measured span retains all faces.",
            "motiondisco": {
                "signature": plan_signature(plan),
                "event_modes": event_modes(plan),
                "schedule_errors": schedule_errors(plan),
                "native_plan": plan,
                "measured_schedule_errors": schedule_errors(measured_plan),
                "symbolic_feature_release_boundaries": boundaries,
            },
            "faro": {"contact_errors": faro_errors, "optimizer_run": False},
            "mode_spans": spans,
        })

    def valid_controls(controls):
        arr = np.asarray(controls)
        expected = (int(refs["lengths"][clips[0]]) - 1) * 4
        valid = arr.shape == (expected, 6) and np.isfinite(arr).all()
        return (bool(valid), None if valid else f"Expected {expected} rows of finite six-joint controls")

    def candidate_metrics(results):
        index = clips[0]
        length = int(refs["lengths"][index])
        _, _, _, audit = replay(model, refs, index, length, np.asarray(results[0]).reshape(length - 1, 4, 6))
        return {
            "combined_score": float(audit["ready_for_vla"]),
            "control_steps": len(results[0]),
            "faces_acquired": len(audit["shots"]),
            "supported_regrasps": len(audit["supported_regrasps"]),
            "oriented_held_hover": audit["stable_oriented_hover"],
            "clips": 1,
        }

    metrics, shinka_correct, shinka_error = run_shinka_eval(
        program_path=str(Path(__file__).resolve()),
        results_dir=str(shinka_dir),
        experiment_fn_name="plan_scene",
        num_runs=1,
        get_experiment_kwargs=lambda _: {
            "scene_path": str(scene_path.resolve()),
            "references": str(refs_path.resolve()),
            "clip_index": int(clips[0]),
        },
        validate_fn=valid_controls,
        aggregate_metrics_fn=candidate_metrics,
        verbose=False,
    )
    return {
        "scene": str(scene_path.resolve()),
        "references": str(refs_path.resolve()),
        "contact_geometry": "Body-level object contacts include brick_collision and all four collidable stud geoms; face IDs are selected in the current brick frame.",
        "faro_optimizer": {
            "run": False,
            "limitation": "FARO RobotConfig requires a leading free-flyer; SO-101 is fixed-base. This report validates native contact rules only.",
        },
        "native_shinka": {
            "correct": shinka_correct,
            "error": shinka_error,
            "metrics": metrics,
            "results_dir": str(shinka_dir.resolve()),
            "candidate": "saved reference controls",
        },
        "clips": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, default=ROOT / "artifacts/duplo_inspection/multiview/scene.xml")
    p.add_argument("--references", type=Path, default=ROOT / "artifacts/duplo_inspection/multiview/references.npz")
    p.add_argument("--clips", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--plate-rollouts", type=Path, help="Audit target contact rules in a recorded six-brick state archive")
    p.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/duplo_inspection/multiview/planner/bridge_report.json"
    )
    a = p.parse_args()
    if a.plate_rollouts:
        result = inspect_plate(a.scene, a.plate_rollouts, a.clips)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "trials"}))
        return
    result = inspect(a.scene, a.references, a.clips, a.output.parent / "shinka")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps({
            "clips": len(result["clips"]),
            "mismatches": [r["physics_replay_contact_mismatch_states"] for r in result["clips"]],
            "qpos_errors": [r["max_qpos_replay_error_rad_or_m"] for r in result["clips"]],
            "motiondisco_errors": [len(r["motiondisco"]["schedule_errors"]) for r in result["clips"]],
            "faro_errors": [len(r["faro"]["contact_errors"]) for r in result["clips"]],
            "output": str(a.output),
        })
    )


def inspect_plate(scene_path, rollouts, cases):
    """Validate measured target contacts amid five dynamic obstacles in the shared XML."""
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    if (model.nq, model.nv, model.nu) != (48, 42, 6):
        raise ValueError("Expected the six-body SO-101 plate scene")
    data, groups = mujoco.MjData(model), ContactGroups(model)
    rows = []
    with np.load(rollouts, allow_pickle=False) as archive:
        positions, velocities = archive["qpos"], archive["qvel"]
        valid = archive["valid_state"]
        if positions.shape[-1] != model.nq or velocities.shape[-1] != model.nv:
            raise ValueError("The recorded plate states must match the scene")
        for case in cases:
            measured, frames = [], np.flatnonzero(valid[case])
            for frame in frames:
                data.qpos[:], data.qvel[:] = positions[case, frame], velocities[case, frame]
                data.ctrl[:] = data.qpos[:6]
                mujoco.mj_forward(model, data)
                item = mode(frame_contacts(model, data, groups), measured[-1] if measured else None)
                if not measured or item != measured[-1]:
                    measured.append(item)
            schedule, boundaries = feature_schedule(measured)
            channels = {k: [m[k] for m in schedule] for k in schedule[0]}
            faro_errors = []
            for j, m in enumerate(schedule):
                try:
                    validate_contact_mode(_Scene(), faro_mode(m))
                    if j:
                        validate_contact_transition(_Scene(), faro_mode(schedule[j-1]), faro_mode(m))
                except (ValueError, KeyError) as exc:
                    faro_errors.append(str(exc))
            rows.append(dict(case=case, recorded_states=len(frames), measured_modes=len(measured),
                             symbolic_face_boundaries=len(boundaries), signature=plan_signature(channels),
                             motiondisco_errors=schedule_errors(channels), faro_errors=faro_errors))
    return {"scene": str(scene_path), "rollouts": str(rollouts), "mujoco_dimensions": [model.nq, model.nv, model.nu],
            "planner_scope": "Target/jaw/support contact schedule. Other five bodies are present in MuJoCo.",
            "faro_fixed_base_optimizer_run": False, "trials": rows}


if __name__ == "__main__":
    main()
