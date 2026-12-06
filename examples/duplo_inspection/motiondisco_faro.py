# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Inspect a measured SO-101 rollout with MotionDisco and FARO contact rules.

This is an adapter for the *same* MuJoCo XML and measured states produced by
trajectory.py. It evaluates a discrete contact schedule; FARO optimization is
reported separately because RobotConfig currently requires a free-flyer.

Run: python motiondisco_faro.py --rollout artifacts/duplo_inspection/trial_000.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

STUDIO_ROOT = Path(__file__).resolve().parents[2]
MOTIONDISCO_ROOT = STUDIO_ROOT.parent / "motiondisco"
sys.path.insert(0, str(MOTIONDISCO_ROOT / "examples" / "loco_manipulation"))
sys.path.insert(0, str(MOTIONDISCO_ROOT / "submodules" / "faro" / "src"))

from faro.utils.contact_validation import (  # noqa: E402
    validate_contact_mode,
    validate_contact_transition,
)
from plan_checks import event_modes, schedule_errors  # noqa: E402
from plan_signature import plan_signature  # noqa: E402

for native_function in (schedule_errors, plan_signature, validate_contact_mode):
    source = Path(native_function.__code__.co_filename).resolve()
    if not source.is_relative_to(MOTIONDISCO_ROOT.resolve()):
        raise RuntimeError(f"Native adapter imported code outside sibling MotionDisco checkout: {source}")


FACES = ("top", "left", "front", "right", "back", "bottom")
TABLE_FEATURE = 1
BRICK_FEATURES = {face: i + 2 for i, face in enumerate(FACES)}
CHANNELS = ("fixed_jaw", "moving_jaw", "duplo_brick")


class _Features:
    """FARO FeatureIndex IDs for the reduced table/brick/jaw scene."""

    by_id = {
        TABLE_FEATURE: (("obj", "table"), 1),
        **{fid: (("obj", "duplo_brick"), i + 1) for i, fid in enumerate(BRICK_FEATURES.values())},
    }

    def owner(self, feature_id: int) -> tuple[str, str]:
        return self.by_id[feature_id][0]


class _Scene:
    """The subset of FARO Scene required by native contact validation."""

    include_robot_ees = True
    features = _Features()


def _jaw_face(frame: dict, side: str) -> str:
    """Choose the contacted box face from the measured jaw tip in brick coordinates."""
    tip = np.asarray(frame[f"{side}_tip_pos"], dtype=float)
    brick = np.asarray(frame["brick_pos"], dtype=float)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(frame["brick_quat"], dtype=float))
    local = rotation.reshape(3, 3).T @ (tip - brick)
    # Jaws pinch across Y. A face change due to measured slip is kept: the
    # native schedule check must see it instead of receiving a repaired plan.
    axis = int(np.argmax(np.abs(local[:2])))
    return ("front" if local[0] >= 0 else "back") if axis == 0 else ("left" if local[1] >= 0 else "right")


def _frame_mode(frame: dict) -> dict[str, tuple[int, ...]]:
    c = frame["contacts"]
    return {
        "fixed_jaw": (BRICK_FEATURES[_jaw_face(frame, "fixed")], 1) if c["fixed_jaw"] else (),
        "moving_jaw": (BRICK_FEATURES[_jaw_face(frame, "moving")], 1) if c["moving_jaw"] else (),
        "duplo_brick": (6, TABLE_FEATURE, 1) if c["table"] else (),
    }


def _faro_mode(mode: dict[str, tuple[int, ...]]) -> dict[tuple[str, ...], tuple[int, ...]]:
    return {
        ("ee", "so101", "fixed_jaw"): mode["fixed_jaw"],
        ("ee", "so101", "moving_jaw"): mode["moving_jaw"],
        ("obj", "duplo_brick"): mode["duplo_brick"],
    }


def inspect(rollout: Path) -> dict:
    payload = json.loads(rollout.read_text(encoding="utf-8"))
    if not payload["frames"]:
        raise ValueError("Rollout contains no measured frames")
    scene_path = rollout.parent / payload["scene"]
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    if model.nq != payload["qpos_size"] or model.nv != payload["qvel_size"]:
        raise ValueError("Rollout state dimensions differ from the saved scene")
    if model.njnt != 7 or model.nq != 13 or model.nv != 12:
        raise ValueError("Expected the six-joint fixed-base SO-101 and one free brick")
    if tuple(payload["joint_order"]) != (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ):
        raise ValueError("Unexpected robot joint order")
    for name in ("duplo_brick", "brick_collision", "table", "fixed_jaw_sph_tip1", "moving_jaw_sph_tip1"):
        if name == "duplo_brick":
            model.body(name)
        else:
            model.geom(name)

    data = mujoco.MjData(model)
    brick_geom = model.geom("brick_collision").id
    table_geom = model.geom("table").id
    moving_body = model.body("moving_jaw_so101_v1").id
    fixed_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("fixed_jaw_")}
    moving_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] == moving_body}
    contact_replay_mismatches = 0

    # Consecutive identical measured contact states form one mode. Every
    # transition is retained, including contact chatter and invalid switches.
    modes: list[dict[str, tuple[int, ...]]] = []
    spans: list[dict] = []
    for frame in payload["frames"]:
        if len(frame["qpos"]) != model.nq or len(frame["qvel"]) != model.nv:
            raise ValueError("Frame state dimensions differ from the saved scene")
        data.qpos[:] = frame["qpos"]
        data.qvel[:] = frame["qvel"]
        mujoco.mj_forward(model, data)
        observed = {"fixed_jaw": False, "moving_jaw": False, "table": False}
        for contact in data.contact[: data.ncon]:
            if brick_geom not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == brick_geom else contact.geom1
            observed["fixed_jaw"] |= other in fixed_geoms
            observed["moving_jaw"] |= other in moving_geoms
            observed["table"] |= other == table_geom
        contact_replay_mismatches += any(observed[key] != bool(frame["contacts"][key]) for key in observed)
        mode = _frame_mode(frame)
        if not modes or mode != modes[-1]:
            modes.append(mode)
            spans.append({"start_s": frame["time"], "end_s": frame["time"], "phase_start": frame["phase"], "frames": 0})
        spans[-1]["end_s"] = frame["time"]
        spans[-1]["frames"] += 1

    plan = {channel: [mode[channel] for mode in modes] for channel in CHANNELS}
    faro_errors = []
    scene = _Scene()
    for i, mode in enumerate(modes):
        try:
            validate_contact_mode(scene, _faro_mode(mode))
        except (ValueError, KeyError) as exc:
            faro_errors.append(f"mode {i}: {exc}")
        if i:
            try:
                validate_contact_transition(scene, _faro_mode(modes[i - 1]), _faro_mode(mode))
            except (ValueError, KeyError) as exc:
                faro_errors.append(f"mode {i - 1}->{i}: {exc}")

    # FARO's native Scene model can represent a plane and a movable box with
    # these exact dimensions. Its robot config rejects fixed-base Pinocchio
    # models before KSO/TO, so this is a contact-schema adapter, not a solve.
    return {
        "schema_version": 1,
        "source_rollout": str(rollout.resolve()),
        "source_scene": str(scene_path.resolve()),
        "same_scene_verified": True,
        "native_sources": {
            "motiondisco_plan_checks": str(Path(schedule_errors.__code__.co_filename).resolve()),
            "motiondisco_plan_signature": str(Path(plan_signature.__code__.co_filename).resolve()),
            "faro_contact_validation": str(Path(validate_contact_mode.__code__.co_filename).resolve()),
        },
        "contact_replay_mismatch_frames": contact_replay_mismatches,
        "mujoco_dimensions": {"nq": model.nq, "nv": model.nv, "robot_joints": 6, "brick_free_joint": True},
        "faro_geometry": {
            "table": {"type": "Plane", "half_extents_m": [0.7, 0.7]},
            "duplo_brick": {"type": "MovableBox", "half_extents_m": payload["brick_half_size_m"], "mass_kg": 0.003},
        },
        "contact_feature_ids": {
            "table.surface": TABLE_FEATURE,
            **{f"duplo_brick.{face}": fid for face, fid in BRICK_FEATURES.items()},
        },
        "motiondisco": {
            "native_modules": ["plan_checks", "plan_signature"],
            "modes": len(modes),
            "event_modes": event_modes(plan),
            "signature": plan_signature(plan),
            "schedule_errors": schedule_errors(plan),
        },
        "faro": {
            "native_module": "faro.utils.contact_validation",
            "contact_errors": faro_errors,
            "optimizer_run": False,
            "optimizer_blocker": "RobotConfig requires a leading free-flyer joint; SO-101 has six fixed-base hinges. "
            "FARO KSO/TO also needs Pinocchio, CasADi, coal, and its native solver stack.",
        },
        "mode_spans": [{**span, "contacts": {k: list(v) for k, v in mode.items()}} for span, mode in zip(spans, modes)],
        "rollout_metrics": payload["metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/duplo_inspection/planner.json"))
    args = parser.parse_args()
    result = inspect(args.rollout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps({
            "modes": result["motiondisco"]["modes"],
            "motiondisco_schedule_errors": len(result["motiondisco"]["schedule_errors"]),
            "faro_contact_errors": len(result["faro"]["contact_errors"]),
            "optimizer_run": False,
        })
    )


if __name__ == "__main__":
    main()
