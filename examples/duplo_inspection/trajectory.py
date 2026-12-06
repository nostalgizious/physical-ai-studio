# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Reproducible contact-based SO-101 pickup and inspection in MuJoCo.

Run: python trajectory.py --model /path/to/robotstudio_so101/so101.xml \
    --output /tmp/duplo-rollout --seed 7 --trials 3

The saved scene XML resolves mesh paths against the supplied Menagerie asset
directory. Replay a saved frame by assigning its complete ``qpos`` and ``qvel``
to an MjData object and calling ``mj_forward``. The frames are *measured* states;
no brick state is overwritten after initialization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from defusedxml.ElementTree import parse
from scipy.optimize import least_squares

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
BRICK_HALF = (0.0159, 0.0159, 0.0096)
STATION = np.array([0.235, 0.0, 0.125])


def build_scene(model_path: str | Path, brick_xy: tuple[float, float], brick_yaw: float) -> str:
    """Extend the supplied SO-101 robot with a table and free 2x2 brick."""
    model_path = Path(model_path).resolve()
    root = parse(model_path).getroot()
    root.set("model", "so101_duplo_inspection")
    compiler = root.find("compiler")
    meshdir = Path(compiler.get("meshdir", "assets"))
    if not meshdir.is_absolute():
        compiler.set("meshdir", str((model_path.parent / meshdir).resolve()))
    world = root.find("worldbody")
    ET.SubElement(
        world,
        "light",
        {
            "name": "key_light",
            "directional": "true",
            "pos": "0.15 -0.25 0.6",
            "dir": "0.1 0.2 -1",
            "diffuse": "0.9 0.9 0.9",
            "specular": "0.25 0.25 0.25",
        },
    )
    ET.SubElement(
        world,
        "light",
        {
            "name": "fill_light",
            "directional": "true",
            "pos": "0.45 0.3 0.45",
            "dir": "-0.3 -0.2 -1",
            "diffuse": "0.5 0.5 0.55",
            "specular": "0.1 0.1 0.1",
        },
    )
    ET.SubElement(
        world,
        "geom",
        {
            "name": "table",
            "type": "plane",
            "size": "0.7 0.7 0.02",
            "pos": "0 0 0",
            "friction": "1.2 0.02 0.002",
            "rgba": "0.72 0.76 0.75 1",
            "condim": "6",
        },
    )
    # Fixed inspection camera, 20 cm from the station, looking onto the studded face.
    azimuth, elevation = np.deg2rad([240, -45])
    forward = np.array([np.cos(azimuth) * np.cos(elevation), np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    ET.SubElement(
        world,
        "camera",
        {
            "name": "inspection",
            "pos": " ".join(map(str, STATION - 0.20 * forward)),
            "xyaxes": " ".join(map(str, np.r_[right, np.cross(right, forward)])),
            "fovy": "45",
        },
    )
    ET.SubElement(
        world,
        "site",
        {
            "name": "inspection_station",
            "type": "sphere",
            "size": "0.008",
            "pos": " ".join(map(str, STATION)),
            "rgba": "0.1 0.8 0.8 0.8",
            "group": "4",
        },
    )
    brick = ET.SubElement(
        world,
        "body",
        {
            "name": "duplo_brick",
            "pos": f"{brick_xy[0]:.8f} {brick_xy[1]:.8f} {BRICK_HALF[2]:.8f}",
            "euler": f"0 0 {brick_yaw:.8f}",
        },
    )
    ET.SubElement(brick, "freejoint", {"name": "brick_free"})
    ET.SubElement(
        brick,
        "geom",
        {
            "name": "brick_collision",
            "type": "box",
            "size": " ".join(map(str, BRICK_HALF)),
            "mass": "0.003",
            "friction": "1.8 0.05 0.003",
            "condim": "6",
            "solref": "0.006 1",
            "rgba": "0.82 0.12 0.07 1",
        },
    )
    # Studs are visual only: physically the continuous top surface is a
    # deliberate simplification, and the side pinch uses the nominal 31.8 mm width.
    for ix in (-1, 1):
        for iy in (-1, 1):
            ET.SubElement(
                brick,
                "geom",
                {
                    "type": "cylinder",
                    "size": "0.0045 0.0018",
                    "pos": f"{ix * 0.008:.3f} {iy * 0.008:.3f} 0.0114",
                    "contype": "0",
                    "conaffinity": "0",
                    "mass": "0",
                    "rgba": "0.88 0.16 0.10 1",
                },
            )
    return ET.tostring(root, encoding="unicode")


class Trial:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(self.model)
        self.kin_data = mujoco.MjData(self.model)
        self.sample = mujoco.MjData(self.model)
        self.jids = [self.model.joint(name).id for name in JOINTS]
        self.qadr = [int(self.model.jnt_qposadr[j]) for j in self.jids]
        self.aids = [self.model.actuator(name).id for name in JOINTS]
        self.brick_bid = self.model.body("duplo_brick").id
        self.brick_gid = self.model.geom("brick_collision").id
        self.fixed_id = self.model.geom("fixed_jaw_sph_tip1").id
        self.moving_id = self.model.geom("moving_jaw_sph_tip1").id
        self.fixed_geoms = self._jaw_geoms("fixed")
        self.moving_geoms = self._jaw_geoms("moving")
        self.frames: list[dict] = []
        self.controls_rad: list[list[float]] = []
        self.command = np.zeros(6)
        self.phase = "settle"
        self.step_index = 0
        self._ik_cache = np.array([0.0, -0.4, 1.0, 0.7, 1.8])
        self.data.ctrl[self.aids] = self.command
        mujoco.mj_forward(self.model, self.data)
        self.initial_qpos = self.data.qpos.tolist()
        self.initial_qvel = self.data.qvel.tolist()

    def _tip_geometry(self, q: np.ndarray, opening: float) -> tuple[np.ndarray, np.ndarray]:
        self.kin_data.qpos[self.qadr[:5]] = q
        self.kin_data.qpos[self.qadr[5]] = opening
        mujoco.mj_forward(self.model, self.kin_data)
        return (self.kin_data.geom(self.fixed_id).xpos.copy(), self.kin_data.geom(self.moving_id).xpos.copy())

    def ik(self, center: np.ndarray, opening: float, seed: np.ndarray | None = None) -> np.ndarray:
        """Fit the midpoint of the physical finger tips and level the jaw axis."""
        lo = self.model.jnt_range[self.jids[:5], 0] + 0.035
        hi = self.model.jnt_range[self.jids[:5], 1] - 0.035
        # The alternative elbow branch passes near the table and then flips
        # during lift. Keep one continuous, above-table approach branch.
        hi[1] = min(hi[1], -0.05)
        lo[2] = max(lo[2], 0.25)
        start = np.clip(self._ik_cache if seed is None else seed, lo, hi)
        preferred = np.clip(np.array([0.0, -0.5, 0.95, 0.8, 1.55]), lo, hi)

        def residual(q: np.ndarray) -> np.ndarray:
            fixed, moving = self._tip_geometry(q, opening)
            axis = moving - fixed
            axis /= np.linalg.norm(axis)
            # Keep jaws across world Y and approximately level. This admits
            # small spawn yaw variation while preserving a side pinch.
            return np.r_[30 * ((fixed + moving) / 2 - center), 2.0 * axis[2], 0.65 * axis[0], 0.09 * (q - preferred)]

        candidates = [
            least_squares(residual, candidate, bounds=(lo, hi), max_nfev=80, ftol=2e-5, xtol=2e-5, gtol=2e-5)
            for candidate in (start, preferred)
        ]
        solution = min(candidates, key=lambda candidate: np.linalg.norm(candidate.fun))
        q = solution.x
        fixed, moving = self._tip_geometry(q, opening)
        error = np.linalg.norm((fixed + moving) / 2 - center)
        if error > 0.004:
            raise ValueError(f"IK target unreachable, position error {error:.3f} m")
        self._ik_cache = q.copy()
        return np.r_[q, opening]

    def _contact(self, sample: mujoco.MjData) -> dict:
        left = right = table = 0
        force = 0.0
        for i in range(sample.ncon):
            contact = sample.contact[i]
            ids = {int(contact.geom1), int(contact.geom2)}
            if self.brick_gid not in ids:
                continue
            other = int(contact.geom2 if contact.geom1 == self.brick_gid else contact.geom1)
            if other == self.model.geom("table").id:
                table += 1
            elif other in self.fixed_geoms:
                left += 1
            elif other in self.moving_geoms:
                right += 1
            if other not in self.fixed_geoms and other not in self.moving_geoms:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, sample, i, wrench)
            force += max(0.0, float(wrench[0]))
        return {"fixed_jaw": left, "moving_jaw": right, "table": table, "jaw_normal_force_N": force}

    def _jaw_geoms(self, side: str) -> set[int]:
        # Geoms on the moving jaw body are identified through body ancestry;
        # the fixed jaw's collision geoms have stable names in Menagerie.
        if side == "fixed":
            return {i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith("fixed_jaw_")}
        moving_body = self.model.body("moving_jaw_so101_v1").id
        return {i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == moving_body}

    def record(self) -> None:
        # mj_step integrates qpos after computing contacts. Recompute the
        # observations at the logged state without altering solver warm starts.
        sample = self.sample
        mujoco.mj_copyData(sample, self.model, self.data)
        mujoco.mj_forward(self.model, sample)
        brick = sample.body(self.brick_bid)
        self.frames.append({
            "time": round(float(sample.time), 5),
            "phase": self.phase,
            "commanded_joints": self.command.tolist(),
            "measured_joints": sample.qpos[self.qadr].tolist(),
            "qpos": sample.qpos.tolist(),
            "qvel": sample.qvel.tolist(),
            "brick_pos": brick.xpos.tolist(),
            "brick_quat": brick.xquat.tolist(),
            "fixed_tip_pos": sample.geom(self.fixed_id).xpos.tolist(),
            "moving_tip_pos": sample.geom(self.moving_id).xpos.tolist(),
            "contacts": self._contact(sample),
        })

    def advance(self, goal: np.ndarray, seconds: float, phase: str) -> None:
        """Apply minimum-jerk targets every physics step and sample observations every four steps."""
        self.phase = phase
        initial = self.command.copy()
        count = max(1, round(seconds / self.model.opt.timestep))
        for k in range(count):
            u = (k + 1) / count
            blend = u * u * u * (10 + u * (-15 + 6 * u))
            self.command = initial + blend * (goal - initial)
            self.data.ctrl[self.aids] = self.command
            self.controls_rad.append(self.data.ctrl.tolist())
            mujoco.mj_step(self.model, self.data)
            self.step_index += 1
            if self.step_index % 4 == 0:
                self.record()
        self.command = goal.copy()

    def pose(self) -> np.ndarray:
        return self.data.body(self.brick_bid).xpos.copy()

    def attempt(self, attempt: int) -> bool:
        brick = self.pose()
        center = np.array([brick[0], brick[1], BRICK_HALF[2] + 0.002])
        # Solve arm pose for the *closed* jaw midpoint. The moving finger
        # sweeps inward as it closes; centering the open midpoint would shove
        # the brick sideways instead of pinching it.
        approach = self.ik(center + [0, 0, 0.075], 0.16)
        approach[-1] = 0.56
        self.advance(approach, 1.25, f"approach_{attempt}")
        down = self.ik(center, 0.16)
        down[-1] = 0.56
        self.advance(down, 0.95, f"descend_{attempt}")
        pinch = down.copy()
        pinch[-1] = 0.16
        self.advance(pinch, 0.8, f"pinch_{attempt}")
        self.advance(pinch, 0.35, f"settle_grasp_{attempt}")
        lifted = self.ik(center + [0, 0, 0.105], 0.16)
        self.advance(lifted, 1.25, f"lift_{attempt}")
        return bool(self.pose()[2] - BRICK_HALF[2] > 0.055)

    def run(self) -> dict:
        self.advance(self.command, 0.3, "settle")
        success_lift = self.attempt(0)
        recovered = False
        if not success_lift:
            recovered = True
            release = self.command.copy()
            release[-1] = 0.6
            self.advance(release, 0.45, "recovery_release")
            self.advance(release, 0.35, "recovery_settle")
            success_lift = self.attempt(1)
        if success_lift:
            station = self.ik(STATION, 0.16)
            self.advance(station, 1.2, "move_to_station")
            self.advance(station, 0.6, "inspection_front")
            # A second wrist-roll view is attempted only after the brick has
            # cleared the table, and uses the same pinch command.
            alternate = station.copy()
            alternate[4] = float(
                np.clip(
                    alternate[4] + 0.28,
                    self.model.jnt_range[self.jids[4], 0] + 0.04,
                    self.model.jnt_range[self.jids[4], 1] - 0.04,
                )
            )
            self.advance(alternate, 0.8, "inspection_oblique")
            self.advance(alternate, 0.65, "inspection_hold")
        if not self.frames or self.frames[-1]["time"] < round(float(self.data.time), 5):
            self.record()
        frames = self.frames
        initial_z = BRICK_HALF[2]
        highest = max(frame["brick_pos"][2] for frame in frames)
        hold = [f for f in frames if f["phase"] == "inspection_hold"]
        final = np.asarray(frames[-1]["brick_pos"])
        hold_xyz = np.asarray([f["brick_pos"] for f in hold]) if hold else np.zeros((0, 3))
        station_error = float(np.linalg.norm(final - STATION))
        hold_drift = float(np.linalg.norm(hold_xyz[-1] - hold_xyz[0])) if len(hold) else None

        def bottom_clearance(frame: dict) -> float:
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, np.asarray(frame["brick_quat"]))
            extent_z = float(np.dot(np.abs(rotation.reshape(3, 3)[2]), BRICK_HALF))
            return float(frame["brick_pos"][2] - extent_z)

        min_clearance = min((bottom_clearance(f) for f in hold), default=None)
        two_jaw_fraction = (
            (sum(f["contacts"]["fixed_jaw"] > 0 and f["contacts"]["moving_jaw"] > 0 for f in hold) / len(hold))
            if hold
            else 0.0
        )
        success = bool(
            success_lift
            and min_clearance is not None
            and min_clearance >= 0.05
            and station_error <= 0.04
            and hold_drift is not None
            and hold_drift <= 0.025
            and two_jaw_fraction >= 0.5
        )
        return {
            "success": success,
            "lifted": bool(success_lift),
            "recovery_used": recovered,
            "max_lift_m": float(highest - initial_z),
            "min_hold_clearance_m": min_clearance,
            "final_station_error_m": station_error,
            "hold_drift_m": hold_drift,
            "two_jaw_contact_fraction": two_jaw_fraction,
        }


def plan_scene(scene_path: str) -> list[list[float]]:
    """Generate joint targets for the MotionDisco evaluator from a saved MJCF scene."""
    trial = Trial(mujoco.MjModel.from_xml_path(scene_path))
    trial.run()
    return trial.controls_rad


def run_trials(model_path: str | Path, output: str | Path, seed: int, trials: int) -> list[dict]:
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    results = []
    for index in range(trials):
        # Same work envelope for all seeds; no trial-specific tuning.
        xy = (float(rng.uniform(0.205, 0.255)), float(rng.uniform(-0.020, 0.045)))
        yaw = float(rng.uniform(-0.22, 0.22))
        scene = build_scene(model_path, xy, yaw)
        scene_path = out / f"scene_trial_{index:03d}.xml"
        scene_path.write_text(scene)
        trial = Trial(mujoco.MjModel.from_xml_string(scene))
        metrics = trial.run()
        payload = {
            "schema_version": 1,
            "model_source": str(Path(model_path).resolve()),
            "scene": scene_path.name,
            "seed": seed,
            "trial_index": index,
            "spawn_xy_m": xy,
            "spawn_yaw_rad": yaw,
            "station_xyz_m": STATION.tolist(),
            "brick_half_size_m": BRICK_HALF,
            "joint_order": list(JOINTS),
            "qpos_joint_order": [
                mujoco.mj_id2name(trial.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(trial.model.njnt)
            ],
            "qpos_size": trial.model.nq,
            "qvel_size": trial.model.nv,
            "initial_qpos": trial.initial_qpos,
            "initial_qvel": trial.initial_qvel,
            "controls_rad": trial.controls_rad,
            "physics_timestep_s": float(trial.model.opt.timestep),
            "sample_interval_s": float(4 * trial.model.opt.timestep),
            "metrics": metrics,
            "frames": trial.frames,
        }
        (out / f"trial_{index:03d}.json").write_text(json.dumps(payload, indent=2))
        results.append({"trial_index": index, "spawn_xy_m": xy, "spawn_yaw_rad": yaw, **metrics})
        print(
            f"trial {index}: success={metrics['success']} lift={metrics['max_lift_m']:.3f} m "
            f"station_error={metrics['final_station_error_m']:.3f} m"
        )
    (out / "summary.json").write_text(json.dumps({"seed": seed, "trials": results}, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Menagerie robotstudio_so101/so101.xml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    run_trials(args.model, args.output, args.seed, args.trials)


if __name__ == "__main__":
    main()
