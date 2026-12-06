# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Replay a saved SO-101 command trace with mjlab's MuJoCo Warp Simulation.

Run with an environment containing mjlab and MuJoCo Warp 3.10::

    PYTHONPATH=../mjlab/src python examples/duplo_inspection/mjlab_replay.py \
      --scene /path/to/scene.xml --trace /path/to/trial.json \
      --output artifacts/duplo_inspection/mjlab.json

The scene must be compiled by the same MuJoCo version as mjlab (currently 3.10).
Use the saved actuator commands only. The brick remains a free physical body.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.sim.sim import MujocoCfg, Simulation, SimulationCfg


def replay(scene: Path, trace: Path, device: str) -> dict:
    payload = json.loads(trace.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.camera("inspection")
    frames = payload["frames"]
    if model.nu != len(payload["joint_order"]):
        raise ValueError("Actuator count differs from the command trace")
    if model.nq != payload["qpos_size"] or model.nv != payload["qvel_size"]:
        raise ValueError("Scene state dimensions differ from the command trace")
    if not np.isclose(model.opt.timestep, payload["physics_timestep_s"]):
        raise ValueError("Scene timestep differs from the command trace")

    # SimulationCfg.apply overwrites these model options. Match the exported
    # scene so the Warp rollout uses its contact and solver parameters.
    cfg = SimulationCfg(
        nconmax=128,
        njmax=256,
        mujoco=MujocoCfg(
            timestep=float(model.opt.timestep),
            integrator="implicitfast",
            cone="elliptic",
            impratio=float(model.opt.impratio),
            iterations=int(model.opt.iterations),
            ls_iterations=int(model.opt.ls_iterations),
        ),
    )
    sim = Simulation(num_envs=1, cfg=cfg, model=model, device=device)
    brick_id = model.body("duplo_brick").id
    brick_geom = model.geom("brick_collision").id
    table_geom = model.geom("table").id
    fixed_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("fixed_jaw_")}
    moving_body = model.body("moving_jaw_so101_v1").id
    moving_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] == moving_body}
    if [model.actuator(i).name for i in range(model.nu)] != payload["joint_order"]:
        raise ValueError("Actuator order differs from the command trace")
    sim.data.qpos[0] = torch.as_tensor(payload["initial_qpos"], device=device)
    sim.data.qvel[0] = torch.as_tensor(payload["initial_qvel"], device=device)
    sim.forward()

    positions = []
    two_jaw = []
    table_contact = []
    phase = []
    constrained_two_jaw = []
    contact_force_two_jaw = []
    controls = payload["controls_rad"]
    sample_at = {round(frame["time"] / model.opt.timestep): frame["phase"] for frame in frames}
    if len(controls) not in sample_at:
        raise ValueError("The trace must include a measured frame at its last control step")

    for step, control in enumerate(controls):
        sim.data.ctrl[0, :] = torch.as_tensor(control, device=device)
        sim.step()
        if step + 1 not in sample_at:
            continue
        sim.forward()
        positions.append(sim.data.xpos[0, brick_id].cpu().numpy().copy())
        contact_geom = sim.data.contact.geom.cpu().numpy()
        contact_world = sim.data.contact.worldid.cpu().numpy()
        contact_dist = sim.data.contact.dist.cpu().numpy()
        active = (contact_world == 0) & (contact_dist <= 0.0)
        contacts = contact_geom[active]
        others = {int(pair[1] if pair[0] == brick_geom else pair[0]) for pair in contacts if brick_geom in pair}
        two_jaw.append(bool(others & fixed_geoms) and bool(others & moving_geoms))
        table_contact.append(table_geom in others)
        addresses = sim.data.contact.efc_address.cpu().numpy()[active]
        forces = sim.data.efc.force[0].cpu().numpy()
        constrained = set()
        forceful = set()
        for pair, address in zip(contacts, addresses):
            valid_addresses = address[address >= 0]
            if brick_geom not in pair or len(valid_addresses) == 0:
                continue
            other = int(pair[1] if pair[0] == brick_geom else pair[0])
            constrained.add(other)
            if np.any(np.abs(forces[valid_addresses]) > 1e-5):
                forceful.add(other)
        constrained_two_jaw.append(bool(constrained & fixed_geoms) and bool(constrained & moving_geoms))
        contact_force_two_jaw.append(bool(forceful & fixed_geoms) and bool(forceful & moving_geoms))
        phase.append(sample_at[step + 1])

    positions = np.asarray(positions)
    hold = np.flatnonzero(np.asarray(phase) == "inspection_hold")
    station = np.asarray(payload["station_xyz_m"])
    half_height = payload["brick_half_size_m"][2]
    held = bool(
        len(hold)
        and np.mean(np.asarray(contact_force_two_jaw)[hold]) >= 0.9
        and not np.any(np.asarray(table_contact)[hold])
        and np.max(np.linalg.norm(positions[hold] - station, axis=1)) <= 0.015
    )
    return {
        "engine": "mjlab.sim.Simulation / mujoco_warp",
        "device": device,
        "worlds": sim.num_envs,
        "scene": scene.name,
        "trace": trace.name,
        "physics_steps": len(controls),
        "max_lift_m": float(positions[:, 2].max() - half_height),
        "final_lift_m": float(positions[-1, 2] - half_height),
        "final_station_error_m": float(np.linalg.norm(positions[-1] - station)),
        "hold_two_jaw_fraction": float(np.mean(np.asarray(two_jaw)[hold])) if len(hold) else 0.0,
        "hold_constrained_two_jaw_fraction": float(np.mean(np.asarray(constrained_two_jaw)[hold]))
        if len(hold)
        else 0.0,
        "hold_forceful_two_jaw_fraction": float(np.mean(np.asarray(contact_force_two_jaw)[hold])) if len(hold) else 0.0,
        "hold_table_contact_fraction": float(np.mean(np.asarray(table_contact)[hold])) if len(hold) else 0.0,
        "grip_holds": held,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--trace", type=Path)
    inputs.add_argument("--rollouts", type=Path, help="Run all trial JSON files sequentially")
    parser.add_argument("--scene", type=Path, help="Override the scene saved with a single trace")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda:0", "cpu"), default="auto")
    args = parser.parse_args()
    device = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if args.rollouts:
        if args.scene:
            parser.error("--scene requires --trace")
        traces = sorted(args.rollouts.glob("trial_*.json"))
        if not traces:
            parser.error("No saved trial JSON files")
        results = [replay(path.with_name("scene_" + path.stem + ".xml"), path, device) for path in traces]
        result = {"mujoco": mujoco.__version__, "trials": results}
    else:
        scene = args.scene or args.trace.parent / json.loads(args.trace.read_text(encoding="utf-8"))["scene"]
        result = replay(scene, args.trace, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
