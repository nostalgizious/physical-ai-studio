"""Evaluate the frozen 2y2ksw89 teacher on matched, frame-zero, held-out cases."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from twocam_rig_plate import make_rig_env, make_rig_physics, patched_plate_scene


HERE = Path(__file__).resolve().parent
RIG = HERE.parent.parent
SEED = 20261206


@torch.inference_mode()
def run(profile, n, offset):
    team = patched_plate_scene()
    from mjlab.tasks.duplo_grasp import plate_env
    from mjlab.tasks.duplo_grasp.multiview import MultiViewReferences
    from mjlab.tasks.duplo_grasp.plate_run import load_plate_actor, make_ppo, teacher_action
    from twocam_distill import VisionDistillEnv
    from twocam_milestones import MilestoneReward
    from twocam_ppo_visibility import InspectionVisibility
    from twocam_recovery import configure_starts

    plate_env.PLATE_CENTER, plate_env.PLATE_RADIUS = team.PLATE_CENTER, team.PLATE_RADIUS
    device = "cuda:0"
    torch.manual_seed(SEED)
    bank = RIG / "bank_wide/references.npz"
    checkpoint = HERE.parent / "u1000.pt"
    with bank.open("rb") as handle:
        bank_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    with checkpoint.open("rb") as handle:
        checkpoint_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if saved["bank_sha256"] != bank_sha or saved["iteration"] != 1000:
        raise ValueError("Expected the wide bank and update 1000")
    cfg = plate_env.PlateCfg(**saved["env_cfg"])
    friction = (0.6, 1.25)
    if profile != "training_range":
        cfg = configure_starts(cfg, "nominal")
    if profile == "lower_dynamics":
        cfg = replace(cfg, mass_variation=0.05)
        friction = (0.95, 1.05)
    refs = MultiViewReferences(bank, "eval", device)
    scene = RIG / "plate_scene.xml"
    physics = make_rig_physics(*friction, SEED + 17)(scene, n, device)
    env = make_rig_env()(physics, refs, SEED, evaluation=True, cfg=cfg)
    ppo = make_ppo(env, 1)
    load_plate_actor(ppo, saved)
    del saved
    cases = torch.arange(offset, offset + n, device=device)
    env.reset_cases(cases, SEED)
    assert not bool(env.start_frame.any()) and not bool(env.impulse_force.any())
    starts = physics.qpos.cpu().numpy().copy()
    initial = dict(case_id=cases.tolist(), clip_id=[int(refs.clip_ids[i]) for i in env.clip.tolist()],
                   layout_seed=env.layout_seeds.tolist(), blocked=env.initially_blocked.tolist(),
                   mass=env.mass.tolist(), friction_scale=physics.brick_friction_scale.tolist(),
                   hover_offset_m=env.start_achieved_offset.tolist(),
                   nominal_radius_mm=((refs.qpos[env.clip, 0, 6:8] - env.plate_center).norm(dim=-1) * 1000).tolist(),
                   brick_state_sha=[hashlib.sha256(row[6:].tobytes()).hexdigest() for row in starts])
    # Observe the original teacher after each action. The physical milestones and
    # rays never set an action, alter a reference frame, or terminate a teacher rollout.
    inspect = InspectionVisibility(env)
    milestones = MilestoneReward(env, objective_version=2)
    milestones.reset(env, env.ids)
    phase_ids = [i for i, name in enumerate(refs.phase_names) if name.startswith("view_")]
    proxy = SimpleNamespace(inner=env, physics=physics, view_phases=torch.tensor(phase_ids, device=device),
                            view_held=torch.zeros(n, len(phase_ids), device=device, dtype=torch.bool),
                            view_run=torch.zeros(n, len(phase_ids), device=device, dtype=torch.long))
    zeros = torch.zeros(n, dtype=torch.bool, device=device)
    endpoint, wrong, held_at_end, timed_out = [zeros.clone() for _ in range(4)]
    still_count = torch.zeros(n, device=device, dtype=torch.long)
    obs = env.get_observations()
    started = time.monotonic()
    for step in range(env.max_episode_length + 1):
        live = ~env.finished
        action = teacher_action(ppo, env, obs)
        obs, _, _, extras = env.step(action)
        metrics = extras["task_metrics"]
        endpoint |= live & metrics["complete"]
        wrong |= live & metrics["wrong_grip_seen"]
        timed_out |= live & metrics["truncated"]
        visible = inspect.measure().clone()
        visible[:, 0] = inspect.last_passed_by_camera[:, 0, 0]
        # Match PlateEnv's own wrong-lift condition used for the physical objective.
        j = physics.all_brick_contacts()[:, 1:, :2].any(-1)
        wrong_lift = (j & (physics.object_poses[:, 1:, 2] > 0.045)).any(-1)
        milestones.step(env, visible_faces=visible, live=live, wrong_grip=metrics["wrong_grip"],
                        wrong_lift=wrong_lift, command=env.applied_controls[:, -1])
        VisionDistillEnv._track_views(proxy, metrics, live)
        position = physics.qpos[:, 6:9]
        quat = physics.qpos[:, 9:13]
        z_dot = 1 - 2 * quat[:, 1:3].square().sum(-1)
        settled = (metrics["held"] & ((position - milestones.station).norm(dim=-1) <= 0.030)
                   & (z_dot >= math.cos(math.radians(20))) & (physics.qvel[:, 6:9].norm(dim=-1) <= 0.04)
                   & (physics.qvel[:, 9:12].norm(dim=-1) <= 0.5) & (physics.qvel[:, :5].abs().amax(-1) <= 0.25))
        still_count = torch.where(live, torch.where(settled, still_count + 1, 0), still_count)
        held_at_end |= live & env.finished & (still_count >= 3)
        if step % 100 == 0:
            print(profile, "decision", step, "elapsed_s", round(time.monotonic() - started, 1), flush=True)
        if bool(env.finished.all()):
            break
    assert bool(env.finished.all()) and not bool(timed_out.any())
    initial.update(endpoint=endpoint.tolist(), wrong_grip=wrong.tolist(), all_planned_holds=proxy.view_held.all(-1).tolist(),
                   target_lift=milestones.lifted.tolist(), setdown=milestones.setdown.tolist(),
                   regrasp=milestones.reacquired.tolist(), five_faces=milestones.face_mask.all(-1).tolist(),
                   physical_handoff=milestones.handoff.tolist(), final_held=held_at_end.tolist(),
                   clean_physical_handoff=(milestones.handoff & held_at_end & ~wrong).tolist())
    rows = [dict(zip(initial, values, strict=True)) for values in zip(*initial.values(), strict=True)]
    report = dict(run_id="2y2ksw89", checkpoint_sha256=checkpoint_sha, bank_sha256=bank_sha, seed=SEED,
                  profile=profile, cases=n, first_case=offset, start_xy_m=cfg.start_xy_m, start_dz_m=cfg.start_dz_m,
                  mass_variation=cfg.mass_variation, friction=friction, push_n=[cfg.push_min_n, cfg.push_max_n],
                  target_xy_jitter_m=[cfg.spawn_x_m, cfg.spawn_y_m], scene=str(scene.relative_to(RIG)),
                  tracking_clock="original fixed reference clock", physical_objective_version=2, trials=rows)
    path = HERE / f"{profile}_{offset}_{n}.json"
    path.write_text(json.dumps(report, allow_nan=False) + "\n")
    print("finished", profile, {key: sum(initial[key]) for key in ("endpoint", "wrong_grip", "target_lift",
          "five_faces", "physical_handoff", "final_held", "clean_physical_handoff")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("training_range", "nominal_hover", "lower_dynamics"))
    parser.add_argument("--cases", type=int, default=472)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    run(args.profile, args.cases, args.offset)
