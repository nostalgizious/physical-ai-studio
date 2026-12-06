# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Native mjlab corrective imitation from a camera student's physical stalls.

Run with a fresh output directory. Collection uses train-bank physical starts;
validation and final reporting use disjoint held-out seeds. Teacher state and
reference controls are labels/execution only, never actor inputs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from twocam_acquisition_refit import _actor_context, _enabled_teacher_labels, _public_actor_observations
from twocam_distill import (CAMERA_PROFILE, DEFAULT_TEACHER, RIG, VisionStudent, checkpoint_observation_config,
                            checkpoint_teacher_config, sha256)
from twocam_hover_check import measure_acquisition
from twocam_ppo import RecoveryEnv
from twocam_recovery import spread_case_ids


@dataclass
class RecoveryReplay:
    features: torch.Tensor   # [time, worlds, frozen public sensor encoding]
    labels: torch.Tensor     # [time, worlds, normalized privileged teacher command]
    weights: torch.Tensor    # zero for student prefix and unsuccessful recovery
    report: dict


def check_contract(saved, args):
    if "student_state_dict" not in saved or saved.get("teacher_state_dict") is None:
        raise ValueError("Expected an original mixed-policy distillation checkpoint")
    contract = checkpoint_observation_config(saved)
    timing = checkpoint_teacher_config(saved)
    if not (contract["no_reference"] and contract["progress_clock"] and
            contract["heightmap_source"] == "rgb" and contract["camera_every"] > 0 and
            contract["camera_profile"] == CAMERA_PROFILE and
            timing["teacher_timing"] == "state"):
        raise ValueError(f"Expected R2 RGB, sensor-only, public-clock, state-teacher contract: {contract}, {timing}")
    for path in (args.student_checkpoint, args.teacher_checkpoint, args.references, args.scene):
        if not path.is_file():
            raise FileNotFoundError(path)
    infos = saved.get("infos") or {}
    rig = infos.get("rig") or {}
    for key, path in (("student_sha256", args.student_checkpoint),
                      ("teacher_sha256", args.teacher_checkpoint),
                      ("bank_sha256", args.references), ("scene_sha256", args.scene)):
        expected = infos.get(key, rig.get(key))
        if expected is not None and str(expected) != sha256(path):
            raise ValueError(f"Source checkpoint {key} disagrees with {path}")
    return contract, timing


def disjoint_stratified_cases(clip_count, count, seed):
    """One validation and one test clip from each ordered-bank stratum."""
    edges = np.linspace(0, clip_count, count + 1, dtype=int)
    if np.any(np.diff(edges) < 2):
        raise ValueError("Held-out bank needs at least two clips per validation/test stratum")
    rng = np.random.default_rng(seed)
    pair = [rng.choice(np.arange(lo, hi), size=2, replace=False) for lo, hi in zip(edges[:-1], edges[1:])]
    validation = [int(ids[0]) for ids in pair]
    test = [int(ids[1]) for ids in pair]
    if set(validation) & set(test):
        raise RuntimeError("Validation and test clip IDs overlap")
    return validation, test


@torch.no_grad()
def collect_recovery(actor, env, *, seed, case_ids, prefix_lengths, max_decisions,
                     dwell_decisions=5, min_lift_m=0.020):
    """Keep contiguous student prefix in GRU context, then execute teacher endpoints.

    A world contributes recovery labels only if its teacher subsequently holds a
    lifted brick. The prefix remains encoded for exact recurrent burn-in, but
    has zero imitation weight. Individual worlds switch at different decisions.
    """
    if not env.inner.evaluation:
        raise ValueError("Correction collection requires evaluation-mode train split")
    if env.teacher_timing != "state" or not env.no_reference or not actor.no_reference:
        raise ValueError("Correction requires measured-state teacher and sensor-only actor")
    if max_decisions <= max(prefix_lengths) or dwell_decisions < 1:
        raise ValueError("Decision budget must exceed all prefixes; dwell must be positive")
    device, n = env.device, env.num_envs
    prefix = torch.as_tensor([prefix_lengths[i % len(prefix_lengths)] for i in range(n)], device=device)
    cases = torch.as_tensor(case_ids, device=device, dtype=torch.long)
    if cases.shape != (n,) or len(set(cases.cpu().tolist())) != n:
        raise ValueError("Provide one distinct train case per world")
    features, labels, weights, movements, jaws, holdings = [], [], [], [], [], []
    acquired = torch.zeros(n, dtype=torch.bool, device=device)
    finished = torch.zeros_like(acquired)
    held_dwell = torch.zeros(n, dtype=torch.long, device=device)
    pinch = torch.zeros_like(acquired)
    lift = torch.zeros_like(acquired)
    wrong = torch.zeros_like(acquired)
    correction_steps = torch.zeros(n, dtype=torch.long, device=device)
    with _actor_context(actor), _enabled_teacher_labels(env, max_decisions):
        env.reset_cases(cases, seed, camera_seed=seed)
        initial_z = env.physics.qpos[:, 8].clone()
        obs = env.get_observations()
        for decision in range(max_decisions):
            live = ~finished & ~env.inner.finished
            if not bool(live.any()):
                break
            sensors = _public_actor_observations(actor, env, obs)
            encoded = actor.encode(sensors)
            action_student = actor.head(actor.rnn(encoded).squeeze(0))  # advance the real GRU
            target = obs["teacher"].detach().clone()
            if not bool(torch.isfinite(encoded[live]).all() & torch.isfinite(target[live]).all()):
                raise ValueError("Nonfinite encoded sensor or teacher target")
            correcting = live & (decision >= prefix)
            action = torch.where(correcting[:, None], target, action_student)
            # Both policies use deployed 16-tick student interpolation. The
            # privileged teacher supplies only the endpoint during correction.
            obs, _, done, extra = env._step(action, None)
            metrics = extra["task_metrics"]
            held = metrics["held"].bool()
            wrong |= live & metrics["wrong_grip_seen"].bool()
            pinched = env.inner.contacts[:, :2].all(-1)
            pinch |= correcting & pinched
            lifted = env.physics.qpos[:, 8] >= initial_z + min_lift_m
            lift |= correcting & held & lifted
            good = correcting & held & lifted & ~wrong
            held_dwell = torch.where(good, held_dwell + 1, torch.zeros_like(held_dwell))
            acquired |= held_dwell >= dwell_decisions
            correction_steps += correcting.long()
            # Command categories are derived from actual teacher labels and
            # physical contacts. Closure and lifted/held commands carry more
            # weight than idle holding, while movement is never diluted by it.
            moving = target.abs().amax(-1) >= 0.03
            closing = target[:, 5].abs() >= 0.03
            weight = correcting.float() * torch.where(moving, 1.0, 0.25)
            weight *= torch.where(closing & ~held, 2.0, 1.0)
            weight *= torch.where(held | pinched, 2.0, 1.0)
            features.append(encoded.cpu().clone())
            labels.append(target.cpu().clone())
            weights.append(weight.cpu().clone())
            movements.append((correcting & moving).cpu().clone())
            jaws.append((correcting & closing).cpu().clone())
            holdings.append((correcting & held).cpu().clone())
            finished |= acquired | wrong | done.bool().reshape(-1)
    if not features:
        raise RuntimeError("No live collection decisions")
    success = acquired & ~wrong
    weight_tensor = torch.stack(weights) * success.cpu()[None]
    valid = weight_tensor > 0
    report = {
        "seed": seed, "case_ids": cases.cpu().tolist(), "worlds": n,
        "prefix_lengths": prefix.cpu().tolist(), "executed_decisions": len(features),
        "teacher_recoveries": int(success.sum()), "pinched": int(pinch.sum()),
        "lifted": int(lift.sum()), "wrong_grips": int(wrong.sum()),
        "recovery_labels": int(valid.sum()),
        "moving_labels": int((valid & torch.stack(movements)).sum()),
        "jaw_motion_labels": int((valid & torch.stack(jaws)).sum()),
        "held_labels": int((valid & torch.stack(holdings)).sum()),
        "weighted_labels": float(weight_tensor.sum()),
        "correction_steps": correction_steps.cpu().tolist(),
        "dwell_decisions": dwell_decisions, "min_lift_m": min_lift_m,
        "teacher_execution": "endpoint_through_student_16_tick_interpolation",
    }
    return RecoveryReplay(torch.stack(features), torch.stack(labels), weight_tensor, report)


def merge_replays(replays):
    duration = max(len(r.features) for r in replays)
    def merge(field):
        columns = []
        for replay in replays:
            value = getattr(replay, field)
            pad = value.new_zeros((duration - len(value), *value.shape[1:]))
            columns.append(torch.cat((value, pad), dim=0))
        return torch.cat(columns, dim=1)
    return RecoveryReplay(*(merge(key) for key in ("features", "labels", "weights")),
                          {"sources": [r.report for r in replays]})


def fit_recovery(actor, replay, *, epochs, lr, grad_clip):
    """Full contiguous recurrent forward provides exact student-prefix burn-in."""
    if not bool((replay.weights > 0).any()):
        return {"status": "no_successful_teacher_recovery", "samples": 0}
    device = next(actor.parameters()).device
    x = replay.features.to(device)
    y = replay.labels.to(device)
    weight = replay.weights.to(device)
    if not bool(torch.isfinite(x).all() & torch.isfinite(y).all() & torch.isfinite(weight).all()):
        raise ValueError("Nonfinite recovery replay")
    recurrent = actor.rnn.rnn
    params = list(recurrent.parameters()) + list(actor.head.parameters())
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    for parameter in params:
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=lr)
    def loss():
        latent, _ = recurrent(x)  # includes every student-controlled prefix state
        error = (actor.head(latent) - y).square().mean(-1)
        return (error * weight).sum() / weight.sum()
    with _actor_context(actor):
        recurrent.train()  # cuDNN GRU backward requires training mode
        with torch.no_grad():
            before = float(loss())
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            objective = loss()
            if not bool(torch.isfinite(objective)):
                raise ValueError("Nonfinite corrective imitation loss")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            after = float(loss())
    actor.requires_grad_(False)
    return {"status": "fitted", "samples": int((weight > 0).sum()),
            "loss_before": before, "loss_after": after, "epochs": epochs,
            "burn_in": "full_contiguous_student_prefix", "trainable": "gru_and_head"}


def compare(env, baseline, candidate, *, seed, decisions, case_ids):
    base = measure_acquisition(env, baseline, seed=seed, decisions=decisions,
                               case_ids=case_ids, driver="student")
    trial = measure_acquisition(env, candidate, seed=seed, decisions=decisions,
                                case_ids=case_ids, driver="student")
    if base["initial_camera_sha256"] != trial["initial_camera_sha256"]:
        raise RuntimeError("Matched starts had different initial camera observations")
    if base["initial_offsets_mm"] != trial["initial_offsets_mm"]:
        raise RuntimeError("Matched starts had different physical hover offsets")
    return {"baseline": base, "candidate": trial,
            "camera_hashes_match": True, "physical_offsets_match": True,
            "gain_clean_lifts": trial["clean_lifts"] - base["clean_lifts"],
            "gain_lifts": trial["lifts"] - base["lifts"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--references", type=Path, default=RIG / "bank_wide/references.npz")
    parser.add_argument("--scene", type=Path, default=RIG / "plate_scene.xml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-envs", type=int, default=64)
    parser.add_argument("--eval-envs", type=int, default=32)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--demo-batches", type=int, default=1)
    parser.add_argument("--prefix-lengths", type=int, nargs="+", default=(8, 16, 24, 40, 64))
    parser.add_argument("--collect-decisions", type=int, default=160)
    parser.add_argument("--eval-decisions", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=75103)
    parser.add_argument("--validation-seed", type=int, default=982451)
    parser.add_argument("--test-seed", type=int, default=995663)
    args = parser.parse_args()
    if (min(args.train_envs, args.eval_envs, args.batches, args.collect_decisions,
            args.eval_decisions, args.epochs, args.lr, args.grad_clip) <= 0 or
            args.demo_batches < 0 or min(args.prefix_lengths) < 0 or
            args.collect_decisions <= max(args.prefix_lengths) or
            len({args.seed, args.validation_seed, args.test_seed}) != 3):
        parser.error("Expected positive sizes, distinct seeds and collection longer than the prefixes")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a fresh empty output directory")
    saved = torch.load(args.student_checkpoint, map_location="cpu", weights_only=True)
    contract, timing = check_contract(saved, args)
    args.no_reference, args.heightmap_source = True, "rgb"
    args.progress_clock, args.camera_every = True, contract["camera_every"]
    args.teacher_timing, args.teacher_max_seconds = "state", timing["teacher_max_seconds"]
    args.teacher_lift_lead = timing.get("teacher_lift_lead", False)
    args.reward_mode, args.objective_version = "milestone", 3
    args.frame0_probability, args.steps, args.kickstart_updates = 1.0, 16, 1
    args.progress_window, args.progress_prior, args.max_lag_frames = 0, 0.02, 200
    torch.manual_seed(args.seed)
    print("Building native mjlab train and held-out evaluation worlds", flush=True)
    train = RecoveryEnv(args, args.train_envs, "train", profile="train", evaluation=True, seed=args.seed)
    val = RecoveryEnv(args, args.eval_envs, "eval", profile="offset", evaluation=True, seed=args.validation_seed)
    hidden = saved["student_state_dict"]["rnn.rnn.weight_hh_l0"].shape[1]
    def new_actor(obs):
        actor = VisionStudent(obs, hidden=hidden, no_reference=True, heightmap_source="rgb",
                              progress_clock=True).to(args.device)
        actor.load_weights(saved["student_state_dict"])
        return actor.eval().requires_grad_(False)
    baseline = new_actor(val.get_observations())
    candidate = new_actor(train.get_observations())
    train_cases = spread_case_ids(train.inner.refs.clip_count,
                                  args.train_envs * (args.batches + args.demo_batches), args.seed)
    validation_ids, test_ids = disjoint_stratified_cases(val.inner.refs.clip_count,
                                                          args.eval_envs, args.validation_seed)
    replay_parts = []
    for batch in range(args.batches + args.demo_batches):
        direct = batch >= args.batches
        lengths = (0,) if direct else tuple(args.prefix_lengths)
        replay = collect_recovery(candidate, train, seed=args.seed + batch,
                                  case_ids=train_cases[batch * args.train_envs:(batch + 1) * args.train_envs],
                                  prefix_lengths=lengths, max_decisions=args.collect_decisions)
        replay_parts.append(replay)
        print(f"Collection {batch + 1}: {json.dumps(replay.report)}", flush=True)
    merged = merge_replays(replay_parts)
    fit = fit_recovery(candidate, merged, epochs=args.epochs, lr=args.lr, grad_clip=args.grad_clip)
    print(f"Fit: {json.dumps(fit)}", flush=True)
    validation = compare(val, baseline, candidate, seed=args.validation_seed,
                         decisions=args.eval_decisions, case_ids=validation_ids)
    # Require a physical gain and avoid trading clean pickups for wrong grips.
    accepted = (fit["status"] == "fitted" and validation["gain_clean_lifts"] > 0 and
                validation["gain_lifts"] >= 0 and
                validation["candidate"]["wrong_grips"] <= validation["baseline"]["wrong_grips"])
    selected = candidate if accepted else baseline
    # Test seed is observed only after selection; it cannot change the choice.
    test = compare(val, baseline, selected, seed=args.test_seed,
                   decisions=args.eval_decisions, case_ids=test_ids)
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "selected_student.pt"
    infos = dict(saved.get("infos") or {})
    infos.update({"corrective_student": True, "corrective_selected": "candidate" if accepted else "original",
                  "source_student_sha256": sha256(args.student_checkpoint),
                  "teacher_sha256": sha256(args.teacher_checkpoint),
                  "bank_sha256": sha256(args.references), "scene_sha256": sha256(args.scene),
                  **contract, **timing})
    torch.save({"student_state_dict": {k: v.detach().cpu() for k, v in selected.state_dict().items()},
                "teacher_state_dict": saved["teacher_state_dict"], "infos": infos}, output)
    report = {"selected": infos["corrective_selected"], "selected_checkpoint": str(output.resolve()),
              "selected_sha256": sha256(output), "source_checkpoint": str(args.student_checkpoint.resolve()),
              "source_sha256": infos["source_student_sha256"], "teacher_sha256": infos["teacher_sha256"],
              "bank_sha256": infos["bank_sha256"], "scene_sha256": infos["scene_sha256"],
              "contract": contract, "teacher_timing": timing,
              "validation_case_ids": validation_ids, "test_case_ids": test_ids,
              "collection": [r.report for r in replay_parts],
              "fit": fit, "validation": validation, "test": test,
              "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected": report["selected"], "checkpoint": report["selected_checkpoint"],
                      "sha256": report["selected_sha256"], "validation_gain_clean_lifts": validation["gain_clean_lifts"],
                      "test_gain_clean_lifts": test["gain_clean_lifts"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
