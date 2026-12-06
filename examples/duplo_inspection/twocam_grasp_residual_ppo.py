# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Native mjlab PPO for a bounded correction to camera-guided pickup.

Each policy action adjusts XY, jaw angle and depth once at handoff. The rig
executes the entire pickup through its normal 16-tick servo interpolation.
The critic sees the true target error during training. Runtime uses RGB and
encoders. Validation selects between the zero correction and the fitted head.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.rl.config import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.rl.runner import MjlabOnPolicyRunner
from rsl_rl.env import VecEnv
from tensordict import TensorDict
from torch import nn

from twocam_corrective_student import disjoint_stratified_cases
from twocam_distill import RIG, sha256
from twocam_milestones import LIFT_CLEARANCE_M
from twocam_ppo import RecoveryEnv, write_json
from twocam_recovery import _image_hashes
from twocam_staged_inspection import simulation_config
from twocam_staged_policy import Segment, StagedInspection, segment_commands


class GraspTrials(VecEnv):
    num_actions = 4
    max_episode_length = 1

    def __init__(self, args, count, split):
        self.device, self.num_envs = args.device, count
        self.rig = RecoveryEnv(simulation_config(args), count, split, profile="offset", evaluation=True, seed=args.seed)
        self.policy = StagedInspection(
            self.rig.physics.sim.mj_model, torch.jit.load(str(args.localizer), map_location=args.device),
            args.view_goals, torch.jit.load(str(args.yaw_model), map_location=args.device).eval(),
        )
        self.cfg = {"sensor_inputs": ["encoders", "rgb_map", "estimated_xy", "estimated_yaw"],
                    "physical_decisions_per_pickup": 68, "reward": "3*retained_clean_lift+.25*clean_pinch-2*wrong-.5*lost"}
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(count, device=self.device, dtype=torch.long)
        self.rng = np.random.default_rng(args.seed)
        self.new_batch()

    @property
    def unwrapped(self):
        return self

    def new_batch(self):
        cases = self.rng.choice(self.rig.inner.refs.clip_count, self.num_envs, replace=False)
        self.reset_cases(cases, int(self.rng.integers(2**31 - 1)))

    @torch.no_grad()
    def reset_cases(self, cases, seed):
        self.rig.reset_cases(torch.as_tensor(cases, device=self.device), seed, camera_seed=seed)
        obs = self.rig.get_observations()
        self.q, self.heightmap = obs["proprio"][:, :6], obs["heightmap"]
        self.estimate = self.policy.grasp_estimate(self.q, self.heightmap)
        actor = self.policy.residual_features(self.q, self.heightmap, self.estimate)
        poses = self.rig.physics.object_poses
        w, x, y, z = poses[:, 0, 3:].unbind(-1)
        yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        target_error = (poses[:, 0, :2] - self.estimate[1]) * 100
        other = (poses[:, 1:, :2] - poses[:, :1, :2]).norm(dim=-1).amin(-1, keepdim=True)
        critic = torch.cat((actor, target_error, (4*yaw).cos()[:, None], (4*yaw).sin()[:, None], other*20), -1)
        self.obs = TensorDict({"actor": actor, "critic": critic}, batch_size=[self.num_envs], device=self.device)

    def get_observations(self):
        return self.obs

    @torch.no_grad()
    def execute_pickup(self, actions):
        goals, _ = self.policy.acquisition_goals(self.q, self.heightmap, estimate=self.estimate, residual=actions)
        q = self.q.clone()
        start = q.clone()
        wrong = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for i, (name, move, dwell) in enumerate((("approach", 15, 0), ("descend", 15, 0),
                                                 ("pinch", 10, 5), ("lift", 18, 5))):
            for target in segment_commands(start, Segment(name, goals[:, i], move, dwell)):
                obs, _, _, extras = self.rig._step((target - q) / self.rig.scale, None)
                q = obs["proprio"][:, :6]
                m = extras["task_metrics"]
                wrong |= m["wrong_grip"]
            start = goals[:, i]
        held = (self.rig.inner.contacts[:, :2].all(-1) & ~self.rig.inner.contacts[:, 2]
                & (m["milestone_bottom_clearance_m"] >= LIFT_CLEARANCE_M))
        lifted = m["milestone_lifted"]
        success = lifted & held & ~wrong
        reward = 3. * success + .25 * (m["milestone_first_pinch"] & ~wrong) - 2. * wrong - .5 * (lifted & ~held)
        return reward, success, wrong

    def step(self, actions):
        reward, success, wrong = self.execute_pickup(actions)
        self.common_step_counter += 1
        self.new_batch()
        done = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        return self.obs, reward, done, {"log": {"Grasp/clean": success.float().mean(),
                                                "Grasp/wrong": wrong.float().mean()}}


def config(args):
    model = RslRlModelCfg(hidden_dims=(48, 32), activation="elu",
                          distribution_cfg={"class_name": "GaussianDistribution", "init_std": .30, "std_type": "log"})
    return asdict(RslRlOnPolicyRunnerCfg(
        actor=model, critic=RslRlModelCfg(hidden_dims=(64, 32), activation="elu"),
        algorithm=RslRlPpoAlgorithmCfg(num_learning_epochs=4, num_mini_batches=4, learning_rate=.0007,
                                       schedule="fixed", gamma=1., lam=1., entropy_coef=.001, clip_param=.15),
        num_steps_per_env=args.steps, save_interval=args.updates, logger="tensorboard", upload_model=False,
        experiment_name="twocam_grasp_residual", seed=args.seed))


@torch.no_grad()
def compare(env, actor, cases, seed):
    result = {"seed": seed, "cases": list(map(int, cases))}
    for label in ("baseline", "candidate"):
        env.reset_cases(cases, seed)
        hashes = _image_hashes(env.rig.get_observations(), env.num_envs)
        if label == "candidate" and hashes != result["initial_camera_sha256"]:
            raise RuntimeError("Mismatched input cameras in paired PPO evaluation")
        result["initial_camera_sha256"] = hashes
        action = actor(env.obs) if label == "candidate" else env.q.new_zeros(env.num_envs, env.num_actions)
        _, clean, wrong = env.execute_pickup(action)
        result[label] = {"clean_lifts": int(clean.sum()), "wrong_grips": int(wrong.sum()),
                         "clean_by_case": clean.tolist(), "wrong_by_case": wrong.tolist()}
    return result


def main(args):
    if min(args.worlds, args.eval_cases, args.steps, args.updates) < 1 or args.worlds * args.steps < 4:
        raise ValueError("PPO requires positive sizes and at least four samples per update")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose a new residual PPO output")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    train = GraspTrials(args, args.worlds, "train")
    runner = MjlabOnPolicyRunner(train, config(args), log_dir=str(args.output), device=args.device)
    actor = runner.alg.get_policy()
    head = actor.mlp[-1]
    if not isinstance(head, nn.Linear):
        raise TypeError("Expected the mjlab grasp actor's linear output")
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        if torch.count_nonzero(actor(train.get_observations())):
            raise RuntimeError("Initial residual must exactly preserve camera-guided pickup")
    runner.learn(args.updates)
    actor.eval()
    env = GraspTrials(args, args.eval_cases, "eval")
    validation_ids, test_ids = disjoint_stratified_cases(env.rig.inner.refs.clip_count, args.eval_cases, args.eval_seed)
    validation = compare(env, actor, validation_ids, args.eval_seed)
    before, after = validation["baseline"], validation["candidate"]
    selected = after["clean_lifts"] > before["clean_lifts"] and after["wrong_grips"] <= before["wrong_grips"]
    test = compare(env, actor, test_ids, args.test_seed)
    export = torch.jit.script(actor.as_jit().cpu().eval())
    artifact = args.output / ("selected_residual.ts" if selected else "candidate_residual.ts")
    export.save(str(artifact))
    report = {"runner": f"{type(runner).__module__}.{type(runner).__name__}",
              "algorithm": f"{type(runner.alg).__module__}.{type(runner.alg).__name__}",
              "training_trials": args.worlds * args.steps * args.updates,
              "selection": "residual" if selected else "baseline", "residual_sha256": sha256(artifact),
              "validation": validation, "test": test, "physical_objective": train.cfg,
              "inputs": {k: sha256(getattr(args, k)) for k in ("localizer", "yaw_model", "view_goals", "references", "scene")},
              "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    write_json(args.output / "report.json", report)
    print(f"Selected {report['selection']}. Clean lifts on the untouched test starts: "
          f"{test['baseline']['clean_lifts']} baseline, {test['candidate']['clean_lifts']} PPO.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, default=RIG / "plate_scene.xml")
    p.add_argument("--references", type=Path, default=RIG / "bank_wide/references.npz")
    for name in ("teacher-checkpoint", "localizer", "yaw-model", "view-goals", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--worlds", type=int, default=24)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--eval-cases", type=int, default=32)
    p.add_argument("--seed", type=int, default=876139)
    p.add_argument("--eval-seed", type=int, default=632917)
    p.add_argument("--test-seed", type=int, default=715963)
    p.add_argument("--device", default="cuda:0")
    values = p.parse_args()
    if len({values.seed, values.eval_seed, values.test_seed}) != 3:
        p.error("Provide distinct train, validation and test seeds")
    main(values)
