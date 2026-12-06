# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""CPU recovery of native PPO state and the frozen held-out comparator."""

import json
from types import SimpleNamespace

import pytest
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from twocam_distill import VisionStudent, sha256
from twocam_ppo import (
    BASELINE_CHECKPOINT,
    COMMIT_MANIFEST,
    RecoveryRunner,
    actor_inputs,
    committed_state,
    prepare_resume,
    preserve_baseline,
    resume_contract,
    runner_config,
    write_json,
)


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def setup_run(tmp_path):
    torch.manual_seed(23)
    n = 4
    obs = TensorDict({
        "proprio": torch.randn(n, 18), "plan": torch.randn(n, 33),
        "heightmap": torch.randint(256, (n, 6, 16, 16), dtype=torch.uint8),
        "wrist": torch.randint(256, (n, 3, 16, 16), dtype=torch.uint8),
        "critic": torch.randn(n, 10), "teacher": torch.randn(n, 6),
    }, [n])
    env = SimpleNamespace(num_envs=n, num_actions=6, cfg={}, common_step_counter=0, get_observations=lambda: obs)
    env.unwrapped = env
    output = tmp_path / "ppo"
    output.mkdir()
    args = SimpleNamespace(
        epochs=1, minibatches=2, lr=3e-5, kickstart_updates=2, steps=2, init_std=0.08, eval_every=1,
        eval_seed=17, teacher_checkpoint=tmp_path / "teacher.pt", student_checkpoint=tmp_path / "student.pt",
        output=output, device="cpu", resume=False, run_owner="stable-job", updates=4,
    )
    cfg = runner_config(args, 8, 0.997, actor_inputs(obs))
    donor = MLPModel(obs, cfg["obs_groups"], "critic", 1, hidden_dims=[128, 128], activation="elu")
    torch.save({"critic_state_dict": donor.state_dict()}, args.teacher_checkpoint)
    baseline = VisionStudent(obs, hidden=8).eval().requires_grad_(False)
    torch.save({"student_state_dict": baseline.state_dict(), "teacher_state_dict": {}, "iter": 425, "infos": {}},
               args.student_checkpoint)
    provenance = {"student_sha256": sha256(args.student_checkpoint), "objective_version": 1}
    write_json(output / "run.json", {"resume_contract": resume_contract(args, provenance), "run_owner": args.run_owner})
    preserve_baseline(args)
    return args, env, obs, baseline, provenance


def evaluator_for(output, *, fail=False, rate=0.5):
    def evaluate(baseline, actor, *, iteration):
        if fail:
            raise RuntimeError("preempted during validation")
        candidate = {"full_task_success_rate": rate, "early_acquisition_rate": 1.0, "wrong_grip_rate": 0.0}
        profile = {"candidate": candidate, "displaced_recovery_comparison": {"rate_delta": rate}}
        path = output / "validation" / f"recovery_eval_{iteration}_seed17.json"
        path.parent.mkdir(exist_ok=True)
        report = {"iteration": iteration, "seed": 17, "profiles": {"nominal": profile, "offset": profile},
                  "evidence": {"nominal_retained": True, "wrong_grip_not_increased": True}, "report_path": str(path)}
        write_json(path, report)
        return report
    return evaluate


def new_runner(args, env, baseline, provenance, evaluator):
    return RecoveryRunner(env, runner_config(args, 8, 0.997), args, evaluator, baseline, provenance)


def test_preemption_resumes_native_optimizer_teacher_anneal_counter_and_missed_validation(tmp_path):
    args, env, obs, baseline, provenance = setup_run(tmp_path)
    runner = new_runner(args, env, baseline, provenance, evaluator_for(args.output, fail=True))
    runner.load(str(args.student_checkpoint), map_location="cpu")
    baseline_hash = sha256(args.output / BASELINE_CHECKPOINT)
    with torch.inference_mode():
        for _ in range(args.steps):
            runner.alg.act(obs)
            runner.alg.process_env_step(obs, torch.ones(4), torch.tensor([True, False, False, True]), {})
        runner.alg.compute_returns(obs)
    runner.alg.update()
    env.common_step_counter = args.steps
    checkpoint = args.output / "model_0.pt"
    with pytest.raises(RuntimeError, match="preempted"):
        runner.save(checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    assert committed_state(args.output)["next_iteration"] == 1
    assert not json.loads((args.output / COMMIT_MANIFEST).read_text())["validation"]
    args.resume = True
    assert prepare_resume(args, provenance) == checkpoint
    env.common_step_counter = 0
    restored = new_runner(args, env, baseline, provenance, evaluator_for(args.output))
    restored.resume_from(checkpoint)
    assert restored.current_learning_iteration == restored.alg.num_updates == 1
    assert env.common_step_counter == args.steps
    assert restored.alg.teacher_loaded
    assert restored.alg.kickstart_coef() == pytest.approx(0.01)
    for key, value in saved["actor_state_dict"].items():
        torch.testing.assert_close(restored.alg.actor.state_dict()[key], value, rtol=0, atol=0)
    optimizer = restored.alg.optimizer.state_dict()
    assert optimizer["param_groups"] == saved["optimizer_state_dict"]["param_groups"]
    for parameter, values in saved["optimizer_state_dict"]["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(optimizer["state"][parameter][name], value, rtol=0, atol=0)
    assert restored.best_checkpoint == checkpoint
    assert restored.last_evaluated == 0
    assert sha256(args.output / BASELINE_CHECKPOINT) == baseline_hash
    # Finished validation is reused on the next restart, retaining the same winner.
    again = new_runner(args, env, baseline, provenance, evaluator_for(args.output, fail=True))
    again.resume_from(checkpoint)
    assert again.best_checkpoint == checkpoint and again.current_learning_iteration == 1


def test_resume_rejects_new_objective_owner_settings_and_corrupt_committed_files(tmp_path):
    args, env, obs, baseline, provenance = setup_run(tmp_path)
    runner = new_runner(args, env, baseline, provenance, evaluator_for(args.output, fail=True))
    runner.load(str(args.student_checkpoint))
    runner.alg.num_updates = 1
    with pytest.raises(RuntimeError, match="preempted"):
        runner.save(args.output / "model_0.pt")
    with pytest.raises(ValueError, match="fresh"):
        prepare_resume(args, provenance)
    args.resume = True
    with pytest.raises(ValueError, match="objective"):
        prepare_resume(args, {**provenance, "objective_version": 2})
    args.run_owner = "another-job"
    with pytest.raises(ValueError, match="owner"):
        prepare_resume(args, provenance)
    args.run_owner = "stable-job"
    args.lr *= 2
    with pytest.raises(ValueError, match="settings"):
        prepare_resume(args, provenance)
    args.lr /= 2
    (args.output / BASELINE_CHECKPOINT).write_bytes(b"partial copy")
    with pytest.raises(ValueError, match="incomplete"):
        prepare_resume(args, provenance)


def test_legacy_native_checkpoint_import_and_best_selection_survive_restart(tmp_path):
    args, env, obs, baseline, provenance = setup_run(tmp_path)
    args.objective_version = 1
    # This is the original pre-recovery run.json layout, without the new flag.
    old_contract = resume_contract(args, provenance)
    old_args = {k: v for k, v in old_contract["args"].items() if k != "objective_version"}
    write_json(args.output / "run.json", {"args": old_args, **provenance})
    runner = new_runner(args, env, baseline, provenance, evaluator_for(args.output, rate=0.8))
    runner.load(str(args.student_checkpoint))
    runner.alg.num_updates = 1
    runner.save(args.output / "model_0.pt")
    runner.current_learning_iteration = 1
    runner.alg.num_updates = 2
    runner.evaluator = evaluator_for(args.output, rate=0.1)
    runner.save(args.output / "model_1.pt")
    # Simulate the layout committed by the original cloud worker.
    (args.output / COMMIT_MANIFEST).unlink()
    args.resume = True
    checkpoint = prepare_resume(args, provenance)
    assert checkpoint.name == "model_1.pt"
    restored = new_runner(args, env, baseline, provenance, evaluator_for(args.output, fail=True))
    restored.resume_from(checkpoint)
    assert restored.current_learning_iteration == restored.alg.num_updates == 2
    assert restored.best_checkpoint.name == "model_0.pt"
    assert restored.last_evaluated == 1
    assert committed_state(args.output)["best_checkpoint"] == "model_0.pt"
    assert "model_0.pt" in committed_state(args.output)["files"]
    again = new_runner(args, env, baseline, provenance, evaluator_for(args.output, fail=True))
    again.resume_from(checkpoint)
    assert again.best_checkpoint.name == "model_0.pt"
    # The manifest pins the old objective after migration.
    args.objective_version = 2
    with pytest.raises(ValueError, match="objective"):
        prepare_resume(args, {**provenance, "objective_version": 2})
