# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Physical hover-error curriculum and paired camera-student evaluation.

No references, layouts, vision observations or control rules are rewritten here.
``PlateEnv`` applies the start error through its calibrated IK and validates the
physical reset. Evaluation records the achieved error, including lateral error.
The factory must construct an evaluation env with the held-out reference split.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import torch
import numpy as np

if TYPE_CHECKING:
    from mjlab.tasks.duplo_grasp.plate_env import PlateCfg


def spread_case_ids(clip_count, count, seed):
    """Cover the ordered plate bank when a validation batch is smaller than the bank."""
    if min(clip_count, count) < 1:
        raise ValueError("Case and clip counts must be positive")
    full, tail = divmod(count, clip_count)
    cases = list(range(full * clip_count))
    if tail:
        edges = np.linspace(0, clip_count, tail + 1, dtype=int)
        extra = np.random.default_rng(seed).integers(edges[:-1], edges[1:])
        cases.extend((full * clip_count + extra).tolist())
    return cases


def configure_starts(cfg: PlateCfg, profile: str) -> PlateCfg:
    """Keep task variation and change only physically applied hover-error ranges.

    The uniform train range contains the original nominal range. At least 80%
    of sampled starts are frame zero, where PlateEnv actually applies the IK
    offset. The remaining starts retain the teacher's reference curriculum.
    Evaluation's reset_cases forces frame zero independently of this probability.
    """
    if profile == "nominal":
        return replace(cfg, start_xy_m=min(cfg.start_xy_m, 0.003), start_dz_m=min(cfg.start_dz_m, 0.012))
    if profile in ("train", "offset"):
        return replace(cfg, start_xy_m=max(cfg.start_xy_m, 0.008), start_dz_m=max(cfg.start_dz_m, 0.018),
                       frame0_probability=max(0.8, cfg.frame0_probability))
    raise ValueError(f"Unknown recovery start profile: {profile!r}")


@contextmanager
def _isolated_policy(policy):
    """Evaluation cannot clear the training GRU state or change module modes."""
    modules = list(policy.modules())
    modes = [(module, module.training) for module in modules]
    hidden = [(module, module.hidden_state) for module in modules if hasattr(module, "hidden_state")]
    try:
        for module, _ in hidden:
            module.hidden_state = None
        policy.eval()
        policy.reset()
        yield
    finally:
        for module, state in hidden:
            module.hidden_state = state
        for module, training in modes:
            module.training = training


def _devices(*policies) -> list[int]:
    return sorted({
        p.device.index if p.device.index is not None else torch.cuda.current_device()
        for policy in policies
        for p in policy.parameters()
        if p.device.type == "cuda"
    })


def _seed_torch(seed: int, devices: list[int]) -> None:
    # RigVision owns a generator, but camera caches/other observations can also
    # use torch's default generators. Preserve and seed both sources.
    torch.random.default_generator.manual_seed(seed)
    for device in devices:
        torch.cuda.default_generators[device].manual_seed(seed)


def _policy_version(policy) -> tuple:
    return (
        id(policy),
        tuple((name, value.data_ptr(), value._version) for name, value in policy.state_dict(keep_vars=True).items()),
    )


def _image_hashes(obs, count: int) -> list[str]:
    digests = [hashlib.sha256() for _ in range(count)]
    for key in ("heightmap", "wrist"):
        if key in obs:
            values = obs[key].detach().cpu().contiguous().numpy()
            for index, digest in enumerate(digests):
                digest.update(values[index].tobytes())
    return [digest.hexdigest() for digest in digests]


def _paired(baseline: list[dict], candidate: list[dict], metric: str = "full_task_success") -> dict:
    wins = sum(not a[metric] and b[metric] for a, b in zip(baseline, candidate, strict=True))
    losses = sum(a[metric] and not b[metric] for a, b in zip(baseline, candidate, strict=True))
    discordant = wins + losses
    p = sum(math.comb(discordant, k) for k in range(wins, discordant + 1)) / (2**discordant)
    return {
        "cases": len(baseline),
        "wins": wins,
        "losses": losses,
        "rate_delta": (wins - losses) / len(baseline) if baseline else None,
        "one_sided_p": p,
        "metric": metric,
    }


def _summary(rows: list[dict]) -> dict:
    def rate(key):
        return sum(bool(row[key]) for row in rows) / len(rows) if rows else None

    return {
        "cases": len(rows),
        **({
            "mean_inspected_faces": sum(sum(row["inspected_faces"]) for row in rows) / len(rows),
            **{f"{key}_rate": rate(key) for key in ("valid_setdown", "reacquired", "truncated", "physical_failure")},
        } if rows and "inspected_faces" in rows[0] else {}),
        **{
            f"{key}_rate": rate(key)
            for key in (
                "endpoint_success",
                "full_task_success",
                "early_acquisition",
                "recovered",
                "wrong_grip",
                "missed_hold",
            )
        },
        "mean_achieved_xy_mm": sum(row["achieved_xy_mm"] for row in rows) / len(rows) if rows else None,
        "mean_achieved_offset_mm": sum(row["achieved_offset_mm"] for row in rows) / len(rows) if rows else None,
        "mean_approach_error_reduction_mm": sum(row["approach_error_reduction_mm"] for row in rows) / len(rows)
        if rows
        else None,
        "per_case": rows,
    }


class RecoveryEvaluator:
    """Reuse one camera env and cache immutable baseline results across updates.

    ``env_factory(profile)`` is called once. The returned env must support
    reset_cases, get_observations, step and inner.settings. Each reset must clear
    any camera cache. Both policies use deterministic VisionStudent.forward.
    Batched corruption uses RigVision's fixed draw shapes, so comparisons retain
    the same batch size, order and padded final batch. Case physics is independent
    of batching, camera corruption is paired for this recorded batching schedule.

    ``__call__(baseline, candidate, iteration=None, seed=None)`` returns JSON-safe
    results and optionally writes recovery_eval_<iteration>.json. A different
    seed gives a fresh final comparison and invalidates cached baseline rows.
    """

    def __init__(
        self,
        env_factory: Callable,
        *,
        seed: int = 0,
        case_count: int = 96,
        case_ids=None,
        early_window_decisions: int | None = None,
        acquisition_dwell: int = 3,
        acquisition_grace_decisions: int = 8,
        output: Path | None = None,
        resume_context: dict | None = None,
    ):
        self.env_factory, self.seed, self.output = env_factory, int(seed), output
        self.resume_context = resume_context
        self.case_ids = list(range(case_count)) if case_ids is None else [int(c) for c in case_ids]
        if not self.case_ids or min(self.case_ids) < 0 or len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("Recovery case IDs must be unique and nonnegative")
        if (
            (early_window_decisions is not None and early_window_decisions < 1)
            or acquisition_dwell < 1
            or acquisition_grace_decisions < 0
        ):
            raise ValueError("Acquisition window and dwell must be positive")
        self.early_window, self.acquisition_dwell = early_window_decisions, acquisition_dwell
        self.acquisition_grace = acquisition_grace_decisions
        self.env = None
        self.base_cfg = None
        self._baseline_cache = {}
        self._reference_timing = {}

    @torch.inference_mode()
    def __call__(self, baseline, candidate, *, iteration=None, seed: int | None = None) -> dict:
        seed = self.seed if seed is None else int(seed)
        devices = _devices(baseline, candidate)
        with torch.random.fork_rng(devices=devices):
            _seed_torch(seed, devices)
            if self.env is None:
                self.env = self.env_factory("nominal")
                self.base_cfg = getattr(self.env, "recovery_start_cfg", self.env.inner.settings)
                if not self.env.inner.evaluation:
                    raise ValueError("Recovery evaluation requires an evaluation=True env and eval references")
            env = self.env
            profiles = {}
            for profile in ("nominal", "offset"):
                cfg = configure_starts(self.base_cfg, profile)
                originals = [
                    (obj, name, getattr(obj, name))
                    for obj, name in ((env.inner, "settings"), (env.inner, "cfg"), (env, "cfg"))
                    if hasattr(obj, name)
                ]
                try:
                    for obj, name, _ in originals:
                        setattr(obj, name, cfg)
                    key = (_policy_version(baseline), seed, profile, tuple(self.case_ids))
                    if key not in self._baseline_cache:
                        self._baseline_cache[key] = self._rollout(baseline, profile, seed, devices)
                    base = self._baseline_cache[key]
                    cand = self._rollout(candidate, profile, seed, devices)
                    self._check_pairs(base, cand)
                    profiles[profile] = {
                        "settings": asdict(cfg),
                        "baseline": _summary(base),
                        "candidate": _summary(cand),
                        "comparison": _paired(base, cand),
                        "early_acquisition_comparison": _paired(base, cand, "early_acquisition"),
                    }
                    meaningful = lambda r: r["achieved_xy_mm"] >= 3 and r["achieved_offset_mm"] >= 6
                    profiles[profile]["displaced_recovery_comparison"] = _paired(
                        [row for row in base if meaningful(row)], [row for row in cand if meaningful(row)], "recovered"
                    )
                    profiles[profile]["achieved_xy_strata"] = {
                        name: _paired([a for a in base if predicate(a)], [a for a in cand if predicate(a)])
                        for name, predicate in (
                            ("under_3mm", lambda r: r["achieved_xy_mm"] < 3),
                            ("3_to_6mm", lambda r: 3 <= r["achieved_xy_mm"] < 6),
                            ("at_least_6mm", lambda r: r["achieved_xy_mm"] >= 6),
                        )
                    }
                finally:
                    for obj, name, old in originals:
                        setattr(obj, name, old)
        nominal, offset = profiles["nominal"], profiles["offset"]
        displaced = [
            row
            for row in offset["baseline"]["per_case"]
            if row["achieved_xy_mm"] >= 3 and row["achieved_offset_mm"] >= 6
        ]
        nominal_retained = nominal["comparison"]["rate_delta"] >= 0
        wrong_grip_retained = all(
            p["candidate"]["wrong_grip_rate"] <= p["baseline"]["wrong_grip_rate"] for p in profiles.values()
        )
        evidence = {
            "nominal_retained": nominal_retained,
            "wrong_grip_not_increased": wrong_grip_retained,
            "meaningfully_displaced_cases": len(displaced),
            "meaningful_displacement_coverage": len(displaced) / len(self.case_ids),
            "recovery_gain_supported": bool(
                nominal_retained
                and wrong_grip_retained
                and len(displaced) >= max(8, len(self.case_ids) // 2)
                and offset["displaced_recovery_comparison"]["rate_delta"] > 0
                and offset["displaced_recovery_comparison"]["one_sided_p"] <= 0.05
            ),
        }
        nominal_rows = nominal["baseline"]["per_case"]
        offset_rows = offset["baseline"]["per_case"]
        state_timing = getattr(env, "teacher_timing", "clock") == "state"
        report = {
            "seed": seed,
            "iteration": iteration,
            "case_ids": self.case_ids,
            "camera_batch_size": env.num_envs,
            "early_window_decisions": self.early_window,
            "acquisition_dwell_decisions": self.acquisition_dwell,
            "acquisition_grace_decisions": None if state_timing else self.acquisition_grace,
            "definitions": {
                "endpoint_success": "Final reference frame reached, position <25mm, rotation <0.4rad, required contact supported",
                "full_task_success": "Environment complete, endpoint success, all planned view/handoff holds have dwell and releases have two supported samples, no wrong grip",
                "early_acquisition": ("Sustained target airborne pinch before the first supported release, without prior wrong grip"
                                      if state_timing else
                                      "Target airborne pinch for configured dwell by the reference acquisition plus grace, before the first supported release, without prior wrong grip"),
                "recovered": "Meaningful achieved XY>=3mm and XYZ>=6mm, early acquisition and full task success",
                "approach_error_reduction_mm": "Reduction in lateral jaw-to-brick error relative to the measured reference approach over the first eight 80 ms decisions",
            },
            "cross_profile_layout_matches": sum(
                a["layout_seed"] == b["layout_seed"] for a, b in zip(nominal_rows, offset_rows, strict=True)
            ),
            "profiles": profiles,
            "evidence": evidence,
        }
        if getattr(env, "reward_mode", None) == "milestone":
            report["reward_mode"] = "milestone"
            report["definitions"].update(
                endpoint_success="Stable studs-up physical handoff at the rig inspection point",
                full_task_success="Certified top and four distinct side faces, controlled setdown and regrasp, then handoff without a wrong grip",
                early_acquisition="First sustained physical lift of the target, without a wrong grip or time deadline",
                approach_error_reduction_mm="Reduction in measured lateral jaw-midpoint to brick-center distance over the first eight decisions",
                inspected_faces="One Boolean per certified physical face in +z, +x, -x, +y, -y order",
            )
        if self.output is not None:
            output = Path(self.output)
            output.mkdir(parents=True, exist_ok=True)
            label = "final" if iteration is None else str(iteration)
            path = output / f"recovery_eval_{label}_seed{seed}.json"
            temporary = path.with_suffix(".tmp")
            with temporary.open("w") as file:
                file.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(path)
            report["report_path"] = str(path)
        return report

    @staticmethod
    def _check_pairs(baseline, candidate) -> None:
        for a, b in zip(baseline, candidate, strict=True):
            for key in (
                "case_id",
                "clip_id",
                "start_frame",
                "layout_seed",
                "initial_camera_hash",
                "commanded_offset_m",
                "achieved_offset_m",
            ):
                if a[key] != b[key]:
                    raise RuntimeError(f"Unpaired recovery evaluation: case={a['case_id']} differs in {key}")

    def _acquisition_timing(self, refs, clips: list[int], frames_per_action: int) -> list[dict]:
        """Reference timing is diagnostic only, never an action or policy input."""
        for clip in set(clips) - self._reference_timing.keys():
            terminal = int(refs.terminal[clip])
            decisions = math.ceil(terminal / frames_per_action)
            certified, first_release, run = None, None, 0
            frames = torch.arange(1, decisions + 1, device=refs.contacts.device) * frames_per_action
            for decision, (fixed, moving, table) in enumerate(
                refs.contacts[clip, frames.clamp_max(terminal)].tolist(), 1
            ):
                run = run + 1 if fixed and moving and not table else 0
                if certified is None and run >= self.acquisition_dwell:
                    certified = decision
                if certified is not None and table and not (fixed or moving):
                    first_release = decision
                    break
            deadline = certified + self.acquisition_grace if certified is not None else decisions
            if first_release is not None:
                deadline = min(deadline, first_release - 1)
            if self.early_window is not None:
                deadline = min(deadline, self.early_window)
            self._reference_timing[clip] = {
                "reference_acquisition_decision": certified,
                "reference_first_release_decision": first_release,
                "acquisition_deadline_decision": deadline,
            }
        return [self._reference_timing[clip] for clip in clips]

    def _rollout(self, policy, profile: str, seed: int, devices: list[int]) -> list[dict]:
        env, rows = self.env, []
        inner, n, device = env.inner, env.num_envs, env.device
        state_timing = getattr(env, "teacher_timing", "clock") == "state"
        physical = getattr(env, "reward_mode", None) == "milestone"
        cache_dir, cache_key = None, None
        if self.output is not None and self.resume_context is not None:
            fingerprint = hashlib.sha256()
            for name, value in policy.state_dict().items():
                fingerprint.update(name.encode())
                fingerprint.update(str((value.dtype, tuple(value.shape))).encode())
                fingerprint.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            cache_key = {
                "version": 1, "context": self.resume_context, "policy": fingerprint.hexdigest(),
                "profile": profile, "seed": seed, "cases": self.case_ids, "batch_size": n,
                "settings": asdict(env.cfg), "early_window": self.early_window,
                "acquisition_dwell": self.acquisition_dwell, "acquisition_grace": self.acquisition_grace,
            }
            encoded_key = json.dumps(cache_key, sort_keys=True)
            cache_key = json.loads(encoded_key)
            digest = hashlib.sha256(encoded_key.encode()).hexdigest()
            cache_dir = Path(self.output) / ".batches" / digest
            cache_dir.mkdir(parents=True, exist_ok=True)
        for begin in range(0, len(self.case_ids), n):
            selected = self.case_ids[begin : begin + n]
            cache_path = cache_dir / f"{begin}.json" if cache_dir is not None else None
            if cache_path is not None and cache_path.is_file():
                try:
                    cached = json.loads(cache_path.read_text())
                    if cached["key"] == cache_key and [row["case_id"] for row in cached["rows"]] == selected:
                        rows.extend(cached["rows"])
                        continue
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            row_begin = len(rows)
            padding = [max(self.case_ids) + 1 + i for i in range(n - len(selected))]
            cases = torch.tensor(selected + padding, device=device, dtype=torch.long)
            # Give repeated layouts of the same clip independent camera corruption.
            # The two policies and both physical perturbation profiles share this seed.
            camera_seed = (seed + 4294967291 * selected[0]) % (2**63)
            _seed_torch(camera_seed, devices)
            env.reset_cases(cases, seed, camera_seed=camera_seed)
            if bool((inner.start_frame != 0).any()):
                raise RuntimeError("Recovery cases must start at frame zero")
            obs = env.get_observations()
            hashes = _image_hashes(obs, n)
            initial_error = env.approach_error()[:, :2].norm(dim=-1)
            approach_error = initial_error.clone()
            achieved = inner.start_achieved_offset.detach().cpu().tolist()
            commanded = inner.start_commanded_offset.detach().cpu().tolist()
            clips = inner.clip.detach().cpu().tolist()
            layouts = inner.layout_seeds.detach().cpu().tolist()
            timings = [{} for _ in clips] if physical else self._acquisition_timing(
                inner.refs, clips, getattr(inner.settings, "frames_per_action", 4))
            if not state_timing and not physical:
                deadlines = torch.tensor([timing["acquisition_deadline_decision"] for timing in timings], device=device)
            phase_count = inner.refs.phase_features.shape[0]
            zeros = lambda: torch.zeros(n, dtype=torch.bool, device=device)
            complete, endpoint, early_acquisition, wrong, reached = [zeros() for _ in range(5)]
            if physical:
                face_mask = torch.zeros((n, 5), device=device, dtype=torch.bool)
                setdown, reacquired, failed, truncated = [zeros() for _ in range(4)]
            passed_first_release = zeros()
            hold_expected = torch.zeros(n, phase_count, device=device, dtype=torch.long)
            hold_best, hold_current = torch.zeros_like(hold_expected), torch.zeros_like(hold_expected)
            release_expected, release_supported = torch.zeros_like(hold_expected), torch.zeros_like(hold_expected)
            acquisition_run = torch.zeros(n, dtype=torch.long, device=device)
            first_acquisition = torch.full((n,), -1, dtype=torch.long, device=device)
            error_sum = torch.zeros(n, device=device)
            step_count = torch.zeros(n, device=device)
            indices = torch.arange(n, device=device)
            with _isolated_policy(policy):
                for decision in range(int(env.max_episode_length) + 2):
                    live = ~inner.finished.clone()
                    actions = policy(obs, stochastic_output=False)
                    obs, _, _, extras = env.step(actions)
                    metrics = extras["task_metrics"]
                    if decision < 8:
                        approach_error = torch.where(live, metrics["approach_error_xy_m"], approach_error)
                    wrong |= live & (metrics["wrong_grip_seen"] | metrics["wrong_grip"])
                    complete |= metrics["complete"].bool() & live
                    error_sum += metrics["position_error_m"] * live
                    step_count += live
                    if physical:
                        acquired = live & metrics["milestone_lifted"] & ~wrong
                        first_acquisition = torch.where(acquired & (first_acquisition < 0), decision + 1, first_acquisition)
                        early_acquisition |= acquired
                        endpoint |= live & metrics["milestone_handoff"]
                        reached |= endpoint
                        face_mask |= live[:, None] & metrics["milestone_face_mask"]
                        setdown |= live & metrics["milestone_setdown"]
                        reacquired |= live & metrics["milestone_reacquired"]
                        failed |= live & metrics["failure"]
                        truncated |= live & metrics["truncated"]
                        if bool(inner.finished.all()):
                            break
                        continue
                    held, want_held = metrics["held"].bool(), metrics["expected_held"].bool()
                    released, want_released = metrics["released_supported"].bool(), metrics["expected_released"].bool()
                    stable = metrics["stable"] >= 0.35
                    hold_good = (
                        held
                        & stable
                        & (metrics["position_error_m"] < 0.025)
                        & (metrics["rotation_error_rad"] < 0.4)
                        & ~wrong
                    )
                    acquisition_run = torch.where(live & held & ~wrong, acquisition_run + 1, 0)
                    acquired = acquisition_run >= self.acquisition_dwell
                    first_acquisition = torch.where(acquired & (first_acquisition < 0), decision + 1, first_acquisition)
                    phase = inner.refs.phase[inner.clip, inner.frame]
                    features = inner.refs.phase_features[phase]
                    if state_timing:
                        passed_first_release |= live & features[:, 1] & released
                        early_acquisition |= acquired & ~passed_first_release
                    else:
                        early_acquisition |= acquired & ((decision + 1) <= deadlines)
                    hold_sample = live & want_held & (features[:, 0] | features[:, 2])
                    hold_expected[indices, phase] += hold_sample.long()
                    current = torch.where(hold_sample & hold_good, hold_current[indices, phase] + 1, 0)
                    hold_current[indices, phase] = current
                    hold_best[indices, phase] = torch.maximum(hold_best[indices, phase], current)
                    release_sample = live & want_released & features[:, 1]
                    release_expected[indices, phase] += release_sample.long()
                    release_supported[indices, phase] += (release_sample & released).long()
                    end = live & (inner.frame >= inner.refs.terminal[inner.clip])
                    supported = (~want_held | held) & (~want_released | released)
                    endpoint |= (
                        end
                        & supported
                        & (~want_held | stable)
                        & ~metrics["wrong_grip"].bool()
                        & (metrics["position_error_m"] < 0.025)
                        & (metrics["rotation_error_rad"] < 0.4)
                    )
                    reached |= end
                    if bool(inner.finished.all()):
                        break
            if physical:
                holds_ok, releases_ok = face_mask.all(-1), setdown & reacquired
            else:
                holds_ok = (hold_best >= hold_expected.clamp_max(self.acquisition_dwell)).all(-1)
                releases_ok = (release_supported >= release_expected.clamp_max(2)).all(-1)
            full = complete & endpoint & holds_ok & releases_ok & ~wrong
            for i, case in enumerate(selected):
                xy = math.hypot(*achieved[i][:2]) * 1000
                xyz = math.sqrt(sum(v * v for v in achieved[i])) * 1000
                rows.append({
                    "case_id": case,
                    "case_uid": f"{seed}:{case}:{profile}",
                    "profile": profile,
                    **timings[i],
                    "acquisition_deadline_decision": None if state_timing or physical else timings[i]["acquisition_deadline_decision"],
                    "seed": seed,
                    "clip_id": inner.refs.clip_ids[clips[i]],
                    "start_frame": 0,
                    "layout_seed": layouts[i],
                    "camera_seed": camera_seed,
                    "initial_camera_hash": hashes[i],
                    "commanded_offset_m": commanded[i],
                    "achieved_offset_m": achieved[i],
                    "achieved_xy_mm": xy,
                    "achieved_offset_mm": xyz,
                    "initial_approach_error_xy_mm": float(initial_error[i] * 1000),
                    "approach_check_decision": min(8, int(step_count[i])),
                    "approach_error_xy_mm": float(approach_error[i] * 1000),
                    "approach_error_reduction_mm": float((initial_error[i] - approach_error[i]) * 1000),
                    "reached_endpoint": bool(reached[i]),
                    "environment_complete": bool(complete[i]),
                    "endpoint_success": bool(endpoint[i]),
                    "full_task_success": bool(full[i]),
                    "early_acquisition": bool(early_acquisition[i]),
                    "first_acquisition_decision": int(first_acquisition[i]),
                    "recovered": bool(xy >= 3 and xyz >= 6 and early_acquisition[i] and full[i]),
                    "wrong_grip": bool(wrong[i]),
                    "missed_hold": not bool(holds_ok[i]),
                    "missed_release": not bool(releases_ok[i]),
                    **({"inspected_faces": face_mask[i].tolist(), "valid_setdown": bool(setdown[i]),
                        "reacquired": bool(reacquired[i]), "physical_failure": bool(failed[i]),
                        "truncated": bool(truncated[i])} if physical else {}),
                    "initially_blocked": bool(inner.initially_blocked[i]),
                    "mean_position_error_m": float(error_sum[i] / step_count[i].clamp_min(1)),
                })
            if cache_path is not None:
                temporary = cache_path.with_suffix(".tmp")
                with temporary.open("w") as file:
                    json.dump({"key": cache_key, "rows": rows[row_begin:]}, file, allow_nan=False)
                    file.flush()
                    os.fsync(file.fileno())
                temporary.replace(cache_path)
        return rows


def evaluate_recovery(baseline, candidate, env_factory: Callable, **kwargs) -> dict:
    """One comparison. Reuse RecoveryEvaluator directly for periodic training evals."""
    iteration = kwargs.pop("iteration", None)
    return RecoveryEvaluator(env_factory, **kwargs)(baseline, candidate, iteration=iteration)
