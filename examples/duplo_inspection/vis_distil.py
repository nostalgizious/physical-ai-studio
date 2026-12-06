# Vendored verbatim from Atarilab/mjlab origin/dev/vis-distil @ 36d2bb0b:
# MixedPolicyCollectionCfg (src/mjlab/rl/distillation/config.py) and
# compute_p_teacher_execute + MixedPolicyDistillation
# (src/mjlab/rl/distillation/mixed_policy_distillation.py). Copied so the team
# checkout on dev/dex-manipulation stays untouched; only the imports are local.
"""Mixed-policy distillation with teacher-driven exploration (vendored)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from rsl_rl.algorithms import Distillation
from tensordict import TensorDict

@dataclass
class MixedPolicyCollectionCfg:
  """Configuration for mixed-policy collection during distillation.

  When enabled, the teacher executes actions in some fraction of
  environments, producing clean training data from states the teacher
  would visit. The fraction decays from ``p_start`` to ``p_end`` over
  ``progress_end`` fraction of training.
  """

  enabled: bool = False
  """Whether mixed-policy collection is active."""

  p_start: float = 0.3
  """Initial fraction of teacher-executed environments. Monitor "Loss/distillation/fraction_teacher_executed_current_envs" to see the real fraction, which will initially be much higher as teacher envs have longer episodes."""

  p_end: float = 0.01
  """Final fraction of teacher-executed environments."""

  progress_end: float = 0.3
  """Fraction of training iterations over which the schedule decays."""

  resample_mode: Literal["episode", "step"] = "episode"
  """When to resample the teacher mask: per-episode or per-step."""

  teacher_exec_loss_weight: float = 0.5
  """Weight for teacher-executed sample loss in the combined loss."""

  student_exec_loss_weight: float = 1.0
  """Weight for student-executed sample loss in the combined loss."""

  loss_reduction: Literal["group_mean", "sample_mean"] = "group_mean" # group_mean ensures that the signal from a competent teacher doesnt overshadow student loss
  """How to combine teacher and student losses.

  ``group_mean``: each group's mean loss is weighted and normalized by
  the sum of active weights.  ``sample_mean``: each sample contributes
  proportionally to its group weight.
  """


def compute_p_teacher_execute(
  iteration: int,
  max_iterations: int,
  cfg: MixedPolicyCollectionCfg,
) -> float:
  """Compute the current teacher-execution probability from a linear schedule.

  Args:
    iteration: Current 0-indexed iteration.
    max_iterations: Total number of iterations.
    cfg: Mixed-policy collection configuration.

  Returns:
    Probability in ``[min(p_start, p_end), max(p_start, p_end)]``.
  """
  if not cfg.enabled:
    return 0.0
  if max_iterations <= 1:
    return float(cfg.p_end)
  progress = float(iteration) / float(max(1, max_iterations - 1))
  if cfg.progress_end <= 0.0:
    phase = 1.0
  else:
    phase = min(progress / float(cfg.progress_end), 1.0)
  p = float(cfg.p_start) + phase * (float(cfg.p_end) - float(cfg.p_start))
  lo, hi = sorted([float(cfg.p_start), float(cfg.p_end)])
  return max(lo, min(hi, p))


class MixedPolicyDistillation(Distillation):
  """Distillation with mixed teacher/student action execution.

  A fraction of environments are driven by the teacher (decaying from
  ``p_start`` to ``p_end``).  The behavior-cloning loss separates
  teacher-executed and student-executed samples and combines them via
  configurable reduction.
  """

  def __init__(
    self,
    student,
    teacher,
    storage,
    num_envs: int,
    mixed_policy_collection: MixedPolicyCollectionCfg | None = None,
    loss_type: str = "mse",
    **kwargs: Any,
  ) -> None:
    super().__init__(student, teacher, storage, **kwargs)

    self.mixed_policy_cfg = mixed_policy_collection or MixedPolicyCollectionCfg()
    if isinstance(self.mixed_policy_cfg, dict):
      self.mixed_policy_cfg = MixedPolicyCollectionCfg(**self.mixed_policy_cfg)
    self.num_envs = int(num_envs)
    self.loss_type = loss_type
    self.current_iteration = 0
    self.max_iterations = 1

    self.execute_teacher_mask = torch.zeros(
      self.num_envs,
      dtype=torch.bool,
      device=self.device,
    )
    self._needs_mask_resample = torch.ones(
      self.num_envs,
      dtype=torch.bool,
      device=self.device,
    )
    self._p_teacher_execute = 0.0

  # ------------------------------------------------------------------
  # Schedule
  # ------------------------------------------------------------------

  def _update_p_teacher_execute(self) -> None:
    self._p_teacher_execute = compute_p_teacher_execute(
      self.current_iteration,
      self.max_iterations,
      self.mixed_policy_cfg,
    )

  # ------------------------------------------------------------------
  # Mask resampling
  # ------------------------------------------------------------------

  def _resample_execute_teacher_mask(self) -> None:
    if self.mixed_policy_cfg.resample_mode == "episode":
      ids = self._needs_mask_resample.nonzero(as_tuple=False).flatten()
      if ids.numel() > 0:
        rand = torch.rand(ids.numel(), device=self.device)
        self.execute_teacher_mask[ids] = rand < self._p_teacher_execute
        self._needs_mask_resample[ids] = False
    else:
      self.execute_teacher_mask[:] = (
        torch.rand(self.num_envs, device=self.device) < self._p_teacher_execute
      )

  # ------------------------------------------------------------------
  # act — choose teacher or student per env
  # ------------------------------------------------------------------

  def act(self, obs: TensorDict) -> torch.Tensor:
    with torch.no_grad():
      student_actions = self.student(obs, stochastic_output=True).detach()
      teacher_actions = self.teacher(obs).detach()

    self.transition.privileged_actions = teacher_actions

    if not self.mixed_policy_cfg.enabled:
      self.transition.actions = student_actions
      self.transition.observations = obs
      return student_actions

    self._update_p_teacher_execute()
    self._resample_execute_teacher_mask()

    mask = self.execute_teacher_mask.reshape(-1, 1)
    executed = torch.where(mask, teacher_actions, student_actions).detach()

    obs_with_mask = obs.clone()
    obs_with_mask["execute_teacher_mask"] = mask.float()

    self.transition.actions = executed
    self.transition.observations = obs_with_mask
    return executed

  # ------------------------------------------------------------------
  # process_env_step — resample mask on episode boundaries
  # ------------------------------------------------------------------

  def process_env_step(
    self,
    obs: TensorDict,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    extras: dict[str, torch.Tensor],
  ) -> None:
    done_envs = dones.reshape(-1).bool().clone()
    super().process_env_step(obs, rewards, dones, extras)
    if (
      self.mixed_policy_cfg.enabled and self.mixed_policy_cfg.resample_mode == "episode"
    ):
      self._needs_mask_resample |= done_envs

  # ------------------------------------------------------------------
  # update — per-sample loss with teacher/student mask
  # ------------------------------------------------------------------

  def update(self) -> dict[str, float]:
    """Run optimization epochs and return distillation losses.

    When ``mixed_policy_collection`` is enabled the loss is computed
    per-sample and combined via ``group_mean`` or ``sample_mean``
    reduction.  When disabled the upstream ``Distillation.update``
    behavior is preserved.
    """
    self.num_updates += 1
    mean_behavior_loss = 0
    loss = 0
    cnt = 0

    teacher_loss_sum = 0.0
    teacher_loss_batches = 0
    student_loss_sum = 0.0
    student_loss_batches = 0
    total_teacher_samples = 0
    total_student_samples = 0

    cfg = self.mixed_policy_cfg
    enabled = cfg.enabled

    for _epoch in range(self.num_learning_epochs):
      self.student.reset(hidden_state=self.last_hidden_states[0])
      self.teacher.reset(hidden_state=self.last_hidden_states[1])
      self.student.detach_hidden_state()
      for batch in self.storage.generator():
        # Inference of the student for gradient computation.
        pred = self.student(batch.observations)

        if not enabled:
          # Original behavior — direct loss_fn call.
          behavior_loss = self.loss_fn(pred, batch.privileged_actions)
        else:
          target = batch.privileged_actions.detach()  # type: ignore[union-attr]

          # Per-sample loss.
          if self.loss_type == "mse":
            sample_loss = (pred - target).square().mean(dim=-1)
          elif self.loss_type == "huber":
            sample_loss = torch.nn.functional.huber_loss(
              pred,
              target,
              reduction="none",
            ).mean(dim=-1)
          else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

          # Mask extraction with validation.
          if "execute_teacher_mask" not in batch.observations:  # type: ignore[operator]
            raise RuntimeError(
              "Mixed-policy enabled but execute_teacher_mask missing from "
              "storage. Inject it into storage_obs before RolloutStorage "
              "construction."
            )
          teacher_mask = batch.observations["execute_teacher_mask"].reshape(-1) > 0.5  # type: ignore[index, union-attr]
          student_mask = ~teacher_mask

          # Loss reduction.
          zero = pred.sum() * 0.0
          if cfg.loss_reduction == "group_mean":
            batch_loss = zero
            active_weight_sum = zero

            if teacher_mask.any():
              t_loss = sample_loss[teacher_mask].mean()
              batch_loss = batch_loss + cfg.teacher_exec_loss_weight * t_loss
              active_weight_sum = active_weight_sum + cfg.teacher_exec_loss_weight

            if student_mask.any():
              s_loss = sample_loss[student_mask].mean()
              batch_loss = batch_loss + cfg.student_exec_loss_weight * s_loss
              active_weight_sum = active_weight_sum + cfg.student_exec_loss_weight

            behavior_loss = batch_loss / active_weight_sum.clamp_min(1e-8)
          else:  # sample_mean
            weights = torch.ones_like(sample_loss)
            weights[teacher_mask] = cfg.teacher_exec_loss_weight
            weights[student_mask] = cfg.student_exec_loss_weight
            behavior_loss = (weights * sample_loss).sum() / weights.sum().clamp_min(1.0)

          # Logging — safe accumulation with sums + counts.
          if teacher_mask.any():
            teacher_loss_sum += float(sample_loss[teacher_mask].mean().item())
            teacher_loss_batches += 1
            total_teacher_samples += int(teacher_mask.sum())
          if student_mask.any():
            student_loss_sum += float(sample_loss[student_mask].mean().item())
            student_loss_batches += 1
            total_student_samples += int(student_mask.sum())

        # Total loss.
        loss = loss + behavior_loss
        mean_behavior_loss += float(behavior_loss.item())
        cnt += 1

        # Gradient step.
        if cnt % self.gradient_length == 0:
          self.optimizer.zero_grad()
          loss.backward()
          if self.is_multi_gpu:
            self.reduce_parameters()
          if self.max_grad_norm:
            torch.nn.utils.clip_grad_norm_(
              self.student.parameters(), self.max_grad_norm
            )
          self.optimizer.step()
          self.student.detach_hidden_state()
          loss = 0

        # Reset dones.
        self.student.reset(batch.dones.view(-1))  # type: ignore[union-attr]
        self.teacher.reset(batch.dones.view(-1))  # type: ignore[union-attr]
        self.student.detach_hidden_state(batch.dones.view(-1))  # type: ignore[union-attr]

    mean_behavior_loss /= max(cnt, 1)
    self.storage.clear()
    self.last_hidden_states = (
      self.student.get_hidden_state(),
      self.teacher.get_hidden_state(),
    )
    self.student.detach_hidden_state()

    loss_dict: dict[str, float] = {"behavior": mean_behavior_loss}

    if enabled:
      loss_dict["distillation/loss_teacher_executed"] = (
        teacher_loss_sum / teacher_loss_batches
        if teacher_loss_batches > 0
        else float("nan")
      )
      loss_dict["distillation/loss_student_executed"] = (
        student_loss_sum / student_loss_batches
        if student_loss_batches > 0
        else float("nan")
      )
      loss_dict["distillation/p_teacher_execute"] = float(self._p_teacher_execute)
      total_samples = total_teacher_samples + total_student_samples
      loss_dict["distillation/fraction_teacher_executed_samples"] = (
        total_teacher_samples / max(total_samples, 1)
      )
      loss_dict["distillation/fraction_teacher_executed_current_envs"] = (
        self.execute_teacher_mask.float().mean().item()
      )

    return loss_dict
