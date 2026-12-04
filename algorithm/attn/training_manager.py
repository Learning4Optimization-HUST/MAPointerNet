"""Training Manager for StopFlat model.

This module contains the TrainingManager class which handles loss computation,
gradient updates, and advantage normalization for MTSP RL training.

Key responsibilities:
- Computing policy gradient loss
- Computing team rewards and advantages
- Performing gradient updates with mixed precision
- Normalizing advantages within augmentation groups
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from configs.train_config import TrainConfig
from tools.precision_utils import PrecisionManager


@dataclass
class TrainStats:
    """Training step statistics for logging."""

    act_loss: float
    act_ent_loss: float
    grad_norm: float
    avg_stay_prob: Optional[float]
    group_invalid_ratio: float
    valid_logp_ratio: float
    step_adv_zero_ratio: Optional[float] = None
    move_loss: float = 0.0  # Bernoulli REINFORCE component (per-agent move gate)
    move_entropy: float = 0.0  # Bernoulli entropy regularization component
    activate_ratio: float = 0.0
    active_agent_ratio: Optional[float] = None
    max_advantage: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary for logging."""
        return {
            "act_loss": self.act_loss,
            "act_ent_loss": self.act_ent_loss,
            "grad": self.grad_norm,
            "avg_stay_prob": self.avg_stay_prob,
            "group_invalid_ratio": self.group_invalid_ratio,
            "step_adv_zero_ratio": self.step_adv_zero_ratio,
            "valid_logp_ratio": self.valid_logp_ratio,
            "move_loss": self.move_loss,
            "move_entropy": self.move_entropy,
            "activate_ratio": self.activate_ratio,
            "active_agent_ratio": self.active_agent_ratio,
            "max_advantage": self.max_advantage,
        }


@dataclass(frozen=True)
class MoveLossConfig:
    use_move_rl: bool
    move_rl_coef: float
    use_move_entropy: bool
    move_entropy_coef: float


class TrainingManager:
    """Handles loss computation and optimization for MTSP RL training.

    The TrainingManager is responsible for:
    - Computing policy gradient loss with advantage normalization
    - Computing team rewards with optional step penalties
    - Performing backward pass and optimizer updates
    - Computing training statistics for logging

    Args:
        model: The neural network model
        optimizer: PyTorch optimizer
        config: Training configuration
        device: Torch device for computations
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: TrainConfig,
        device: torch.device,
    ):
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.train_count = 0
        self.grad_max_norm = getattr(config, "grad_max_norm", 0.5)

        self._cache_config_values()

        self.precision_manager = PrecisionManager(
            dtype_str=config.amp_dtype,
            enabled=config.amp_enabled,
            device=device
        )

    def _cache_config_values(self):
        """Cache config values to reduce repeated getattr calls."""
        cfg = self.config

        def get(attr, default):
            return getattr(cfg, attr, default)

        self.entropy_coef = get("entropy_coef", 0.0)
        self.use_entropy_loss = get("use_entropy_loss", True)
        self.use_step_penalty = get("use_step_penalty", True)
        self.step_penalty_base = float(get("step_penalty_base", 3e-4))
        self.step_advantage_weight = float(get("step_advantage_weight", 0.0))
        self.use_joint_action_logp = get("use_joint_action_logp", True)
        self.use_joint_action_entropy = get("use_joint_action_entropy", False)
        self.advantage_norm_mode = get("advantage_norm_mode", "zscore")
        self.pg_divide_by_finished_step = bool(get("pg_divide_by_finished_step", True))
        self.advantage_scale = float(get("advantage_scale", 1.0))
        self.advantage_clip_abs = float(get("advantage_clip_abs", 0.0))
        self.advantage_zscore_std_floor = float(get("advantage_zscore_std_floor", 0.0))

        self.ml_cfg = MoveLossConfig(
            use_move_rl=get("use_move_rl", True),
            move_rl_coef=get("move_rl_coef", 1.0),
            use_move_entropy=get("use_move_entropy", True),
            move_entropy_coef=get("move_entropy_coef", 0.0),
        )

    def learn(self, result) -> TrainStats:
        """Update model from episode result.

        Args:
            result: EpisodeResult or object with act_logp, act_entropy,
                   advantages, finished_step, sample_mask attributes

        Returns:
            TrainStats with training metrics
        """
        self.model.train()
        self.train_count += 1

        act_logp = result.act_logp
        act_entropy = result.act_entropy
        action_advantages = result.advantages
        if action_advantages is None:
            raise ValueError("result.advantages must be set before learn()")
        move_advantages = getattr(result, "move_advantages", None)
        if move_advantages is None:
            move_advantages = action_advantages
        finished_step = result.finished_step
        sample_mask = result.sample_mask
        avg_stay_prob = getattr(result, "avg_stay_prob", None)
        step_adv_zero_ratio = getattr(result, "step_adv_zero_ratio", None)
        move_logp = getattr(result, "move_logp", None)
        move_entropy = getattr(result, "move_entropy", None)

        autocast_ctx = self.precision_manager.get_autocast_context()

        with autocast_ctx:
            act_loss = self._compute_pg(
                act_logp, action_advantages, finished_step, sample_mask
            )

            act_ent_loss, entropy_term = self._compute_policy_entropy_term(act_entropy)

            move_loss = self._compute_move_rl_loss(
                move_advantages,
                sample_mask,
                move_logp,
            )
            move_entropy_reg = self._compute_move_entropy_reg(sample_mask, move_entropy)

            loss = act_loss + entropy_term
            loss_terms = [
                (self.ml_cfg.move_rl_coef, move_loss, self.ml_cfg.use_move_rl),
                (-self.ml_cfg.move_entropy_coef, move_entropy_reg, self.ml_cfg.use_move_entropy and self.ml_cfg.move_entropy_coef > 0),
            ]
            for coef, term, use in loss_terms:
                if use:
                    loss = loss + coef * term

            if not self.precision_manager.check_numerical_stability(loss):
                # Skip this update - return zero grad norm to indicate skipped
                self.optimizer.zero_grad(set_to_none=True)
                avg_stay_prob_val = (
                    avg_stay_prob.item()
                    if isinstance(avg_stay_prob, torch.Tensor)
                    else avg_stay_prob
                )
                return TrainStats(
                    act_loss=float('nan'),
                    act_ent_loss=float('nan'),
                    grad_norm=float('nan'),
                    avg_stay_prob=avg_stay_prob_val,
                    group_invalid_ratio=0.0,
                    valid_logp_ratio=0.0,
                    step_adv_zero_ratio=step_adv_zero_ratio,
                    move_loss=0.0,
                    move_entropy=0.0,
                    max_advantage=float('nan'),
                )

            scaler = self.precision_manager.get_grad_scaler()
            scaler.scale(loss).backward()

        scaler = self.precision_manager.get_grad_scaler()
        scaler.unscale_(self.optimizer)
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_max_norm)

        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            scaler.update()
        else:
            scaler.step(self.optimizer)
            scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

        avg_stay_prob_val = (
            avg_stay_prob.item()
            if isinstance(avg_stay_prob, torch.Tensor)
            else avg_stay_prob
        )

        activate_ratio = sample_mask.sum().item() / sample_mask.numel()
        valid_ratio = float(activate_ratio)
        active_agent_ratio = self._compute_active_agent_ratio(
            sample_mask=sample_mask,
            active_agent_mask=getattr(result, "active_agent_mask", None),
        )

        if isinstance(action_advantages, torch.Tensor):
            advantages_for_check = action_advantages
        else:
            advantages_for_check = torch.from_numpy(action_advantages)

        group_invalid_ratio = (
            torch.isclose(advantages_for_check, torch.zeros_like(advantages_for_check))
            .sum()
            .item()
            / advantages_for_check.numel()
        )

        max_advantage = advantages_for_check.max().item()

        return TrainStats(
            act_loss=act_loss.item(),
            act_ent_loss=(
                act_ent_loss.item()
                if torch.is_tensor(act_ent_loss)
                else act_ent_loss
            ),
            grad_norm=grad_norm.item(),
            avg_stay_prob=avg_stay_prob_val,
            group_invalid_ratio=group_invalid_ratio,
            valid_logp_ratio=valid_ratio,
            step_adv_zero_ratio=step_adv_zero_ratio,
            activate_ratio=float(activate_ratio),
            active_agent_ratio=active_agent_ratio,
            max_advantage=max_advantage,
            move_loss=move_loss.item() if torch.is_tensor(move_loss) else float(move_loss),
            move_entropy=move_entropy_reg.item() if torch.is_tensor(move_entropy_reg) else float(move_entropy_reg),
        )

    def _compute_active_agent_ratio(
        self,
        *,
        sample_mask: Tensor,
        active_agent_mask: Optional[Tensor],
    ) -> Optional[float]:
        """Compute average activated-agent fraction over valid steps.

        active_agent_mask: [B, A, T] boolean mask indicating agents effectively active (and can move).
        sample_mask: [B, T] boolean valid-step mask.
        """
        if active_agent_mask is None:
            return None
        if not (torch.is_tensor(active_agent_mask) and torch.is_tensor(sample_mask)):
            return None
        if active_agent_mask.numel() == 0 or sample_mask.numel() == 0:
            return None

        # Align steps
        t = min(active_agent_mask.size(-1), sample_mask.size(-1))
        active_agent_mask = active_agent_mask[..., :t]
        sample_mask = sample_mask[..., :t]

        denom_steps = sample_mask.to(dtype=torch.float32).sum().clamp(min=1.0)
        # [B, A, T] -> [B, T]
        active_count = active_agent_mask.to(dtype=torch.float32).sum(dim=1)
        ratio_per_step = active_count / float(active_agent_mask.size(1))
        numer = (ratio_per_step * sample_mask.to(dtype=ratio_per_step.dtype)).sum()
        return (numer / denom_steps).item()

    def _compute_policy_entropy_term(self, act_entropy: Tensor) -> tuple[Tensor, Tensor | float]:
        """Compute policy entropy term.

        Always returns the raw entropy value for logging, but only includes it in the
        total loss when use_entropy_loss=True.
        """
        act_ent_loss = act_entropy
        entropy_term = self.entropy_coef * (-act_ent_loss) if self.use_entropy_loss else 0.0
        return act_ent_loss, entropy_term

    def update_entropy_coefs(
        self,
        *,
        entropy_coef: float | None = None,
        move_entropy_coef: float | None = None,
    ) -> None:
        """Update entropy coefficients used in loss.

        This is designed for epoch-level scheduling (e.g., cosine annealing).
        """
        if entropy_coef is not None:
            self.entropy_coef = float(entropy_coef)
        if move_entropy_coef is not None:
            self.ml_cfg = replace(
                self.ml_cfg,
                move_entropy_coef=float(move_entropy_coef),
            )

    def _cast_sample_mask(self, sample_mask: Tensor, target: Tensor) -> Tensor:
        """Cast sample mask to target tensor dtype/device."""
        if torch.is_tensor(sample_mask):
            return sample_mask.to(device=target.device, dtype=target.dtype)
        return torch.as_tensor(sample_mask, device=target.device, dtype=target.dtype)

    def _expand_sample_mask(self, sample_mask: Tensor, target: Tensor) -> Tensor:
        """Expand [B, T] sample mask to match [B, A, T]-like target shape."""
        return self._cast_sample_mask(sample_mask, target).unsqueeze(1).expand_as(target)

    def _prepare_sample_masks(
        self,
        sample_mask: Optional[Tensor],
        *,
        move_target: Optional[Tensor] = None,
    ) -> Optional[Tensor]:
        """Prepare reusable [B,A,T]-like sample mask for the move branch."""
        if sample_mask is None:
            return None

        if move_target is None:
            return None

        move_mask = self._cast_sample_mask(sample_mask, move_target)
        if move_mask.device != move_target.device or move_mask.dtype != move_target.dtype:
            move_mask = move_mask.to(device=move_target.device, dtype=move_target.dtype)
        return move_mask.unsqueeze(1).expand_as(move_target)

    def _masked_mean(self, values: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Compute mean(values) over valid entries selected by mask."""
        if mask is None:
            return values.mean()
        weighted = values * mask
        return weighted.sum() / mask.sum().clamp(min=1)

    def _compute_move_rl_loss(
        self,
        advantages: Tensor | np.ndarray,
        sample_mask: Optional[Tensor],
        move_logp: Optional[Tensor],
    ) -> Tensor | float:
        """Compute move-branch REINFORCE loss (without applying coefficient)."""
        if (not self.ml_cfg.use_move_rl) or move_logp is None:
            return 0.0

        # Ensure advantages is Tensor for broadcast math
        if isinstance(advantages, np.ndarray):
            advantages = torch.from_numpy(advantages).to(self.device)
        move_mask_expanded = self._prepare_sample_masks(sample_mask, move_target=move_logp)
        advs_expanded = advantages.unsqueeze(1).expand_as(move_logp)  # [B, A, T]
        move_objective = move_logp * advs_expanded
        if move_mask_expanded is not None:
            return -self._masked_mean(move_objective, move_mask_expanded)
        return -self._masked_mean(move_objective)

    def _compute_move_entropy_reg(
        self,
        sample_mask: Optional[Tensor],
        move_entropy: Optional[Tensor],
    ) -> Tensor | float:
        """Compute move-branch entropy regularization term (without coefficient)."""
        if (
            (not self.ml_cfg.use_move_entropy)
            or self.ml_cfg.move_entropy_coef <= 0
            or move_entropy is None
        ):
            return 0.0
        move_mask_expanded = self._prepare_sample_masks(sample_mask, move_target=move_entropy)
        if move_mask_expanded is not None:
            return self._masked_mean(move_entropy, move_mask_expanded)
        return self._masked_mean(move_entropy)

    def _compute_pg(
        self,
        act_logp: Tensor,
        advs: Tensor,
        finished_step: Tensor,
        sample_mask: Tensor,
    ) -> Tensor:
        """Compute policy gradient loss."""
        # Convert numpy arrays to tensors if needed
        if isinstance(advs, np.ndarray):
            advs = torch.from_numpy(advs).to(dtype=act_logp.dtype, device=act_logp.device)
        if isinstance(finished_step, np.ndarray):
            finished_step = torch.from_numpy(finished_step).to(dtype=torch.float, device=act_logp.device)
        if isinstance(sample_mask, np.ndarray):
            sample_mask = torch.from_numpy(sample_mask).to(device=act_logp.device)

        logp_sum = (act_logp * sample_mask[:, None, :]).sum(dim=-1, keepdim=True)
        if self.pg_divide_by_finished_step:
            # Clamp finished_step to avoid division by zero
            finished_step_safe = finished_step.float().clamp(min=1)
            logp_agg = logp_sum / finished_step_safe[:, None, None]
        else:
            logp_agg = logp_sum

        if self.use_joint_action_logp:
            logp_tensor = logp_agg.sum(dim=1)
            adv_tensor = advs
        else:
            logp_tensor = logp_agg
            # advs is [B, 1], need [B, A, 1] - add agent dimension first
            adv_tensor = advs.unsqueeze(1).expand_as(logp_tensor)

        return -(logp_tensor * adv_tensor).mean()

    def compute_team_rewards(
        self,
        costs: np.ndarray | Tensor,
        finished_step: Tensor | np.ndarray,
        city_num: Optional[int] = None,
        agent_num: Optional[int] = None,
        use_step_penalty: Optional[bool] = None,
        step_penalty_base: Optional[float] = None,
    ) -> np.ndarray | Tensor:
        """Compute team rewards with optional step penalty.

        Args:
            costs: Per-agent costs [B, A]
            finished_step: Number of steps per episode [B]
            city_num: Number of cities (optional, for step penalty)
            agent_num: Number of agents (optional, for step penalty)
            use_step_penalty: Override for step penalty toggle (None uses config.use_step_penalty)
            step_penalty_base: Override for step penalty base (None uses config.step_penalty_base)

        Returns:
            Team rewards [B, 1]
        """
        if use_step_penalty is None:
            use_step_penalty = bool(self.use_step_penalty)
        else:
            use_step_penalty = bool(use_step_penalty)
        if step_penalty_base is None:
            step_penalty_base_val = float(self.step_penalty_base)
        else:
            step_penalty_base_val = float(step_penalty_base)

        if torch.is_tensor(costs):
            return self._compute_team_rewards_torch(
                costs,
                finished_step,
                city_num=city_num,
                agent_num=agent_num,
                use_step_penalty=use_step_penalty,
                step_penalty_base=step_penalty_base_val,
            )

        # Apply step penalty if enabled
        if (
            use_step_penalty
            and finished_step is not None
            and city_num is not None
            and agent_num is not None
        ):
            step_baseline = math.ceil(city_num / agent_num)
            # costs is numpy here; keep penalty computation in numpy for consistency.
            if isinstance(finished_step, torch.Tensor):
                finished_step = finished_step.detach().cpu().numpy()

            # Penalty proportional to group mean of max costs * step deviation
            batch_size = costs.shape[0]
            group_size = int(self.config.augment_factor * self.config.repeat_times)
            max_cost = np.max(costs, axis=-1, keepdims=True)  # [B, 1]
            # Group mean: reshape -> mean per group -> expand back
            group_mean = max_cost.reshape(batch_size // group_size, group_size).mean(axis=-1, keepdims=True)  # [B//G, 1]
            group_mean = np.broadcast_to(group_mean, (batch_size // group_size, group_size)).reshape(batch_size, 1)  # [B, 1]
            penalty = (group_mean * step_penalty_base_val) * (finished_step[:, None] - step_baseline)

            costs = costs + penalty

        # Team reward is negative of max cost (min-max objective)
        rewards = -costs
        return np.min(rewards, axis=-1, keepdims=True)

    def _compute_team_rewards_torch(
        self,
        costs: Tensor,
        finished_step: Tensor | np.ndarray,
        *,
        city_num: Optional[int],
        agent_num: Optional[int],
        use_step_penalty: bool,
        step_penalty_base: float,
    ) -> Tensor:
        """Torch implementation of compute_team_rewards (keeps computation on device)."""
        if isinstance(finished_step, np.ndarray):
            finished_step_t = torch.as_tensor(
                finished_step, device=costs.device, dtype=torch.float32
            )
        else:
            finished_step_t = finished_step.to(device=costs.device, dtype=torch.float32)

        # Ensure [B, 1] for broadcast math
        if finished_step_t.dim() == 1:
            finished_step_t = finished_step_t.unsqueeze(-1)
        elif finished_step_t.dim() == 2 and finished_step_t.size(-1) == 1:
            pass
        else:
            finished_step_t = finished_step_t.view(finished_step_t.size(0), -1)
            if finished_step_t.size(-1) != 1:
                finished_step_t = finished_step_t[:, :1]

        costs_t = costs.to(dtype=torch.float32)

        if (
            use_step_penalty
            and city_num is not None
            and agent_num is not None
            and finished_step_t is not None
        ):
            step_baseline = float(math.ceil(city_num / agent_num))
            batch_size = costs_t.size(0)
            group_size = int(self.config.augment_factor * self.config.repeat_times)
            max_cost = costs_t.max(dim=-1, keepdim=True).values  # [B, 1]
            # Group mean: reshape -> mean per group -> expand back
            group_mean = max_cost.view(batch_size // group_size, group_size).mean(dim=-1, keepdim=True)  # [B//G, 1]
            group_mean = group_mean.expand(batch_size // group_size, group_size).reshape(batch_size, 1)  # [B, 1]
            penalty = (group_mean * float(step_penalty_base)) * (
                finished_step_t - step_baseline
            )
            costs_t = costs_t + penalty

        rewards = -costs_t
        # rewards.min over agents == -max(costs)
        return rewards.min(dim=-1, keepdim=True).values

    def normalize_advantages(
        self,
        advs: np.ndarray | Tensor,
        finished_step: Optional[Tensor],
    ) -> np.ndarray | Tensor:
        """Normalize advantages within augmentation groups.

        Groups samples by augmentation factor and normalizes advantages within
        each group. Applies step-based reward adjustments when finished_step
        is provided. The normalization mode is configurable via advantage_norm_mode:
        - center: (x - mean) - centering only
        - zscore: (x - mean) / (std + epsilon) - z-score normalization (default)
        - relative: (x - mean) / (|mean| + epsilon) - relative scaling

        WHY: Normalization within augmentation groups stabilizes training by:
        1. Ensuring symmetric augmentations have zero-mean advantages
        2. Preventing large gradient variations from augmented vs original samples
        3. Making the policy gradient update invariant to augmentation shifts

        Args:
            advs: Raw advantages [batch_size, 1]
            finished_step: Number of steps per episode [batch_size, 1]

        Returns:
            Normalized advantages with same shape as input
        """
        if torch.is_tensor(advs):
            return self._normalize_advantages_torch(advs, finished_step)

        group_size = self.config.augment_factor * self.config.repeat_times
        advs_group = advs.reshape(advs.shape[0] // group_size, group_size, -1)

        if finished_step is not None:
            finished_step_np = self._reshape_step_data(
                finished_step, advs.shape[0], group_size
            )
            step_reward = self._compute_step_rewards(advs_group, finished_step_np)
            advs_group = advs_group + step_reward

        return self._normalize_advantages(advs_group)

    def _normalize_advantages_torch(
        self, advs: Tensor, finished_step: Optional[Tensor]
    ) -> Tensor:
        """Torch implementation of advantage normalization (keeps computation on device)."""
        group_size = int(self.config.augment_factor * self.config.repeat_times)
        batch_size = int(advs.size(0))
        if group_size <= 0:
            raise ValueError(f"Invalid group_size={group_size}")
        if batch_size % group_size != 0:
            raise ValueError(
                f"Batch size {batch_size} must be divisible by group_size {group_size} "
                f"(augment_factor={self.config.augment_factor}, repeat_times={self.config.repeat_times})."
            )

        advs_t = advs.to(dtype=torch.float32)
        advs_group = advs_t.view(batch_size // group_size, group_size, -1)

        if finished_step is not None:
            finished_step_t = finished_step.to(device=advs.device, dtype=torch.float32)
            if finished_step_t.dim() == 1:
                finished_step_t = finished_step_t.unsqueeze(-1)
            finished_step_group = finished_step_t.view(
                batch_size // group_size, group_size, -1
            )
            step_reward = self._compute_step_rewards_torch(advs_group, finished_step_group)
            advs_group = advs_group + step_reward

        advs_norm = self._normalize_advantages_group_torch(advs_group)
        return advs_norm.view(batch_size, -1)

    def normalize_step_advantages(
        self, finished_step: Tensor | np.ndarray
    ) -> Tensor | np.ndarray:
        """Compute step advantages via group-wise zscore on step rewards.

        Step reward uses negative step count (fewer steps => higher reward).
        Normalization is always zscore within each augmentation group.
        """
        if torch.is_tensor(finished_step):
            return self._normalize_step_advantages_torch(finished_step)
        return self._normalize_step_advantages_numpy(finished_step)

    def combine_cost_and_step_advantages(
        self,
        cost_adv: Tensor | np.ndarray,
        finished_step: Optional[Tensor | np.ndarray],
    ) -> Tensor | np.ndarray:
        """Combine cost advantage with weighted step advantage.

        total_adv = cost_adv + step_advantage_weight * step_adv
        where step_adv is group-wise zscore of (-finished_step).
        """
        weight = float(getattr(self.config, "step_advantage_weight", self.step_advantage_weight))
        if finished_step is None or weight == 0.0:
            return cost_adv

        step_adv = self.normalize_step_advantages(finished_step)
        if torch.is_tensor(cost_adv):
            if not torch.is_tensor(step_adv):
                step_adv = torch.as_tensor(step_adv, device=cost_adv.device, dtype=cost_adv.dtype)
            else:
                step_adv = step_adv.to(device=cost_adv.device, dtype=cost_adv.dtype)
            return cost_adv + weight * step_adv

        # numpy path
        if torch.is_tensor(step_adv):
            step_adv = step_adv.detach().cpu().numpy()
        step_adv = np.asarray(step_adv, dtype=np.asarray(cost_adv).dtype)
        return cost_adv + weight * step_adv

    def _normalize_step_advantages_torch(self, finished_step: Tensor) -> Tensor:
        """Torch path for step-advantage zscore within groups."""
        group_size = int(self.config.augment_factor * self.config.repeat_times)
        if group_size <= 0:
            raise ValueError(f"Invalid group_size={group_size}")

        steps = finished_step.to(dtype=torch.float32, device=self.device)
        if steps.dim() == 1:
            steps = steps.unsqueeze(-1)
        elif steps.dim() >= 2:
            steps = steps.view(steps.size(0), -1)[:, :1]

        batch_size = int(steps.size(0))
        if batch_size % group_size != 0:
            raise ValueError(
                f"Batch size {batch_size} must be divisible by group_size {group_size} "
                f"(augment_factor={self.config.augment_factor}, repeat_times={self.config.repeat_times})."
            )

        step_reward = -steps
        step_group = step_reward.view(batch_size // group_size, group_size, 1)
        mean = step_group.mean(dim=1, keepdim=True)
        std = step_group.std(dim=1, keepdim=True, unbiased=False)
        step_adv_group = (step_group - mean) / (std + 1e-8)
        return step_adv_group.view(batch_size, 1)

    def _normalize_step_advantages_numpy(self, finished_step: np.ndarray) -> np.ndarray:
        """NumPy path for step-advantage zscore within groups."""
        group_size = int(self.config.augment_factor * self.config.repeat_times)
        if group_size <= 0:
            raise ValueError(f"Invalid group_size={group_size}")

        steps = np.asarray(finished_step, dtype=np.float32)
        steps = steps.reshape(steps.shape[0], -1)[:, :1]
        batch_size = int(steps.shape[0])
        if batch_size % group_size != 0:
            raise ValueError(
                f"Batch size {batch_size} must be divisible by group_size {group_size} "
                f"(augment_factor={self.config.augment_factor}, repeat_times={self.config.repeat_times})."
            )

        step_reward = -steps
        step_group = step_reward.reshape(batch_size // group_size, group_size, 1)
        mean = step_group.mean(axis=1, keepdims=True)
        std = step_group.std(axis=1, keepdims=True)
        step_adv_group = (step_group - mean) / (std + 1e-8)
        return step_adv_group.reshape(batch_size, 1)

    def _compute_step_rewards_torch(self, advs_group: Tensor, finished_step: Tensor) -> Tensor:
        """Torch version of step-based reward adjustment."""
        if advs_group.size(-1) != 1:
            raise ValueError(
                f"Expected advs_group last dim == 1, got {advs_group.size(-1)}"
            )

        values = advs_group.squeeze(-1)  # [G, group_size]
        min_diff = self._compute_pairwise_min_diff_torch(values)  # [G]
        min_diff_reshaped = min_diff.view(-1, 1, 1)

        mean_finished_step = finished_step.mean(dim=1, keepdim=True)
        min_finished_step = finished_step.amin(dim=1, keepdim=True)
        max_finished_step = finished_step.amax(dim=1, keepdim=True)

        finished_step_reward = (mean_finished_step - finished_step) / (
            max_finished_step - min_finished_step + 1e-8
        )

        return finished_step_reward * min_diff_reshaped

    def _compute_pairwise_min_diff_torch(self, values: Tensor) -> Tensor:
        """Torch version of minimum non-zero pairwise difference."""
        G, group_size = values.shape
        diffs = values.unsqueeze(2) - values.unsqueeze(1)  # [G, S, S]
        abs_diffs = diffs.abs()

        diag = torch.eye(group_size, device=values.device, dtype=torch.bool).unsqueeze(0)
        is_zero = torch.isclose(abs_diffs, torch.zeros((), device=values.device, dtype=abs_diffs.dtype))

        masked = abs_diffs.masked_fill(diag | is_zero, float("inf"))
        min_diff = masked.amin(dim=(-2, -1))
        return torch.where(
            torch.isinf(min_diff),
            torch.full_like(min_diff, 1e-5, dtype=torch.float32),
            min_diff.to(torch.float32),
        )

    def _normalize_advantages_group_torch(self, advs_group: Tensor) -> Tensor:
        """Torch version of group normalization matching numpy behavior."""
        # advs_group: [G, group_size, features]
        dims = tuple(range(1, advs_group.dim()))
        mean = advs_group.mean(dim=dims, keepdim=True)
        centered = advs_group - mean

        if self.advantage_norm_mode == "center":
            advs_norm = centered
        elif self.advantage_norm_mode == "zscore":
            std = advs_group.std(dim=dims, keepdim=True, unbiased=False)
            if self.advantage_zscore_std_floor > 0:
                std = std.clamp(min=self.advantage_zscore_std_floor)
            advs_norm = centered / (std + 1e-8)
        elif self.advantage_norm_mode == "relative":
            advs_norm = centered / (mean.abs() + 1e-8)
        else:
            raise ValueError(
                f"Unknown advantage_norm_mode: {self.advantage_norm_mode}. "
                f"Must be one of: center, zscore, relative"
            )

        if self.advantage_scale != 1.0:
            advs_norm = advs_norm * self.advantage_scale
        if self.advantage_clip_abs > 0:
            advs_norm = advs_norm.clamp(min=-self.advantage_clip_abs, max=self.advantage_clip_abs)
        return advs_norm

    def _reshape_step_data(
        self, finished_step: Tensor, batch_size: int, group_size: int
    ) -> np.ndarray:
        """Reshape finished_step tensor to match grouped advantages.

        Args:
            finished_step: Finished step tensor [batch_size, 1]
            batch_size: Total batch size
            group_size: Size of each augmentation group

        Returns:
            Reshaped finished_step as numpy array [num_groups, group_size, 1]
        """
        if isinstance(finished_step, torch.Tensor):
            finished_step = finished_step.cpu().numpy()
        return finished_step.reshape(batch_size // group_size, group_size, -1)

    def _compute_step_rewards(
        self, advs_group: np.ndarray, finished_step: np.ndarray
    ) -> np.ndarray:
        """Compute reward adjustments based on finished steps.

        Agents that finish faster receive higher rewards. The adjustment is
        scaled by the minimum advantage difference within each group.

        Args:
            advs_group: Grouped advantages [num_groups, group_size, 1]
            finished_step: Finished steps [num_groups, group_size, 1]

        Returns:
            Reward adjustment array same shape as advs_group
        """
        # Compute minimum non-zero advantage difference within groups
        advs_group_sqz = np.squeeze(advs_group, axis=-1)
        min_diff = self._compute_pairwise_min_diff(advs_group_sqz)
        min_diff_reshaped = min_diff.reshape(-1, 1, 1)

        # Normalize finished steps to [-1, 1] range (faster = higher reward)
        mean_finished_step = np.mean(finished_step, axis=1, keepdims=True)
        min_finished_step = np.min(finished_step, axis=1, keepdims=True)
        max_finished_step = np.max(finished_step, axis=1, keepdims=True)

        finished_step_reward = (mean_finished_step - finished_step) / (
            max_finished_step - min_finished_step + 1e-8
        )

        return finished_step_reward * min_diff_reshaped

    def _compute_pairwise_min_diff(self, values: np.ndarray) -> np.ndarray:
        """Compute minimum non-zero pairwise difference within each group.

        For each group, finds the smallest absolute difference between any
        two distinct elements. This is used to scale step-based rewards.

        Args:
            values: Array [num_groups, group_size]

        Returns:
            Minimum non-zero difference for each group [num_groups]
        """
        # Compute all pairwise differences
        diffs = np.expand_dims(values, axis=2) - np.expand_dims(values, axis=1)
        abs_diffs = np.abs(diffs)

        # Mask diagonal and zero differences
        inf_mask = np.eye(values.shape[1])[np.newaxis, :, :]
        masked_diffs = abs_diffs + np.where(
            (np.isclose(inf_mask, 1) | (np.isclose(abs_diffs, 0))), np.inf, 0
        )

        # Find minimum difference, replace inf with small epsilon
        min_diff = np.min(masked_diffs, axis=(-2, -1))
        return np.where(min_diff == np.inf, 1e-5, min_diff)

    def _normalize_advantages(self, advs_group: np.ndarray) -> np.ndarray:
        """Normalize advantages within each group.

        Supports three normalization modes (configured via advantage_norm_mode):
        - center: (x - mean) - centering only
        - zscore: (x - mean) / (std + epsilon) - z-score normalization (default)
        - relative: (x - mean) / (|mean| + epsilon) - relative scaling

        Args:
            advs_group: Grouped advantages [num_groups, group_size, features]

        Returns:
            Normalized advantages reshaped to [batch_size, features]
        """
        norm_shape = tuple(range(1, len(advs_group.shape)))
        mean = advs_group.mean(axis=norm_shape, keepdims=True)
        centered = advs_group - mean

        if self.advantage_norm_mode == "center":
            advs_norm = centered
        elif self.advantage_norm_mode == "zscore":
            std = advs_group.std(axis=norm_shape, keepdims=True)
            if self.advantage_zscore_std_floor > 0:
                std = np.maximum(std, self.advantage_zscore_std_floor)
            advs_norm = centered / (std + 1e-8)
        elif self.advantage_norm_mode == "relative":
            advs_norm = centered / (np.abs(mean) + 1e-8)
        else:
            raise ValueError(
                f"Unknown advantage_norm_mode: {self.advantage_norm_mode}. "
                f"Must be one of: center, zscore, relative"
            )

        if self.advantage_scale != 1.0:
            advs_norm = advs_norm * self.advantage_scale
        if self.advantage_clip_abs > 0:
            advs_norm = np.clip(advs_norm, -self.advantage_clip_abs, self.advantage_clip_abs)
        return advs_norm.reshape(-1, advs_group.shape[-1])
