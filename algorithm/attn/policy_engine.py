"""Policy Engine for StopFlat model.

This module contains the PolicyEngine class which handles action prediction,
exploitation, and probability computations for the MTSP agent.

Key responsibilities:
- Action sampling with gradients (for training)
- Action selection without gradients (for evaluation)
- Log probability and entropy computation
- Importance sampling correction for resampled agents
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from configs.train_config import TrainConfig


_OPTIONAL_EXTRA_INFO_KEYS = (
    "move_logp",
    "move_entropy",
    "active_agent_mask",
)


def _enabled_with_nonzero_coef(
    config: TrainConfig,
    *,
    use_attr: str,
    coef_attr: str,
    default_use: bool,
) -> bool:
    return bool(getattr(config, use_attr, default_use)) and float(
        getattr(config, coef_attr, 0.0)
    ) != 0.0


def _copy_non_none_keys(
    target: dict[str, Any],
    source: dict[str, Any],
    keys: tuple[str, ...],
) -> None:
    for key in keys:
        value = source.get(key)
        if value is not None:
            target[key] = value


def _normalize_info_dict(info: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {} if info is None else info


class PolicyEngine:
    """Handles policy computation and action selection for MTSP agent.

    The PolicyEngine is responsible for:
    - Sampling actions during training (with gradients)
    - Selecting actions during evaluation (without gradients)
    - Computing action probabilities, entropy, and log probabilities
    - Applying importance sampling corrections for resampled agents

    Args:
        model: The neural network model (StopFlatModel)
        config: Training configuration
        device: Torch device for computations
    """

    def __init__(self, model: torch.nn.Module, config: TrainConfig, device: torch.device):
        self.model = model
        self.config = config
        self.device = device
    def _compute_probability_gates(
        self, resampled_agent_mask: Optional[Tensor]
    ) -> tuple[bool, bool, bool]:
        """Compute probability-related execution gates for current step."""
        has_resampled_mask = resampled_agent_mask is not None and torch.is_tensor(
            resampled_agent_mask
        )

        # Entropy requires full action probabilities.
        need_entropy = _enabled_with_nonzero_coef(
            self.config,
            use_attr="use_entropy_loss",
            coef_attr="entropy_coef",
            default_use=True,
        )

        has_resampled_agents = bool(resampled_agent_mask.any().item()) if has_resampled_mask else False
        need_importance = has_resampled_agents
        return need_entropy, need_importance, has_resampled_agents

    def predict(
        self,
        states: Tensor,
        masks: Tensor,
        info: Optional[dict] = None,
        agent_mask: Optional[Tensor] = None,
        to_numpy: bool = True,
    ) -> Tuple[Any, Tensor, Any, Tensor]:
        """Sample actions with gradients for training.

        Args:
            states: State tensor [B, A, state_dim]
            masks: Mask tensor [B, A, num_cities+1]
            info: Additional info dict
            agent_mask: Optional agent validity mask (TODO: heterogeneous)
            to_numpy: Whether to convert actions to numpy

        Returns:
            Tuple of (actions, act_logp, acts_no_conflict, entropy)
        """
        if not self.model.training:
            self.model.train()
        acts, act_logp, acts_ncf, ent = (
            self._get_action_log_prob(states, masks, action_mode="sample", info=info, eval=False)
        )
        actions_out = self._format_action(acts, to_numpy)
        acts_ncf_out = self._format_action(acts_ncf, to_numpy)
        return actions_out, act_logp, acts_ncf_out, ent

    def exploit(
        self,
        states: Tensor,
        masks: Tensor,
        action_mode: str = "greedy",
        info: Optional[dict] = None,
        agent_mask: Optional[Tensor] = None,
        to_numpy: bool = True,
    ) -> Tuple[Any, Any]:
        """Select actions without gradients for evaluation.

        Args:
            states: State tensor [B, A, state_dim]
            masks: Mask tensor [B, A, num_cities+1]
            action_mode: Action selection mode ("greedy" or "sample")
            info: Additional info dict
            agent_mask: Optional agent validity mask (TODO: heterogeneous)
            to_numpy: Whether to convert actions to numpy

        Returns:
            Tuple of (actions, acts_no_conflict)
        """
        if self.model.training:
            self.model.eval()
        acts, acts_ncf, _ = self._get_action_log_prob(
            states, masks, action_mode=action_mode, info=info, eval=True
        )
        return self._format_action(acts, to_numpy), self._format_action(acts_ncf, to_numpy)

    def _get_action_log_prob(
        self,
        states: Tensor,
        masks: Tensor,
        action_mode: str = "greedy",
        info: Optional[dict] = None,
        eval: bool = False,
    ) -> Tuple:
        """Get actions and log probabilities from model.

        Core policy computation method.
        """
        info = _normalize_info_dict(info)
        info.setdefault("action_mode", action_mode)

        out = self.model(states, masks, info, eval=eval)
        if len(out) != 4:
            raise RuntimeError(f"Unexpected model output size: {len(out)}")

        actions_logits, acts, acts_ncf, extra = out

        if extra is None:
            extra = {}
        if not isinstance(extra, dict):
            raise RuntimeError("StopFlatModel extra must be a dict")

        if eval:
            return acts, acts_ncf, None

        # Sanitize logits first (avoids NaNs/Infs propagating into softmax/log_softmax)
        actions_logits = self._sanitize_logits(actions_logits)

        resampled_agent_mask = extra.get("resampled_agent_mask", None)
        need_entropy, need_importance, has_resampled_agents = self._compute_probability_gates(
            resampled_agent_mask
        )

        log_probs, probs = self._compute_log_probs(actions_logits, need_probs=need_entropy)

        # NOTE: We intentionally do NOT propagate raw move logits into `info` by default.
        # They are not used by the loss and keeping them around during rollout can retain
        # extra graph references and slow training / increase memory.

        self._update_info_from_extra(info, extra)

        act_logp = self._compute_action_log_prob(log_probs, acts)

        entropy = act_logp.new_zeros(act_logp.shape)
        if need_entropy:
            if probs is None:
                raise RuntimeError("need_entropy=True requires probs, but probs is None")
            entropy = self._compute_entropy(probs, log_probs)

        if need_importance:
            p_stay = self._extract_stay_prob_from_log_probs(log_probs, resampled_agent_mask, info)
            act_logp = self._apply_importance_correction(
                act_logp,
                p_stay,
                resampled_agent_mask,
                has_resampled_agents=has_resampled_agents,
            )

        return acts, act_logp, acts_ncf, entropy

    def _update_info_from_extra(self, info: dict, extra: dict) -> None:
        """Copy optional model extra fields into info when present."""
        _copy_non_none_keys(info, extra, _OPTIONAL_EXTRA_INFO_KEYS)

    def _sanitize_logits(self, logits: Tensor) -> Tensor:
        """Sanitize action logits by replacing NaN/Inf values.

        Args:
            logits: Raw action logits from model

        Returns:
            Sanitized logits with NaN/Inf replaced by large negative values
        """
        is_fp16 = logits.dtype == torch.float16
        neg_large = -1e4 if is_fp16 else -1e9
        # IMPORTANT:
        # For fp16, using posinf=1e9 overflows back to +inf and can create NaNs in log_softmax.
        # Keep the replacement finite and representable in fp16.
        pos_large = 1e4 if is_fp16 else 1e9
        return torch.nan_to_num(logits, nan=neg_large, neginf=neg_large, posinf=pos_large)

    def _compute_log_probs(self, logits: Tensor, need_probs: bool = True) -> Tuple[Tensor, Optional[Tensor]]:
        """Compute log probabilities and probabilities from logits.

        Args:
            logits: Sanitized action logits
            need_probs: Whether to also compute probs (exp(log_probs))

        Returns:
            Tuple of (log_probs, probs) where probs may be None
        """
        # NOTE:
        # - Keep log_probs mathematically correct (no global clamp), so that
        #   `probs = exp(log_probs)` remains normalized.
        # - If clipping is desired for stability, clamp only the *selected* act_logp
        #   (see `_compute_action_log_prob`), which preserves legacy training behavior
        #   without biasing entropy/conflict computations.
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp() if need_probs else None
        return log_probs, probs

    def _extract_stay_prob_from_log_probs(
        self, log_probs: Tensor, resampled_agent_mask: Optional[Tensor], info: dict
    ) -> Tensor:
        """Extract and record stay probability from action log-probabilities.

        Args:
            log_probs: Action log probabilities
            resampled_agent_mask: Optional mask for resampled agents when that path is used
            info: Info dict to update with stay_prob and resampled_agent_mask

        Returns:
            Stay probability tensor
        """
        stay_idx = log_probs.size(-1) - 1 if self.model.config.include_stay_up_embed else 0
        p_stay = log_probs[..., stay_idx].exp()
        info["stay_prob"] = p_stay
        # Only record the mask when the caller provides one.
        if resampled_agent_mask is not None:
            info["resampled_agent_mask"] = resampled_agent_mask
        return p_stay

    def _compute_entropy(self, probs: Tensor, log_probs: Tensor) -> Tensor:
        """Compute entropy of action distribution.

        The entropy is computed as -sum(p * log(p)), with guards against
        numerical underflow that can create zeros in exp(log_probs).

        Args:
            probs: Action probabilities
            log_probs: Log probabilities

        Returns:
            Entropy tensor with NaN/Inf replaced by zeros
        """
        # log_probs comes from log_softmax, so probs are typically strictly positive.
        # We keep nan_to_num below as a guard for extreme underflow (0 * -inf).
        entropy = -(probs * log_probs).sum(dim=-1)
        return torch.nan_to_num(entropy, nan=0.0, posinf=0.0, neginf=0.0)

    def _compute_action_log_prob(self, log_probs: Tensor, actions: Tensor) -> Tensor:
        """Compute log probability of selected actions.

        Args:
            log_probs: Log probabilities [B, A, num_actions]
            actions: Selected actions [B, A]

        Returns:
            Log probability of selected actions, sanitized
        """
        act_logp = torch.gather(log_probs, -1, actions.unsqueeze(-1)).squeeze(-1)
        # Legacy stability guard:
        # clamp only the selected action logp, not the whole distribution (keeps probs normalized).
        act_logp = act_logp.clamp(min=-20.0, max=0.0)
        return torch.nan_to_num(act_logp, nan=0.0, neginf=0.0, posinf=0.0)

    def _apply_importance_correction(
        self,
        act_logp: Tensor,
        p_stay: Tensor,
        resampled_agent_mask: Optional[Tensor],
        *,
        has_resampled_agents: bool = True,
    ) -> Tensor:
        """Apply importance sampling correction for resampled agents.

        IMPORTANCE SAMPLING EXPLANATION:
        When an agent is resampled (re-rolls its action), the probability distribution
        changes from the original policy. To get unbiased gradient estimates, we need
        to account for this sampling ratio.

        Mathematically:
        - Original action was sampled from: π(a|s)
        - Resampled action came from: π'(a|s) where π' differs in stay probability
        - Importance weight: w = π(a|s) / π'(a|s)
        - Log correction: log(w) = log(π) - log(π')

        For stay action resampling, the correction simplifies to logit(p_stay):
        - The resampled agent effectively "rejected" its first action
        - The correction accounts for the probability of this rejection
        - logit(p) = log(p / (1-p)) is the log-odds of staying

        Args:
            act_logp: Action log probabilities [B, A, T]
            p_stay: Stay probabilities [B, A]
            resampled_agent_mask: Boolean mask of which agents were resampled [B, A]

        Returns:
            Corrected action log probabilities with importance sampling adjustment
        """
        # Skip if no agents were resampled
        if resampled_agent_mask is None or not has_resampled_agents:
            return act_logp

        # Importance sampling correction: log(p_stay / (1 - p_stay)) = logit(p_stay)
        # This corrects for the bias introduced by resampling agents
        # Use more aggressive clamping to prevent gradient explosion at boundaries
        # Gradient: d/dp of -log1p(-p) = 1 / (1 - p)
        # When p approaches 1, clamp to 1e-4 keeps gradient at ~1e4 instead of 1e6
        p_stay = p_stay.clamp(min=1e-6, max=1 - 1e-6)
        correction = (- torch.log1p(-p_stay))
        # Sanitize: Replace NaN/inf with 0 to prevent gradient explosions
        correction = torch.nan_to_num(correction, nan=0.0, posinf=0.0, neginf=0.0)

        # Apply correction only to resampled agents with finite values
        # This ensures non-resampled agents are unchanged
        idx = resampled_agent_mask & torch.isfinite(correction) & torch.isfinite(act_logp)
        return torch.where(idx, act_logp + correction, act_logp)

    def _format_action(self, action: Optional[Tensor], to_numpy: bool) -> Any:
        """Format action output."""
        if action is None:
            return None
        action = action.detach()
        return action.cpu().numpy() if to_numpy else action
