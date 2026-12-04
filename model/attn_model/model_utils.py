import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

Tensor = torch.Tensor


def safe_multinomial_from_logits(logits: Tensor, *, fallback_idx: int) -> Tensor:
    """Sample indices from logits robustly (handles fully-masked / NaN rows).

    torch.multinomial expects a finite, non-negative "probability" tensor. When a
    row in `logits` is fully masked (e.g., all -inf), `softmax` can produce NaNs,
    which crashes multinomial. This helper repairs such rows by assigning all
    mass to a deterministic fallback index.

    Args:
        logits: [..., K] unnormalized scores (may contain -inf / NaN)
        fallback_idx: int index in [0, K) used when a row is invalid

    Returns:
        indices: [...] sampled indices
    """
    if logits.dim() < 1:
        raise ValueError(f"Expected logits with at least 1 dim, got {tuple(logits.shape)}")
    k = int(logits.size(-1))
    if not (0 <= int(fallback_idx) < k):
        raise ValueError(f"fallback_idx={fallback_idx} out of range for K={k}")

    flat_logits = logits.reshape(-1, k)
    probs = torch.softmax(flat_logits, dim=-1)

    row_sums = probs.sum(dim=-1, keepdim=True)
    bad_rows = ((row_sums <= 0) | (~torch.isfinite(row_sums))).squeeze(-1)
    bad_rows_2d = bad_rows.unsqueeze(-1)
    probs = probs.masked_fill(bad_rows_2d, 0.0)
    fallback_col = probs[..., int(fallback_idx)]
    probs[..., int(fallback_idx)] = torch.where(
        bad_rows,
        torch.ones_like(fallback_col),
        fallback_col,
    )

    idx = torch.multinomial(probs, num_samples=1)
    return idx.reshape(*logits.shape[:-1])


@dataclass
class TensorContext:
    cache: Dict[str, Tensor] = field(default_factory=dict)
    _batch_idx_cache: Dict[tuple, Tensor] = field(default_factory=dict, repr=False)

    def set(self, key: str, value: Any) -> Any:
        self.cache[key] = value
        return value

    def get(self, key: str, default: Any = None) -> Any:
        return self.cache.get(key, default)

    def require(self, key: str) -> Any:
        if key not in self.cache:
            raise KeyError(f"Missing key '{key}'. Available keys: {list(self.cache.keys())}")
        return self.cache[key]

    def clear(self) -> None:
        self.cache.clear()
        self._batch_idx_cache.clear()

    def _get_batch_idx(self, batch_size: int, device: torch.device) -> Tensor:
        """Reuse batch indices while rollout batch size stays fixed."""
        key = (batch_size, str(device))
        if key not in self._batch_idx_cache:
            self._batch_idx_cache[key] = torch.arange(batch_size, device=device).unsqueeze(1)
        return self._batch_idx_cache[key]

    def _safe_set(self, info: dict, key: str) -> Any:
        """Set value from info dict if present."""
        if key in info:
            self.set(key, info[key])
            return info[key]
        return None

    def step_update(self, agent_state, agent_city_mask, info) -> None:
        """Update shared_context with runtime data for current step.

        Called each forward pass to transfer runtime info dict to shared_context.
        After this call, all modules should retrieve data from shared_context, not info.
        """
        if info is None:
            info = {}
        if "mode" in info:
            raise ValueError(
                "Legacy key 'mode' is not supported. Use info['action_mode'] "
                "('greedy'/'sample')."
            )
        info.pop("traj", None)

        self._safe_set(info, "action_mode")
        self._safe_set(info, "use_conflict_model")
        self._safe_set(info, "batch_mask")
        self._safe_set(info, "agent_mask")
        self.set("agent_city_mask", agent_city_mask)
        pos_idx, agent_state = agent_state[..., 0].long(), agent_state[..., 1:]
        self.set("agent_state", agent_state)

        device = agent_state.device
        batch_size = agent_state.size(0)
        batch_idx = self._get_batch_idx(batch_size, device)

        city_embed = self.require("city_embed")
        cur_pos_embed = city_embed[batch_idx, pos_idx]
        self.set("cur_pos_embed", cur_pos_embed)
        self.set("cur_pos_idx", pos_idx)

        city_mask = info.get("city_mask")
        if city_mask is not None:
            if city_mask.dim() == 3 and city_mask.size(1) == 1:
                city_mask = city_mask.squeeze(1)
        self.set("city_mask", city_mask)

        batch_mask = self.get("batch_mask", None)
        self._apply_batch_mask(batch_mask)

    def _apply_batch_mask(self, batch_mask):
        """Populate `*_step` views, applying `batch_mask` when present."""
        indexed_keys = [
            "agent_state", "identity_embed", "action_embed",
            "agent_city_mask", "city_mask", "cur_pos_embed", "cur_pos_idx", "graph_embed"
        ]
        direct_keys = []

        active_idx = None
        if (
            batch_mask is not None
            and torch.is_tensor(batch_mask)
            and batch_mask.dtype == torch.bool
            and batch_mask.dim() == 1
        ):
            active_idx = batch_mask.nonzero(as_tuple=False).squeeze(-1)

        for key in indexed_keys:
            step_key = f"{key}_step"
            base_value = self.require(key)
            if base_value is None:
                self.set(step_key, None)
                continue
            if active_idx is not None:
                self.set(step_key, base_value.index_select(0, active_idx))
            elif batch_mask is not None:
                self.set(step_key, base_value[batch_mask])
            else:
                self.set(step_key, base_value)

        for key in direct_keys:
            self.set(f"{key}_step", self.require(key))

        agent_mask = self.get("agent_mask")
        if agent_mask is not None and active_idx is not None:
            self.set("agent_mask_step", agent_mask.index_select(0, active_idx))
        elif agent_mask is not None and batch_mask is not None:
            self.set("agent_mask_step", agent_mask[batch_mask])
        else:
            self.set("agent_mask_step", agent_mask)

        action_k = self.get("action_k")
        if action_k is not None and active_idx is not None:
            self.set("action_k_step", action_k.index_select(0, active_idx))
        elif action_k is not None and batch_mask is not None:
            self.set("action_k_step", action_k[batch_mask])
        else:
            self.set("action_k_step", action_k)

    def _update_graph_embed(self):
        city_mask = self.get("city_mask", None)
        batch_mask = self.get("batch_mask", None)
        city_embed = self.require("city_embed")
        if city_embed is None:
            raise RuntimeError(
                "City embeddings must be computed before updating mean"
            )

        if batch_mask is not None:
            city_embed = city_embed[batch_mask]
            if city_mask is not None:
                city_mask = city_mask[batch_mask]

        if city_mask is None:
            self.set("graph_embed", city_embed.mean(dim=1, keepdim=True))
            return
        valid_mask = ~city_mask
        if self.require("include_stay_up_embed"):
            # When stay uses a dedicated token, keep the depot in the graph summary.
            valid_mask[:, 0] = True

        valid_counts = valid_mask.sum(dim=1, keepdim=True).clamp(min=1)
        masked_embed = city_embed * valid_mask.unsqueeze(-1).float()
        city_mean = masked_embed.sum(dim=1, keepdim=True) / valid_counts.unsqueeze(-1)
        self.set("graph_embed", city_mean)



class SingleHeadAttention(nn.Module):
    """Single-head attention for computing scores."""

    def __init__(
        self,
        d_model: int,
        tanh_clip: float = 10.0,
    ):
        super(SingleHeadAttention, self).__init__()
        self.d_model = d_model
        self.tanh_clip = tanh_clip
        self.norm_factor = math.sqrt(d_model) ** -1

        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_q = nn.Linear(d_model, d_model, bias=False)

        self._cached_k = None
        self._cached_q = None

    def precompute_k(self, k_embed: torch.Tensor) -> torch.Tensor:
        """Precompute projected keys for static k_embed.

        Returns:
            k: [B, d_model, N]
        """
        return self.W_k(k_embed).transpose(-2, -1).contiguous()

    def forward(
        self,
        q_embed: torch.Tensor,
        k_embed: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Returns:
            logits: attention scores [B, H, N]
        """
        self._cached_q = q = self.W_q(q_embed)

        if k_embed is None:
            if self._cached_k is None:
                raise ValueError("k_embed is None and no cached keys are available")
            k = self._cached_k
        else:
            self._cached_k = k = self.precompute_k(k_embed)

        logits = torch.bmm(q, k) * self.norm_factor

        if self.tanh_clip > 0:
            logits = torch.tanh(logits) * self.tanh_clip

        if mask is not None:
            logits = self._apply_mask(logits, mask)

        return logits

    def forward_precomputed_k(
        self,
        q_embed: torch.Tensor,
        k_pre: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass using precomputed projected keys."""
        self._cached_q = q = self.W_q(q_embed)
        self._cached_k = k_pre

        logits = torch.bmm(q, k_pre) * self.norm_factor

        if self.tanh_clip > 0:
            logits = torch.tanh(logits) * self.tanh_clip

        if mask is not None:
            logits = self._apply_mask(logits, mask)

        return logits

    def _apply_mask(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.dtype == torch.bool:
            return logits.masked_fill(mask, float('-inf'))
        elif mask.dtype in (torch.float32, torch.float16, torch.bfloat16):
            mask_safe = torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)
            zero_mask = mask_safe < 1e-6
            logits = logits + mask_safe - mask_safe.detach()
            return logits.masked_fill(zero_mask, float('-inf'))
        else:
            raise ValueError(f"Unsupported mask dtype: {mask.dtype}")


class ConflictDeal:
    """Resolves conflicts based on attention compatibility scores."""
    @torch.no_grad()
    def __call__(
        self,
        agent_embed: torch.Tensor,
        city_embed: torch.Tensor,
        acts: torch.Tensor,
    ) -> torch.Tensor:
        B, A, E = agent_embed.shape
        C = city_embed.shape[1]

        flat_city = city_embed.reshape(-1, E)
        flat_idx = (torch.arange(B, device=acts.device) * C).unsqueeze(1) + acts
        query = flat_city[flat_idx.view(-1)].reshape(B, A, E)

        scores = torch.bmm(query, agent_embed.transpose(1, 2))

        acts_col = acts.unsqueeze(2)
        acts_row = acts.unsqueeze(1)
        mask = acts_col != acts_row
        mask |= acts_col == 0
        mask.diagonal(dim1=1, dim2=2).fill_(False)

        scores.masked_fill_(mask, float("-inf"))
        return scores


def resolve_action_mode(info: Optional[dict], eval_flag: bool = False) -> tuple[str, dict]:
    """Resolve action mode from info/eval flags.

    Args:
        info: Info dict that may contain "action_mode"
        eval_flag: Whether this is evaluation mode

    Returns:
        action_mode: "greedy" or "sample"
        info: updated info dict with action_mode
    """
    if info is None:
        info = {}

    if "mode" in info:
        raise ValueError(
            "Legacy key 'mode' is not supported. Use info['action_mode'] "
            "('greedy'/'sample')."
        )
    info.pop("traj", None)

    action_mode = info.get("action_mode")

    if action_mode is None:
        if eval_flag or info.get("eval"):
            action_mode = "greedy"
        else:
            action_mode = "sample"

    if action_mode not in ("greedy", "sample"):
        raise ValueError("Unsupported action_mode.")

    info["action_mode"] = action_mode
    return action_mode, info
