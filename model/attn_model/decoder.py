import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from model.attn_model.model_utils import TensorContext, SingleHeadAttention


class ActionWill(nn.Module):
    """Predict move/stay logits from agent embeddings."""

    def __init__(self, embed_dim: int = 128, hidden_size: int = 128) -> None:
        super().__init__()
        self.action_will = nn.Sequential(
            nn.Linear(embed_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, agent_embed: torch.Tensor) -> torch.Tensor:
        return self.action_will(agent_embed)


def bernoulli_logp_entropy_from_logits(
    *,
    sample: torch.Tensor,
    logits: torch.Tensor,
    need_logp: bool = True,
    need_entropy: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute Bernoulli logp/entropy from logits with stable fp32 math."""
    if not need_logp and not need_entropy:
        return None, None

    x = logits.to(torch.float32)
    s = sample.to(torch.float32)

    logp = entropy = None

    if need_logp:
        logp = s * F.logsigmoid(x) + (1.0 - s) * F.logsigmoid(-x)

    if need_entropy:
        p = torch.sigmoid(x)
        entropy = p * F.softplus(-x) + (1.0 - p) * F.softplus(x)

    return logp, entropy


_NO_RL_FLAGS = {
    "need_move_logp": False,
    "need_move_entropy": False,
}


class FreeRLActionDecoder(nn.Module):
    """Bernoulli-gated action decoder used by `model.py`."""

    def __init__(
        self,
        hidden_dim: int = 256,
        embed_dim: int = 128,
        shared_context: TensorContext | None = None,
    ) -> None:
        super().__init__()
        if shared_context is None:
            raise ValueError("shared_context must be provided")

        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.shared_context = shared_context
        self.include_stay_up_embed = self.shared_context.get("include_stay_up_embed", False)

        # Keep these module names unchanged so strict checkpoint loading still matches
        # historical keys under `decoder.action.*` and `decoder.action_will.*`.
        self.action = SingleHeadAttention(embed_dim, tanh_clip=10)
        self.action_will = ActionWill(embed_dim, hidden_dim)

    def _action_scores(
        self,
        agent_embed: torch.Tensor,
        action_embed: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        """Compute action logits, using precomputed keys when available."""
        action_k = self.shared_context.get("action_k_step")
        if action_k is not None:
            return self.action.forward_precomputed_k(agent_embed, action_k, mask=masks)
        return self.action(agent_embed, action_embed, mask=masks)

    def _pad_mask_to_dim(
        self, masks: torch.Tensor, target_dim: int, n_agents: int
    ) -> torch.Tensor:
        """Pad a bool/float mask to the current action dimension."""
        pad_len = target_dim - masks.size(-1)
        if masks.dtype == torch.bool:
            pad = masks.new_full((masks.size(0), n_agents, pad_len), True)
            stay_default = False
        else:
            pad = masks.new_full((masks.size(0), n_agents, pad_len), 0.0)
            stay_default = 1.0

        masks = torch.cat([masks, pad], dim=-1)
        masks[..., target_dim - 1] = stay_default
        return masks

    def _prepare_stay_mask(
        self, masks: torch.Tensor, action_embed: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        """Align stay masking with the decoder action dimension."""
        if not self.include_stay_up_embed:
            return masks, 0

        n_agents = masks.size(1)
        actual_dim = action_embed.size(1)
        mask_dim = masks.size(-1)

        if mask_dim < actual_dim:
            masks = self._pad_mask_to_dim(masks, actual_dim, n_agents)
        elif mask_dim > actual_dim:
            masks = masks[..., :actual_dim]

        return masks, int(actual_dim - 1)

    def _stay_pos(self, action_dim: int) -> int:
        return action_dim - 1 if self.include_stay_up_embed else 0

    def _city_action_slice(self) -> slice:
        return slice(None, -1) if self.include_stay_up_embed else slice(1, None)

    def _other_available_from_bool(self, masks_bool_unavail: torch.Tensor) -> torch.Tensor:
        return (~masks_bool_unavail[..., self._city_action_slice()]).any(dim=-1)

    def _force_one_active(
        self,
        activate_mask: torch.Tensor,
        scores: torch.Tensor,
        eligible: torch.Tensor,
    ) -> torch.Tensor:
        """Ensure at least one eligible agent is activated per batch."""
        masked_scores = scores.squeeze(1).masked_fill(~eligible, -1.0)
        argmax_idx = masked_scores.argmax(dim=-1, keepdim=True).unsqueeze(1)
        activate_mask.scatter_(-1, argmax_idx, True)
        return activate_mask

    def _get_rl_flags(self) -> dict:
        cfg = self.shared_context.get("config")
        return {
            "need_move_logp": bool(getattr(cfg, "use_move_rl", True)),
            "need_move_entropy": bool(getattr(cfg, "use_move_entropy", True)),
        }

    def _apply_free_eval_mask(
        self,
        masks: torch.Tensor,
        action_will_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Apply FreeRL activation masking during greedy evaluation."""
        if self.include_stay_up_embed:
            activate_mask = action_will_logits > 0
            argmax_idx = (
                action_will_logits.squeeze(1).argmax(dim=-1, keepdim=True).unsqueeze(1)
            )
            activate_mask.scatter_(-1, argmax_idx, True)

            stay_pos = self._stay_pos(masks.size(-1))
            masks[..., stay_pos] |= activate_mask.squeeze(1)
            return masks

        activate_mask = action_will_logits > 0
        other_available = self._other_available_from_bool(masks)
        activate_mask = self._force_one_active(activate_mask, action_will_logits, other_available)

        activate_effective = activate_mask.squeeze(1) & other_available
        stay_pos = self._stay_pos(masks.size(-1))
        masks[..., stay_pos] |= activate_effective
        return masks

    def _sample_bernoulli(self, probs: torch.Tensor) -> torch.Tensor:
        """Sample Bernoulli activations via uniform noise."""
        eps = 1e-6
        p = probs.to(torch.float32).clamp(min=eps, max=1 - eps)
        u = torch.rand_like(p)
        return (u < p).to(dtype=p.dtype)

    def _action_scores_freerl(
        self,
        agent_embed: torch.Tensor,
        action_embed: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        """Recompute keys under batch masking to preserve exact existing behavior."""
        batch_mask = self.shared_context.get("batch_mask")
        if batch_mask is not None:
            return self.action(agent_embed, action_embed, mask=masks)
        return self._action_scores(agent_embed, action_embed, masks)

    def _compute_bernoulli_stats(
        self, sample: torch.Tensor, logits: torch.Tensor, flags: dict
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return bernoulli_logp_entropy_from_logits(
            sample=sample,
            logits=logits,
            need_logp=flags["need_move_logp"],
            need_entropy=flags["need_move_entropy"],
        )

    def _sample_leader(
        self,
        logits: torch.Tensor,
        can_move: torch.Tensor,
        eligible_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Select the forced-active leader by argmax among eligible agents."""
        batch_size, n_agents = logits.shape
        device = logits.device

        leader_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
        if eligible_idx.numel() == 0:
            return leader_idx

        neg_large = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
        leader_logits = logits.to(torch.float32).masked_fill(~can_move, float(neg_large))
        selected = leader_logits.index_select(0, eligible_idx).argmax(dim=-1)
        leader_idx.index_copy_(0, eligible_idx, selected)
        return leader_idx

    def _update_masks_for_activation(
        self,
        masks: torch.Tensor,
        stay_pos: int,
        activate_mask: torch.Tensor,
        can_move: torch.Tensor,
    ) -> None:
        activate_effective = activate_mask & can_move
        masks[..., stay_pos] |= activate_effective

    def _compute_can_move_and_eligible_idx(
        self, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.include_stay_up_embed:
            batch_size, n_agents = masks.shape[:2]
            can_move = masks.new_ones((batch_size, n_agents))
            eligible_idx = torch.arange(batch_size, device=masks.device)
            return can_move, eligible_idx

        can_move = self._other_available_from_bool(masks)
        has_eligible = can_move.any(dim=-1)
        eligible_idx = has_eligible.nonzero(as_tuple=False).squeeze(-1)
        return can_move, eligible_idx

    def forward(
        self,
        agent_embed: torch.Tensor,
        action_embed: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:
        """Return action logits plus FreeRL move-branch metadata."""
        del attn_mask

        masks = self.shared_context.require("agent_city_mask_step")
        action_mode = self.shared_context.get("action_mode", "sample")

        action_will_logits = self.action_will(agent_embed).squeeze(-1)
        move_logits = action_will_logits.unsqueeze(1)
        masks, stay_pos = self._prepare_stay_mask(masks, action_embed)

        if action_mode == "greedy":
            masks = self._apply_free_eval_mask(masks, move_logits)
            action_logits = self._action_scores_freerl(agent_embed, action_embed, masks)
            return action_logits, {"move_logits": move_logits}

        can_move, eligible_idx = self._compute_can_move_and_eligible_idx(masks)
        will_sample = self._sample_bernoulli(torch.sigmoid(action_will_logits))

        need_stats = self.training
        flags = self._get_rl_flags() if need_stats else _NO_RL_FLAGS

        leader_idx = self._sample_leader(action_will_logits, can_move, eligible_idx)

        leader_sel = leader_idx.index_select(0, eligible_idx)
        will_sample[eligible_idx, leader_sel] = 1.0

        bernoulli_logp = bernoulli_entropy = None
        if need_stats:
            bernoulli_logp, bernoulli_entropy = self._compute_bernoulli_stats(
                will_sample, action_will_logits, flags
            )
            if bernoulli_logp is not None:
                bernoulli_logp[eligible_idx, leader_sel] = 0.0
            if bernoulli_entropy is not None:
                bernoulli_entropy[eligible_idx, leader_sel] = 0.0

        activate_mask = will_sample > 0.5
        active_agent_mask = activate_mask & can_move
        self._update_masks_for_activation(masks, stay_pos, activate_mask, can_move)
        action_logits = self._action_scores_freerl(agent_embed, action_embed, masks)

        extra = {
            "move_logits": move_logits,
            "active_agent_mask": active_agent_mask,
        }
        if need_stats:
            extra.update(
                {
                    "move_logp": bernoulli_logp,
                    "move_entropy": bernoulli_entropy,
                }
            )
        return action_logits, extra
