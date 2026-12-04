"""PARCO Conflict Resolution Module.

This module implements the PARCO (PARallel COnflict) priority-based conflict
resolution mechanism as specified in the contract document.

Key features:
- Uses parallel scatter operations (scatter_add, scatter_reduce) for efficiency
- Returns loser_mask instead of directly modifying actions
- Supports tie-breaking by minimum agent id
- Actions with value 0 do not participate in conflict competition
"""

from typing import Optional

import torch
from torch import Tensor

_SUPPORTED_CONFLICT_RESOLUTION_MODES = ("attention", "parco_priority")


def _supported_conflict_resolution_modes() -> tuple[str, str]:
    return _SUPPORTED_CONFLICT_RESOLUTION_MODES


def _supported_conflict_resolution_modes_message() -> str:
    return ", ".join(f"'{mode}'" for mode in _supported_conflict_resolution_modes())


def _validate_agent_mask_shape(agent_mask: Tensor, acts: Tensor) -> None:
    if agent_mask.shape != acts.shape:
        raise ValueError(
            f"agent_mask shape {agent_mask.shape} incompatible with acts shape {acts.shape}"
        )


def parco_priority_loser_mask(
    acts: Tensor,
    actions_logits: Tensor,
    agent_mask: Optional[Tensor] = None,
) -> Tensor:
    """
    PARCO priority-based conflict resolution using parallel scatter operations.

    This function determines which agents lose conflicts when multiple agents
    select the same city. The winner is determined by:
    1. Highest selected probability (from softmax(actions_logits))
    2. Tie-breaker: minimum agent id

    Args:
        acts: Selected actions [B, A] (0-based city indices)
        actions_logits: Action logits [B, A, C] where C is number of cities
        agent_mask: Optional agent validity mask [B, A], True=valid agent

    Returns:
        loser_mask: Boolean mask [B, A], True=agent loses the conflict

    Raises:
        RuntimeError: If torch.scatter_reduce is not available (requires PyTorch >= 1.11)
        ValueError: If input shapes are invalid

    Example:
        >>> acts = torch.tensor([[1, 1, 2]], dtype=torch.long)
        >>> logits = torch.zeros((1, 3, 6), dtype=torch.float32)
        >>> logits[0, 0, 1] = 0.2
        >>> logits[0, 1, 1] = 0.9
        >>> loser_mask = parco_priority_loser_mask(acts, logits, None)
        >>> print(loser_mask)  # tensor([[True, False, False]])
    """
    # Check for scatter_reduce availability
    if not hasattr(torch.Tensor, "scatter_reduce"):
        raise RuntimeError(
            "parco_priority requires torch.Tensor.scatter_reduce_ (forced parallel mode). "
            "Please upgrade to PyTorch >= 1.11"
        )

    # Validate input shapes
    if acts.dim() != 2:
        raise ValueError(f"acts must be 2D [B, A], got shape {acts.shape}")
    if actions_logits.dim() != 3:
        raise ValueError(f"actions_logits must be 3D [B, A, C], got shape {actions_logits.shape}")

    B, A = acts.shape
    C = actions_logits.shape[2]

    if actions_logits.shape[0] != B or actions_logits.shape[1] != A:
        raise ValueError(
            f"actions_logits shape {actions_logits.shape} incompatible with acts shape {acts.shape}"
        )

    device = acts.device
    # Convert logits to per-agent action probabilities, then gather selected probs:
    # selected_prob[b,a] = softmax(actions_logits[b,a,:])[acts[b,a]]
    probs = torch.softmax(actions_logits, dim=-1)  # [B, A, C]
    # Repair rare fully-invalid rows (e.g., all -inf logits) to avoid NaN propagation.
    row_sums = probs.sum(dim=-1, keepdim=True)
    bad_rows = (row_sums <= 0) | (~torch.isfinite(row_sums))
    if bad_rows.any():
        probs = probs.masked_fill(bad_rows, 0.0)
    selected_prob = torch.gather(
        probs, 2, acts.unsqueeze(-1)
    ).squeeze(-1)  # [B, A]
    # Under AMP/autocast, softmax may upcast to fp32 while logits are bf16/fp16.
    # scatter_reduce requires src/self dtypes to match exactly.
    score_dtype = selected_prob.dtype

    # Compute selectable mask: acts != 0 (depot/stay action doesn't compete)
    selectable = acts != 0  # [B, A]

    # Apply agent_mask if provided
    if agent_mask is not None:
        _validate_agent_mask_shape(agent_mask, acts)
        selectable = selectable & agent_mask  # [B, A]

    # Create (batch, city) -> 1D key mapping
    # key[b,a] = acts[b,a] + b * C
    batch_idx = torch.arange(B, device=device).unsqueeze(1)  # [B, 1]
    key = acts + batch_idx * C  # [B, A]

    # Flatten key for scatter operations
    key_flat = key.view(-1)  # [B*A]
    selectable_flat = selectable.view(-1)  # [B*A]

    # ========================================================================
    # Step 1: Conflict counting
    # Count how many agents selected each city
    # ========================================================================
    city_counts = torch.zeros(
        B * C, device=device, dtype=torch.int64
    ).scatter_add_(0, key_flat, selectable_flat.to(torch.int64))
    city_counts = city_counts.view(B, C)  # [B, C]

    # is_conflict[b,a] = selectable[b,a] AND (city_counts[b, acts[b,a]] > 1)
    conflict_counts = torch.gather(city_counts, 1, acts)  # [B, A]
    is_conflict = selectable & (conflict_counts > 1)  # [B, A]

    # ========================================================================
    # Step 2: Find city max scores
    # For each city, find the maximum selected_prob among selectable agents
    # ========================================================================
    # Use -inf for non-selectable agents so they don't affect max
    score_src = torch.where(
        selectable,
        selected_prob,
        torch.tensor(float("-inf"), device=device, dtype=score_dtype)
    ).view(-1)  # [B*A]

    # scatter_reduce for amax (available in PyTorch >= 1.11)
    city_max = torch.full((B * C,), float("-inf"), device=device, dtype=score_dtype)
    city_max.scatter_reduce_(
        0, key_flat, score_src, reduce="amax", include_self=False
    )
    city_max = city_max.view(B, C)  # [B, C]

    # is_city_best[b,a] = selectable[b,a] AND (selected_prob[b,a] == city_max[b, acts[b,a]])
    city_max_for_agents = torch.gather(city_max, 1, acts)  # [B, A]
    is_city_best = selectable & (selected_prob == city_max_for_agents)  # [B, A]

    # ========================================================================
    # Step 3: Tie-breaking by minimum agent id
    # For agents tied on max score, the one with smallest agent id wins
    # ========================================================================
    # agent_id[b,a] = a
    agent_id = torch.arange(A, device=device).unsqueeze(0).expand(B, A)  # [B, A]

    # For agents that are city best, use their agent_id; otherwise use A (out of range)
    tie_src = torch.where(
        is_city_best,
        agent_id.to(dtype=torch.float32),
        torch.tensor(float(A), device=device, dtype=torch.float32)
    ).view(-1)  # [B*A]

    # Find minimum agent id for each city among the best agents
    winner_id_flat = torch.full((B * C,), float(A), device=device, dtype=torch.float32)
    winner_id_flat.scatter_reduce_(
        0, key_flat, tie_src, reduce="amin", include_self=False
    )
    winner_id = winner_id_flat.view(B, C).to(torch.long)  # [B, C]

    # is_winner[b,a] = is_city_best[b,a] AND (agent_id[b,a] == winner_id[b, acts[b,a]])
    winner_id_for_agents = torch.gather(winner_id, 1, acts)  # [B, A]
    is_winner = is_city_best & (agent_id == winner_id_for_agents)  # [B, A]

    # ========================================================================
    # Final result: loser_mask = is_conflict AND (NOT is_winner)
    # ========================================================================
    loser_mask = is_conflict & (~is_winner)  # [B, A]

    return loser_mask


class ConflictResolver:
    """Unified conflict resolution interface.

    This class provides a unified interface for conflict resolution,
    dispatching to the appropriate implementation based on the mode.

    Supported modes:
    - "attention": Use attention Q/K scores (original ConflictDeal logic)
    - "parco_priority": Use PARCO parallel priority-based resolution
    """

    def __init__(self, mode: str = "attention"):
        """
        Args:
            mode: Conflict resolution mode ("attention" or "parco_priority")

        Raises:
            ValueError: If mode is not supported
        """
        if mode not in _supported_conflict_resolution_modes():
            raise ValueError(
                f"Unsupported conflict resolution mode: {mode}. "
                f"Supported modes: {_supported_conflict_resolution_modes_message()}"
            )
        self.mode = mode

    def resolve(
        self,
        acts: Tensor,
        actions_logits: Optional[Tensor] = None,
        agent_embed: Optional[Tensor] = None,
        city_embed: Optional[Tensor] = None,
        agent_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Resolve conflicts and return loser_mask.

        Args:
            acts: Selected actions [B, A]
            actions_logits: Action logits (required for parco_priority mode)
            agent_embed: Agent embeddings (required for attention mode)
            city_embed: City embeddings (required for attention mode)
            agent_mask: Optional agent validity mask [B, A]

        Returns:
            loser_mask: Boolean mask [B, A], True=agent loses conflict

        Raises:
            ValueError: If required inputs for the mode are not provided
        """
        if self.mode == "parco_priority":
            if actions_logits is None:
                raise ValueError("parco_priority mode requires actions_logits")
            return parco_priority_loser_mask(acts, actions_logits, agent_mask)
        else:  # attention mode
            # Import here to avoid circular dependency
            from model.attn_model.model_utils import ConflictDeal

            if agent_embed is None or city_embed is None:
                raise ValueError("attention mode requires agent_embed and city_embed")

            conflict_deal = ConflictDeal()
            # ConflictDeal returns [B, A, A] scores: for each agent's selected action (row),
            # score all candidate agents (col) that picked the same action.
            act2agent_logits = conflict_deal(agent_embed, city_embed, acts)

            if agent_mask is not None:
                _validate_agent_mask_shape(agent_mask, acts)
                # Mask invalid candidate agents (dim=-1) so they cannot win.
                act2agent_logits = act2agent_logits.masked_fill(
                    ~agent_mask.unsqueeze(1), float("-inf")
                )

            winner_ids = act2agent_logits.argmax(dim=-1)  # [B, A]

            # Invalid/padded selecting agents always "lose".
            if agent_mask is not None:
                winner_ids = winner_ids.masked_fill(~agent_mask, -1)

            self_ids = torch.arange(acts.size(1), device=acts.device).unsqueeze(0)  # [1, A]
            loser_mask = (winner_ids != self_ids) & (acts != 0)
            if agent_mask is not None:
                loser_mask = loser_mask & agent_mask
            return loser_mask
