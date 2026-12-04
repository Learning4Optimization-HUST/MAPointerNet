"""Constants used throughout the MTSP codebase.

This module centralizes magic numbers and configuration values to improve
code maintainability and readability.
"""

from dataclasses import dataclass, field
from typing import Final, Optional, Dict, Tuple

import torch


# =============================================================================
# Logit Sanitization Values
# =============================================================================

LOGIT_SAFE_NEG_LARGE: Final[float] = -1e4
"""Safe negative value for masking logits (moderately large)."""

LOGIT_SAFE_NEG_HUGE: Final[float] = -1e9
"""Safe negative value for masking logits (very large)."""


# =============================================================================
# Log Probability Clamping
# =============================================================================

LOG_PROB_CLAMP_MIN: Final[float] = -20.0
"""Minimum value for clamping log probabilities to prevent numerical issues."""


# =============================================================================
# Environment Penalties
# =============================================================================

TIMEOUT_PENALTY: Final[float] = 50.0
"""Penalty added to agent cost when episode times out."""

# =============================================================================
# Step Calculation
# =============================================================================

MAX_STEPS_MULTIPLIER: Final[float] = 1.5
"""Multiplier for calculating maximum steps from city count."""


# =============================================================================
# Device and Data Types
# =============================================================================

DEFAULT_DEVICE: Final[str] = "cuda" if torch.cuda.is_available() else "cpu"
"""Default device for tensor operations."""

FP_DTYPE: Final[torch.dtype] = torch.float32
"""Floating point data type for computations."""

ACC_DTYPE: Final[torch.dtype] = torch.float32
"""Accumulator data type for precision-sensitive operations."""


# =============================================================================
# Training Defaults
# =============================================================================

DEFAULT_ENTROPY_COEF: Final[float] = 5e-3
"""Default entropy regularization coefficient."""

DEFAULT_STAY_ENTROPY_COEF: Final[float] = 1e-3
"""Default stay-up token entropy coefficient."""

DEFAULT_GRAD_MAX_NORM: Final[float] = 0.5
"""Default gradient clipping max norm."""


# =============================================================================
# Agent Defaults
# =============================================================================

DEFAULT_AGENT_NUM: Final[int] = 10
"""Default number of agents in MTSP."""

DEFAULT_CITY_NUM: Final[int] = 50
"""Default number of cities in MTSP instances."""


# =============================================================================
# Shared Cache Structure
# =============================================================================

@dataclass
class ModelCache:
    """Shared cache for pre-computed tensors across model components.

    Centralized cache to eliminate redundant storage and provide unified
    cache management across CityEncoder, AgentEmbedding, and attention layers.
    """
    # City embeddings (populated by CityEncoder)
    city_embeddings: Optional[torch.Tensor] = None  # [B, N+C, D] full embeddings
    city_embeddings_available: Optional[torch.Tensor] = None  # [B, N, D] without stay-up
    city_mean: Optional[torch.Tensor] = None  # [B, 1, D] global context
    city_max: Optional[torch.Tensor] = None  # [B, 1, D] for StopFlat variant

    # Agent context (populated by AgentEmbedding)
    global_depot_embed: Optional[torch.Tensor] = None  # [B, 1, D]
    positional_embeddings: Optional[torch.Tensor] = None  # [B, N+C, D]

    # Stay-up token (populated by StopFlatCityEncoder)
    stay_up_embed: Optional[torch.Tensor] = None  # [B, 1, D]

    # Attention K/V pairs (populated by attention layers)
    attention_kv: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)

    def clear(self) -> None:
        """Clear all cached tensors and reset to None."""
        self.city_embeddings = None
        self.city_embeddings_available = None
        self.city_mean = None
        self.city_max = None
        self.global_depot_embed = None
        self.positional_embeddings = None
        self.stay_up_embed = None
        self.attention_kv.clear()

    def is_empty(self) -> bool:
        """Check if cache is empty (no data cached yet)."""
        return (
            self.city_embeddings is None
            and self.city_embeddings_available is None
            and self.city_mean is None
            and not self.attention_kv
        )

    def update_city_stats(self, embeddings: torch.Tensor,
                         mask: Optional[torch.Tensor] = None,
                         compute_max: bool = False) -> None:
        """Update city_mean and optionally city_max from embeddings.

        Args:
            embeddings: [B, N, D] city embeddings
            mask: [B, N] boolean mask for valid cities (True = valid)
            compute_max: Whether to compute city_max (for StopFlat variant)
        """
        if mask is not None:
            # Masked mean/max computation
            masked_embeds = embeddings * mask.unsqueeze(-1)
            sum_embeds = masked_embeds.sum(dim=1, keepdim=True)
            valid_counts = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1)
            self.city_mean = sum_embeds / valid_counts

            if compute_max:
                # Replace masked values with -inf before max
                masked_for_max = embeddings.masked_fill(~mask.unsqueeze(-1), float('-inf'))
                self.city_max = masked_for_max.max(dim=1, keepdim=True)[0]
        else:
            # Unmasked computation
            self.city_mean = embeddings.mean(dim=1, keepdim=True)
            if compute_max:
                self.city_max = embeddings.max(dim=1, keepdim=True)[0]

    def set_attention_kv(self, layer_name: str,
                         k: torch.Tensor, v: torch.Tensor) -> None:
        """Store attention K/V for a specific layer."""
        self.attention_kv[layer_name] = (k, v)

    def get_attention_kv(self, layer_name: str) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Retrieve attention K/V for a specific layer."""
        return self.attention_kv.get(layer_name)

    def memory_usage(self) -> Dict[str, int]:
        """Return memory usage in bytes per cached tensor."""
        usage = {}
        for name, value in [
            ('city_embeddings', self.city_embeddings),
            ('city_mean', self.city_mean),
            ('city_max', self.city_max),
            ('global_depot_embed', self.global_depot_embed),
            ('stay_up_embed', self.stay_up_embed),
        ]:
            if value is not None:
                usage[name] = value.element_size() * value.nelement()
        return usage

    def summary(self) -> str:
        """Return human-readable cache state summary."""
        lines = ["ModelCache State:"]
        for name, value in [
            ('city_embeddings', self.city_embeddings),
            ('city_mean', self.city_mean),
            ('city_max', self.city_max),
            ('global_depot_embed', self.global_depot_embed),
            ('stay_up_embed', self.stay_up_embed),
        ]:
            status = "cached" if value is not None else "empty"
            lines.append(f"  {name}: {status}")

        lines.append(f"  attention_kv: {len(self.attention_kv)} layers")
        return "\n".join(lines)
