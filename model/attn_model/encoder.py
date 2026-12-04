from typing import Literal, Optional

import torch
import torch.nn as nn

from torch import Tensor

from model.attn_model.model_utils import TensorContext
from model.attn_model.net import (
    Normalization,
    MultiHeadAttention,
    SelfAttentionLayer,
    CrossMultiHeadAttentionLayer,
)
from model.attn_model.embeddings import StaticEmbedding, AgentEmbedding


class NormalStaticEncoderBlock(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            hidden_dim: int,
            num_heads: int,
            norm_type: str = "layer",
            res_type: str = "layerscale",
    ) -> None:
        super().__init__()
        self.attn_layer = SelfAttentionLayer(
            d_model=embed_dim,
            n_head=num_heads,
            hidden_dim=hidden_dim,
            norm_type=norm_type,
            res_type=res_type,
        )

    def forward(self, city_embed, identity_embed=None):
        city_embed = self.attn_layer(city_embed)
        identity_embed = city_embed[:,:1]
        return city_embed, identity_embed

class IdentityStaticEncoderBlock(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            hidden_dim: int,
            num_heads: int,
            norm_type: str = "layer",
            res_type: str = "layerscale",
    ) -> None:
        super().__init__()

        self.identity_attn = MultiHeadAttention(
            d_model=embed_dim,
            n_heads=num_heads,
            norm_type=norm_type,
            res_type=res_type,
        )

        self.city_attn = SelfAttentionLayer(
            d_model=embed_dim,
            n_head=num_heads,
            hidden_dim=hidden_dim,
            norm_type=norm_type,
            res_type=res_type,
        )

        self.identity_city_attn = CrossMultiHeadAttentionLayer(
            d_model=embed_dim,
            n_heads=num_heads,
            hidden_dim=hidden_dim,
            norm_type=norm_type,
            res_type=res_type,
        )

        self.city_identity_attn = CrossMultiHeadAttentionLayer(
            d_model=embed_dim,
            n_heads=num_heads,
            hidden_dim=hidden_dim,
            norm_type=norm_type,
            res_type=res_type,
        )

    def forward(self, node_embed, identity_embed):
        # node_embed: [B, N, D] (includes depot at index 0)
        # identity_embed: [B, M, D] (RoPE init + updated)

        identity = self.identity_attn(identity_embed)     # [B, M, D]
        node_all = self.city_attn(node_embed)             # [B, N, D]

        depot = node_all[:, :1, :]                        # [B, 1, D]
        cities = node_all[:, 1:, :]                       # [B, N-1, D]

        # agents read ONLY cities (avoid shortcut via depot)
        identity = self.identity_city_attn(identity, cities, cities)  # [B, M, D]

        # cities read agents
        cities = self.city_identity_attn(cities, identity, identity)  # [B, N-1, D]

        node_out = torch.cat([depot, cities], dim=1)      # [B, N, D]
        return node_out, identity


class StaticEncoder(nn.Module):
    """Encode depot+city graph tokens into action and identity embeddings."""

    def __init__(
            self,
            input_dim: int = 2,
            hidden_dim: int = 256,
            embed_dim: int = 128,
            num_heads: int = 8,
            num_layers: int = 3,
            dropout: float = 0.0,
            include_stay_embed: bool = True,
            norm_type: str = "layer",
            res_type: str = "layerscale",
            pe_type: Literal['RoPE', 'SinPE', 'CircPE', 'None'] | None = None,
            shared_context: TensorContext=None,  # TensorContext | None
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.include_stay_embed = include_stay_embed

        self.shared_context = shared_context

        self.static_embedder = StaticEmbedding(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            include_stay_embed=include_stay_embed,
            pe_type=pe_type,
        )

        self.encoder_blocks = nn.ModuleList(
            [
                IdentityStaticEncoderBlock(
                    embed_dim=embed_dim,
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    norm_type=norm_type,
                    res_type=res_type,
                )
                for _ in range(num_layers)
            ]
        )

        self.action_norm = Normalization(
            dim=embed_dim,
            norm_type=norm_type,
            affine=True,
        )

        self.identity_norm = Normalization(
            dim=embed_dim,
            norm_type=norm_type,
            affine=True,
        )

    def forward(self, city: torch.Tensor, n_agents: int) -> tuple[Tensor, Tensor | None, Tensor]:
        city_embed, stay_embed, identity_embed = self.static_embedder(city, n_agents)

        assert identity_embed is not None
        assert identity_embed.size(1) == n_agents, "RoPE identity must be [B, M, D]"

        for block in self.encoder_blocks:
            city_embed, identity_embed = block(city_embed, identity_embed)

        action_embed = city_embed
        if self.include_stay_embed:
            action_embed = torch.cat([city_embed, stay_embed], dim=1)

        action_embed = self.action_norm(action_embed)  # [B,N(+1),D]

        if identity_embed is not None:
            identity_embed = self.identity_norm(identity_embed) # [B,M,D]
            if identity_embed.size(1) == 1:
                identity_embed = identity_embed.expand(-1, n_agents, -1)

        self.shared_context.set("action_embed", action_embed)  # [B,N(+1),D]
        self.shared_context.set("identity_embed", identity_embed)  # [B,M,D]

        city_embed = action_embed[:, :-1] if self.include_stay_embed else action_embed
        self.shared_context.set("city_embed", city_embed)  # [B,N,D]
        stay_embed = action_embed[:, -1:] if stay_embed is not None else None
        self.shared_context.set("stay_embed", stay_embed)  # [B,1,D] | None
        self.shared_context.set("graph_embed", city_embed.mean(dim=1, keepdim=True))

        return city_embed, stay_embed, identity_embed

class NormalDynamicEncoderBlock(nn.Module):
    """Self-attention + cross-attention decoder block."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        num_heads: int,
        norm_type: str = "layer",
        res_type: str = "layerscale",
        use_sdpa_cross_attention: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        self.self_attention = MultiHeadAttention(
            d_model=embed_dim,
            n_heads=num_heads,
            norm_type=norm_type,
            res_type=res_type,
        )
        self.cross_attention = CrossMultiHeadAttentionLayer(
            d_model=embed_dim,
            n_heads=num_heads,
            hidden_dim=hidden_dim,
            norm_type=norm_type,
            res_type=res_type,
            use_sdpa_attention=use_sdpa_cross_attention,
        )

    def forward(
            self,
            agent_embed: torch.Tensor,
            city_embed: torch.Tensor,
            agent_city_mask: Optional[torch.Tensor] = None,
            agent_mask: Optional[torch.Tensor] = None,
            batch_mask: Optional[torch.Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        key_padding_mask = ~agent_mask if agent_mask is not None else None
        agent_embed = self.self_attention(agent_embed, key_padding_mask=key_padding_mask)
        agent_embed = self.cross_attention(
            agent_embed,
            city_embed,
            city_embed,
            attn_mask=agent_city_mask,
            batch_mask=batch_mask,
        )
        return agent_embed, city_embed


class DynamicEncoder(nn.Module):
    def __init__(
            self,
            input_dim: int = 2,
            hidden_dim: int = 256,
            embed_dim: int = 128,
            num_heads: int = 8,
            num_layers: int = 3,
            dropout: float = 0.0,
            norm_type: str = "layer",
            res_type: str = "layerscale",
            shared_context: TensorContext=None,  # TensorContext | None
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.shared_context = shared_context

        self.agent_embed_proj = AgentEmbedding(
            input_dim, hidden_dim, embed_dim
        )
        cfg = self.shared_context.get("config") if self.shared_context is not None else None
        use_sdpa_cross_attention = bool(getattr(cfg, "use_sdpa_cross_attention", True))
        self.blocks = nn.ModuleList(
            [
                NormalDynamicEncoderBlock(
                    embed_dim,
                    hidden_dim,
                    num_heads,
                    norm_type=norm_type,
                    res_type=res_type,
                    use_sdpa_cross_attention=use_sdpa_cross_attention,
                )
                for _ in range(num_layers)
            ]
        )

        self.agent_norm = Normalization(embed_dim, norm_type=norm_type, affine=True)
        self.action_norm = nn.Identity()

    def clear_cache(self) -> None:
        """Clear episode-level caches (KV caches in cross attention + cached action embeddings)."""
        for block in self.blocks:
            ca = getattr(block, "cross_attention", None)
            if ca is not None:
                inner = getattr(ca, "cross_attention", None)
                if inner is not None and hasattr(inner, "clear_cache"):
                    inner.clear_cache()

    def cache_static_kv_and_action_embed(self, action_embed: torch.Tensor) -> torch.Tensor:
        """Precompute static K/V for cross-attention and return action-side embeddings."""
        include_stay = bool(self.shared_context.require("include_stay_embed"))
        if action_embed.dim() != 3:
            raise ValueError(f"Expected action_embed [B,N(+1),D], got {tuple(action_embed.shape)}")

        if include_stay:
            city_embed = action_embed[:, :-1]
            stay_embed = action_embed[:, -1:]
        else:
            city_embed = action_embed
            stay_embed = None

        for block in self.blocks:
            ca_layer = getattr(block, "cross_attention", None)
            inner = getattr(ca_layer, "cross_attention", None) if ca_layer is not None else None
            if inner is not None and hasattr(inner, "cache_kv"):
                inner.cache_kv(city_embed)

        city_norm = self.action_norm(city_embed)
        if include_stay:
            action_embed_final = torch.cat([city_norm, stay_embed], dim=1)
        else:
            action_embed_final = city_norm
        return action_embed_final

    def forward(
            self,
            agent_state: torch.Tensor,
            graph_embed: torch.Tensor,
            identity_embed: torch.Tensor,
            cur_pos_embed: torch.Tensor,
            action_embed: torch.Tensor,
            attn_mask: Optional[torch.Tensor] = None,
            agent_mask: Optional[torch.Tensor] = None,
            batch_mask: Optional[torch.Tensor] = None,
    ):
        agent_embed = self.agent_embed_proj(
            agent_state,
            graph_embed,
            identity_embed,
            cur_pos_embed,
        )

        if self.shared_context.require("include_stay_embed"):
            city_dim = action_embed.size(1) - 1
            action_embed, stay_embed = action_embed[:, :-1], action_embed[:, -1:]

            if attn_mask is not None:
                if attn_mask.size(-1) >= city_dim:
                    attn_mask = attn_mask[..., :city_dim]
                else:
                    pad_len = city_dim - attn_mask.size(-1)
                    pad = attn_mask.new_full((*attn_mask.shape[:-1], pad_len), True)
                    attn_mask = torch.cat([attn_mask, pad], dim=-1)

        cfg = self.shared_context.get("config") if self.shared_context is not None else None
        use_checkpoint = bool(getattr(cfg, "gradient_checkpointing", False))
        use_checkpoint = use_checkpoint and self.training and torch.is_grad_enabled()

        if use_checkpoint:
            import torch.utils.checkpoint as cp

            for block in self.blocks:
                def _block_forward(ae: torch.Tensor, ce: torch.Tensor, _block=block):
                    return _block(
                        ae,
                        ce,
                        attn_mask,
                        agent_mask,
                        batch_mask=batch_mask,
                    )

                agent_embed, action_embed = cp.checkpoint(
                    _block_forward,
                    agent_embed,
                    action_embed,
                    use_reentrant=False,
                )
        else:
            for block in self.blocks:
                agent_embed, action_embed = block(
                    agent_embed,
                    action_embed,
                    attn_mask,
                    agent_mask,
                    batch_mask=batch_mask,
                )

        agent_embed = self.agent_norm(agent_embed)
        action_embed = self.action_norm(action_embed)

        if self.shared_context.require("include_stay_embed"):
            action_embed = torch.cat([action_embed, stay_embed], dim=1)

        return agent_embed, action_embed
