"""Attention building blocks and helper layers."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DenseGate(nn.Module):
    """Feature-wise gating with learned linear modulation."""
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.gate.weight)

    def forward(self, x, y):
        return torch.addcmul(x, self.gate(x), y)

class ScalarGate(nn.Module):
    """Scalar gating applied to the residual."""
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, 1, bias=False)
        nn.init.constant_(self.gate.weight, -2.0)

    def forward(self, x, y):
        scale = torch.sigmoid(self.gate(x))
        return torch.addcmul(x, scale, y)

class LayerScale(nn.Module):
    """Learned per-channel residual scaling."""

    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.scale = nn.Parameter(init_values * torch.ones(dim), requires_grad=True)

    def forward(self, x, y):
        return x + self.scale * y

class ConstantGate(nn.Module):
    """Identity residual gate."""
    def __init__(self, dim):
        super().__init__()

    def forward(self, x, y):
        return x + y

class SwiGLU(nn.Module):
    """SwiGLU activation module."""
    def __init__(self, dim: int, hidden_dim: Optional[int] = None, bias: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim if hidden_dim is not None else dim * 2
        self.w = nn.Linear(dim, hidden_dim * 2, bias=bias)
        self.out = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x):
        gate, up = self.w(x).chunk(2, dim=-1)
        down = F.silu(gate) * up
        out = self.out(down)
        return out

class MultiHeadAttention(nn.Module):
    """Self-attention block with configurable normalization (layer/batch/rms)."""
    def __init__(self, d_model, n_heads, norm_type='layer', res_type: str = "layerscale"):
        super(MultiHeadAttention, self).__init__()

        self.norm = Normalization(
            dim=d_model,
            norm_type=norm_type,
            affine=True,
        )

        self.attention = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True
        )

        self.residual = ResidualAdd(d_model, mode=res_type)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        x_norm = self.norm(x)
        attn_out, _ = self.attention(
            x_norm, x_norm, x_norm,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False
        )
        return self.residual(x, attn_out)


class SelfAttentionLayer(nn.Module):
    """Self-attention + feed-forward layer with residual add."""
    def __init__(self, d_model, n_head, hidden_dim, norm_type='layer', res_type: str = "layerscale"):
        super(SelfAttentionLayer, self).__init__()

        self.attention = MultiHeadAttention(
            d_model, n_head, norm_type=norm_type, res_type=res_type
        )
        self.feed_forward = SwiGLU(d_model, hidden_dim)

        self.norm = Normalization(
            dim=d_model,
            norm_type=norm_type,
            affine=True,
        )

        self.ff_residual = ResidualAdd(d_model, mode=res_type)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        attn_out = self.attention(
            x,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
        )
        hidden_norm = self.norm(attn_out)
        ff_out = self.feed_forward(hidden_norm)
        return self.ff_residual(attn_out, ff_out)

class CrossMultiHeadAttention(nn.Module):
    """Cross-attention block with configurable normalization (layer/batch/rms)."""

    def __init__(
        self,
        d_model,
        n_heads,
        norm_type='layer',
        res_type: str = "layerscale",
        use_sdpa_attention: bool = True,
    ):
        super(CrossMultiHeadAttention, self).__init__()

        self.norm = Normalization(
            dim=d_model,
            norm_type=norm_type,
            affine=True,
        )

        self.attention = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True
        )

        self.residual = ResidualAdd(d_model, mode=res_type)
        self.d_model = d_model
        self.n_heads = n_heads
        self._head_dim = d_model // n_heads
        self.use_sdpa_attention = bool(use_sdpa_attention)

        # Cached projected static K/V in head-first format: [B, H, S, head_dim]
        self._cached_static_k: Optional[torch.Tensor] = None
        self._cached_static_v: Optional[torch.Tensor] = None
        self._cached_kv_batch: Optional[int] = None
        self._cached_kv_src_len: Optional[int] = None

    def clear_cache(self) -> None:
        """Clear cached projected K/V."""
        self._cached_static_k = None
        self._cached_static_v = None
        self._cached_kv_batch = None
        self._cached_kv_src_len = None

    def _project_q_heads(self, q: torch.Tensor) -> torch.Tensor:
        """Project Q and reshape to [B, H, L, D]."""
        in_w = self.attention.in_proj_weight
        in_b = self.attention.in_proj_bias
        if in_w is None:
            raise RuntimeError("MultiheadAttention missing in_proj_weight")
        e = self.d_model
        w_q = in_w[:e]
        b_q = None if in_b is None else in_b[:e]
        q_proj = F.linear(q, w_q, b_q)
        bsz, tgt_len, _ = q_proj.shape
        return q_proj.view(bsz, tgt_len, self.n_heads, self._head_dim).transpose(1, 2).contiguous()

    @staticmethod
    def _flatten_heads(x: torch.Tensor) -> torch.Tensor:
        """Convert [B, H, S, D] -> [B*H, S, D] for legacy MHA path."""
        bsz, heads, src_len, dim = x.shape
        return x.view(bsz * heads, src_len, dim)

    def _build_legacy_attn_mask(
        self,
        attn_mask: Optional[torch.Tensor],
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        """Build attn_mask in legacy `F.multi_head_attention_forward` format."""
        if attn_mask is None:
            return None

        if attn_mask.dim() == 3 and attn_mask.size(0) == batch_size:
            mask = attn_mask.unsqueeze(1).expand(-1, self.n_heads, -1, -1)
            return mask.contiguous().view(batch_size * self.n_heads, mask.size(-2), mask.size(-1))

        return attn_mask

    def _coerce_runtime_mask(
        self,
        mask: Optional[torch.Tensor],
        batch_mask: Optional[torch.Tensor],
        expected_batch: int,
    ) -> Optional[torch.Tensor]:
        """Slice full-batch runtime masks when active sub-batch is used."""
        if mask is None or batch_mask is None or mask.dim() == 0:
            return mask
        if mask.size(0) == expected_batch:
            return mask
        if batch_mask.size(0) == mask.size(0):
            return mask[batch_mask]
        return mask

    def _build_sdpa_attn_bias(
        self,
        *,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        batch_size: int,
        tgt_len: int,
        src_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Convert runtime masks to additive bias used by SDPA.

        Returned shape is broadcastable to [B, H, L, S].
        """

        attn_bias = None

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                blocked = attn_mask
                if blocked.dim() == 2:
                    blocked = blocked.unsqueeze(0).unsqueeze(0)
                elif blocked.dim() == 3:
                    if blocked.size(0) == batch_size:
                        blocked = blocked.unsqueeze(1)
                    elif blocked.size(0) == batch_size * self.n_heads:
                        blocked = blocked.view(batch_size, self.n_heads, blocked.size(-2), blocked.size(-1))
                    else:
                        raise ValueError(
                            f"Unexpected bool attn_mask shape {tuple(blocked.shape)} for batch={batch_size}"
                        )
                elif blocked.dim() != 4:
                    raise ValueError(f"Unsupported bool attn_mask dim: {blocked.dim()}")
                attn_bias = torch.zeros(blocked.shape, device=device, dtype=dtype)
                attn_bias = attn_bias.masked_fill(blocked, float("-inf"))
            else:
                bias = attn_mask.to(device=device, dtype=dtype)
                if bias.dim() == 2:
                    bias = bias.unsqueeze(0).unsqueeze(0)
                elif bias.dim() == 3:
                    if bias.size(0) == batch_size:
                        bias = bias.unsqueeze(1)
                    elif bias.size(0) == batch_size * self.n_heads:
                        bias = bias.view(batch_size, self.n_heads, bias.size(-2), bias.size(-1))
                    else:
                        raise ValueError(
                            f"Unexpected float attn_mask shape {tuple(bias.shape)} for batch={batch_size}"
                        )
                elif bias.dim() != 4:
                    raise ValueError(f"Unsupported float attn_mask dim: {bias.dim()}")
                attn_bias = bias

        if key_padding_mask is not None:
            if key_padding_mask.dim() != 2:
                raise ValueError(f"key_padding_mask must be [B, S], got {tuple(key_padding_mask.shape)}")
            blocked = key_padding_mask.to(device=device, dtype=torch.bool)
            blocked = blocked[:, None, None, :].expand(-1, 1, tgt_len, src_len)
            kpm_bias = torch.zeros(blocked.shape, device=device, dtype=dtype)
            kpm_bias = kpm_bias.masked_fill(blocked, float("-inf"))
            attn_bias = kpm_bias if attn_bias is None else (attn_bias + kpm_bias)

        return attn_bias

    def cache_kv(self, k: torch.Tensor, v: Optional[torch.Tensor] = None) -> None:
        """Precompute and cache projected K/V once per episode."""
        if v is None:
            v = k

        if k.dim() != 3 or v.dim() != 3:
            raise ValueError(f"Expected k/v to be [B,S,E], got k={tuple(k.shape)}, v={tuple(v.shape)}")
        if k.shape != v.shape:
            raise ValueError(f"Expected k and v to have same shape, got k={tuple(k.shape)}, v={tuple(v.shape)}")
        if k.size(-1) != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {k.size(-1)}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")

        bsz, src_len, _ = k.shape

        in_w = self.attention.in_proj_weight
        in_b = self.attention.in_proj_bias
        if in_w is None:
            raise RuntimeError("MultiheadAttention missing in_proj_weight")

        e = self.d_model
        w_k = in_w[e:2 * e]
        w_v = in_w[2 * e:3 * e]
        b_k = None if in_b is None else in_b[e:2 * e]
        b_v = None if in_b is None else in_b[2 * e:3 * e]

        k_proj = F.linear(k, w_k, b_k)
        v_proj = F.linear(v, w_v, b_v)

        self._cached_static_k = (
            k_proj.view(bsz, src_len, self.n_heads, self._head_dim).transpose(1, 2).contiguous()
        )
        self._cached_static_v = (
            v_proj.view(bsz, src_len, self.n_heads, self._head_dim).transpose(1, 2).contiguous()
        )
        self._cached_kv_batch = int(bsz)
        self._cached_kv_src_len = int(src_len)

    def _select_cached_kv(
        self,
        *,
        k: torch.Tensor,
        q: torch.Tensor,
        batch_mask: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Get cached K/V for current step in [B, H, S, D] format."""
        if self._cached_static_k is None or self._cached_static_v is None:
            return None, None
        if self._cached_kv_batch is None or self._cached_kv_src_len is None:
            return None, None
        if int(k.size(0)) > int(self._cached_kv_batch):
            return None, None
        if int(k.size(1)) != int(self._cached_kv_src_len):
            return None, None
        if k.device != self._cached_static_k.device:
            return None, None
        if q.dtype != self._cached_static_k.dtype:
            return None, None

        static_k = self._cached_static_k
        static_v = self._cached_static_v

        if batch_mask is not None:
            if batch_mask.dim() != 1:
                raise ValueError(f"batch_mask must be 1D [B], got {tuple(batch_mask.shape)}")
            if batch_mask.size(0) != int(self._cached_kv_batch):
                raise ValueError(
                    f"batch_mask size mismatch: mask={batch_mask.size(0)} cached_B={self._cached_kv_batch}"
                )
            static_k = static_k[batch_mask]
            static_v = static_v[batch_mask]

        if static_k.size(0) != q.size(0):
            return None, None
        return static_k, static_v

    def _forward_cached_legacy(
        self,
        *,
        q_norm: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        static_k: torch.Tensor,
        static_v: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Legacy cached path via `multi_head_attention_forward`."""
        q_t = q_norm.transpose(0, 1)
        k_t = k.transpose(0, 1)
        v_t = v.transpose(0, 1)
        legacy_mask = self._build_legacy_attn_mask(attn_mask, batch_size=q_norm.size(0))

        attn_out_t, _ = F.multi_head_attention_forward(
            q_t,
            k_t,
            v_t,
            embed_dim_to_check=self.d_model,
            num_heads=self.n_heads,
            in_proj_weight=self.attention.in_proj_weight,
            in_proj_bias=self.attention.in_proj_bias,
            bias_k=self.attention.bias_k,
            bias_v=self.attention.bias_v,
            add_zero_attn=self.attention.add_zero_attn,
            dropout_p=float(self.attention.dropout),
            out_proj_weight=self.attention.out_proj.weight,
            out_proj_bias=self.attention.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            attn_mask=legacy_mask,
            use_separate_proj_weight=False,
            static_k=self._flatten_heads(static_k),
            static_v=self._flatten_heads(static_v),
            average_attn_weights=True,
            is_causal=False,
        )
        return attn_out_t.transpose(0, 1).contiguous()

    def _forward_cached_sdpa(
        self,
        *,
        q_norm: torch.Tensor,
        static_k: torch.Tensor,
        static_v: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Fast cached path via SDPA."""
        bsz, tgt_len, _ = q_norm.shape
        src_len = static_k.size(-2)
        q_heads = self._project_q_heads(q_norm)
        attn_bias = self._build_sdpa_attn_bias(
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            batch_size=bsz,
            tgt_len=tgt_len,
            src_len=src_len,
            dtype=q_heads.dtype,
            device=q_heads.device,
        )
        context = F.scaled_dot_product_attention(
            q_heads,
            static_k,
            static_v,
            attn_mask=attn_bias,
            dropout_p=float(self.attention.dropout) if self.training else 0.0,
            is_causal=False,
        )
        context = context.transpose(1, 2).contiguous().view(bsz, tgt_len, self.d_model)
        return F.linear(context, self.attention.out_proj.weight, self.attention.out_proj.bias)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        batch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_norm = self.norm(q)

        # Align runtime masks to the active sub-batch when needed.
        attn_mask = self._coerce_runtime_mask(attn_mask, batch_mask, expected_batch=q_norm.size(0))
        key_padding_mask = self._coerce_runtime_mask(
            key_padding_mask, batch_mask, expected_batch=q_norm.size(0)
        )

        static_k, static_v = self._select_cached_kv(k=k, q=q_norm, batch_mask=batch_mask)

        if static_k is None or static_v is None:
            legacy_mask = self._build_legacy_attn_mask(attn_mask, batch_size=q_norm.size(0))
            attn_out, _ = self.attention(
                q_norm,
                k,
                v,
                key_padding_mask=key_padding_mask,
                attn_mask=legacy_mask,
                need_weights=False,
            )
        else:
            if self.use_sdpa_attention:
                try:
                    attn_out = self._forward_cached_sdpa(
                        q_norm=q_norm,
                        static_k=static_k,
                        static_v=static_v,
                        key_padding_mask=key_padding_mask,
                        attn_mask=attn_mask,
                    )
                except RuntimeError:
                    attn_out = self._forward_cached_legacy(
                        q_norm=q_norm,
                        k=k,
                        v=v,
                        static_k=static_k,
                        static_v=static_v,
                        key_padding_mask=key_padding_mask,
                        attn_mask=attn_mask,
                    )
            else:
                attn_out = self._forward_cached_legacy(
                    q_norm=q_norm,
                    k=k,
                    v=v,
                    static_k=static_k,
                    static_v=static_v,
                    key_padding_mask=key_padding_mask,
                    attn_mask=attn_mask,
                )

        return self.residual(q, attn_out)

class CrossMultiHeadAttentionLayer(nn.Module):
    """Cross-attention + feed-forward layer with residual add."""
    def __init__(
        self,
        d_model,
        n_heads,
        hidden_dim,
        norm_type='layer',
        res_type: str = "layerscale",
        use_sdpa_attention: bool = True,
    ):
        super(CrossMultiHeadAttentionLayer, self).__init__()

        self.cross_attention = CrossMultiHeadAttention(
            d_model,
            n_heads,
            norm_type=norm_type,
            res_type=res_type,
            use_sdpa_attention=use_sdpa_attention,
        )

        self.feed_forward = SwiGLU(d_model, hidden_dim)
        self.norm = Normalization(
            dim=d_model,
            norm_type=norm_type,
            affine=True,
        )
        self.ff_residual = ResidualAdd(d_model, mode=res_type)
        self.d_model = d_model

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        batch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.cross_attention(
            q,
            k,
            v,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            batch_mask=batch_mask,
        )
        x_norm = self.norm(x)
        ff_out = self.feed_forward(x_norm)
        return self.ff_residual(x, ff_out)

class CrossAttentionCacheKVLayer(nn.Module):
    """Cross-attention layer with cached encoder K/V for decoder inference."""
    def __init__(
        self,
        d_model: int,
        n_head: int,
        hidden_dim: int = 128,
        norm_type: str = 'layer',
        res_type: str = "layerscale",
    ):
        super(CrossAttentionCacheKVLayer, self).__init__()
        self.d_model = d_model
        self.attention = MultiHeadAttentionCacheKV(d_model, n_head)

        self.norm1 = Normalization(
            dim=d_model,
            norm_type=norm_type,
            affine=True,
        )
        self.norm2 = Normalization(
            dim=d_model,
            norm_type=norm_type,
            affine=True,
        )

        self.residual1 = ResidualAdd(d_model, mode=res_type)
        self.residual2 = ResidualAdd(d_model, mode=res_type)

        self.feed_forward = SwiGLU(d_model, hidden_dim)
        self.d_model = d_model

    def cache_keys(self, city_embed: torch.Tensor) -> None:
        self.attention.cache_keys(city_embed)

    def clear_cache(self) -> None:
        self.attention.clear_cache()

    def forward(
        self,
        q: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        batch_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        q_norm = self.norm1(q)
        attn_out = self.attention(q_norm, attn_mask, batch_mask)
        hidden = self.residual1(q, attn_out)
        hidden_norm = self.norm2(hidden)
        ff_out = self.feed_forward(hidden_norm)
        out = self.residual2(hidden, ff_out)

        return out

class SkipConnection(nn.Module):
    """Trainable skip connection wrapper."""
    def __init__(self, module):
        super(SkipConnection, self).__init__()
        self.module = module
        self.alpha = nn.Parameter(torch.tensor([0.1], requires_grad=True))

    def forward(self, inputs, key_padding_mask=None, attn_mask=None):
        if key_padding_mask is not None or attn_mask is not None:
            skip = self.alpha * self.module(inputs, key_padding_mask, attn_mask)
        else:
            skip = self.alpha * self.module(inputs)
        return inputs + skip

class ResidualAdd(nn.Module):
    """
    Universal residual add for tensors shaped [..., D] (e.g., [B, L, D]).

    Supports:
      - plain:      x + drop(y)
      - layerscale: x + drop(gamma * y)        (gamma learnable, init small)
      - gate:       x + drop(sigmoid(g) * y)   (g learnable, init 0 -> 0.5)

    Args:
      dim: last-dimension size D
      mode: "plain" | "layerscale" | "gate"
      dropout: default 0.0 (safe default for RL); if > 0 uses nn.Dropout
      init: layerscale init value (typical 1e-5 ~ 1e-4)
    """
    def __init__(
        self,
        dim: int,
        mode: str = "plain",
        dropout: float = 0.0,
        init: float = 1e-5,
    ):
        super().__init__()
        self.dim = dim
        self.mode = mode.lower().strip()
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()

        if self.mode == "plain":
            self.scale = None
        elif self.mode == "layerscale":
            self.gamma = nn.Parameter(init * torch.ones(dim))
        elif self.mode == "gate":
            self.g = nn.Parameter(torch.zeros(dim))
        else:
            raise ValueError("mode must be one of: plain, layerscale, gate")

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.shape != y.shape:
            raise ValueError(f"x and y must have same shape. Got x={tuple(x.shape)}, y={tuple(y.shape)}")
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {x.shape[-1]}")

        if self.mode == "plain":
            return x + self.drop(y)

        if self.mode == "layerscale":
            return x + self.drop(y * self.gamma)

        return x + self.drop(y * torch.sigmoid(self.g))


class MultiHeadAttentionCacheKV(nn.Module):
    """Multi-head attention with KV caching."""
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0):
        super(MultiHeadAttentionCacheKV, self).__init__()
        assert d_model % n_head == 0, f"d_model ({d_model}) must be divisible by n_head ({n_head})"

        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.dropout = dropout

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_kv = nn.Linear(d_model, d_model * 2, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self._cached_k: Optional[torch.Tensor] = None
        self._cached_v: Optional[torch.Tensor] = None
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        for module in [self.W_q, self.W_kv, self.out]:
            nn.init.xavier_uniform_(module.weight)

    def cache_keys(self, embed: torch.Tensor) -> None:
        """Cache key/value tensors for attention."""
        if self.W_kv.weight.device != embed.device:
            self.W_kv = self.W_kv.to(embed.device)

        B, N, _ = embed.shape

        kv = self.W_kv(embed)
        k, v = kv.chunk(2, dim=-1)
        self._cached_k = k.view(B, N, self.n_head, self.head_dim).transpose(1, 2).contiguous()
        self._cached_v = v.view(B, N, self.n_head, self.head_dim).transpose(1, 2).contiguous()

    def clear_cache(self) -> None:
        """Clear cached key/value tensors."""
        self._cached_k = None
        self._cached_v = None

    def forward(
        self,
        q_embed: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        batch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            q_embed: [B, M, d_model]
            mask: Attention mask.
            batch_mask: Batch mask.
        """
        if self._cached_k is None or self._cached_v is None:
            raise RuntimeError("Keys and values must be cached before forward pass")

        B, M, _ = q_embed.shape

        q = self.W_q(q_embed)
        q = q.view(B, M, self.n_head, self.head_dim).transpose(1, 2).contiguous()
        k, v = self._cached_k, self._cached_v

        if batch_mask is not None and batch_mask.size(0) > q.size(0):
            k = k[batch_mask].contiguous()
            v = v[batch_mask].contiguous()
            B = k.size(0)

        attn_mask = None
        if mask is not None:
            attn_mask = mask.unsqueeze(1)

        context = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0
        )

        context = context.transpose(1, 2).contiguous()
        context = context.view(B, M, self.d_model)

        return self.out(context)


class SingleHeadAttention(nn.Module):
    """Single-head attention for computing scores."""

    def __init__(
        self,
        d_model: int,
        tanh_clip: float = 10.0,
        use_query_proj: bool = False,
        use_cache: bool = False,
    ):
        super(SingleHeadAttention, self).__init__()
        self.d_model = d_model
        self.tanh_clip = tanh_clip
        self.use_query_proj = use_query_proj
        self.use_cache = use_cache
        self.norm_factor = math.sqrt(d_model) ** -1

        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_q = nn.Linear(d_model, d_model, bias=False) if use_query_proj else None
        self._cached_k = None
        self._cached_q = None
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        nn.init.xavier_uniform_(self.W_k.weight)
        if self.W_q is not None:
            nn.init.xavier_uniform_(self.W_q.weight)

    def cache_keys(self, embed: torch.Tensor) -> None:
        """Cache key vectors for attention."""
        self._cached_k = self.W_k(embed).transpose(-2, -1).contiguous()

    def clear_cache(self) -> None:
        """Clear cached key/query tensors."""
        self._cached_k = None
        self._cached_q = None

    def forward(
        self,
        q_embed: torch.Tensor,
        k_embed: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        batch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Returns:
            logits: attention scores [B, H, N]
        """
        if self.use_query_proj and self.W_q is not None:
            q = self.W_q(q_embed)
        else:
            q = q_embed

        self._cached_q = q

        if self.use_cache:
            if self._cached_k is None:
                raise RuntimeError("Keys must be cached when use_cache=True")
            k = self._cached_k
        else:
            if k_embed is None:
                raise ValueError("k_embed must be provided when use_cache=False")
            self.cache_keys(k_embed)
            k = self._cached_k

        if batch_mask is not None:
            k = k[batch_mask].contiguous()

        logits = torch.bmm(q, k) * self.norm_factor

        if self.tanh_clip > 0:
            logits = torch.tanh(logits) * self.tanh_clip

        if mask is not None:
            logits = self._apply_mask(logits, mask)

        return logits

    def _apply_mask(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Unified mask application with numerical stability."""
        if mask.dtype == torch.bool:
            return logits.masked_fill(mask, float('-inf'))
        elif mask.dtype in (torch.float32, torch.float16, torch.bfloat16):
            # For float masks (from Gumbel softmax training), use straight-through
            # estimator pattern to allow gradients to flow through mask
            # Pattern: logits + mask - mask.detach() is identity in forward but
            # passes gradients through mask in backward

            mask_safe = torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)

            zero_mask = mask_safe < 1e-6
            logits = logits + mask_safe - mask_safe.detach()
            return logits.masked_fill(zero_mask, float('-inf'))
        else:
            raise ValueError(f"Unsupported mask dtype: {mask.dtype}")

class Normalization(nn.Module):
    """Normalization wrapper for `[B, L, D]` tensors."""
    def __init__(
        self,
        dim: int,
        norm_type: str = "layer",
        affine: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.norm_type = norm_type.lower().strip()

        if self.norm_type == "none":
            self.norm = nn.Identity()

        elif self.norm_type == "layer":
            self.norm = nn.LayerNorm(dim, elementwise_affine=affine)

        elif self.norm_type == "rms":
            self.norm = nn.RMSNorm(dim,  elementwise_affine=affine)

        elif self.norm_type == "batch":
            self.norm = nn.BatchNorm1d(num_features=dim, affine=affine)

        elif self.norm_type == "instance":
            self.norm = nn.InstanceNorm1d(num_features=dim, affine=affine)

        else:
            raise ValueError(
                f"Unknown norm_type='{norm_type}'. "
                f"Choose from: none, rms, layer, batch, instance."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected input [B, L, D], got {tuple(x.shape)}")
        B, L, D = x.shape
        if D != self.dim:
            raise ValueError(f"Expected last dim D={self.dim}, got D={D}")

        if self.norm_type in ("none", "layer", "rms"):
            return self.norm(x)

        # BatchNorm1d and InstanceNorm1d normalize channel-first tensors.
        y = x.transpose(1, 2).contiguous()
        y = self.norm(y)
        return y.transpose(1, 2).contiguous()
