import math

import torch
import torch.nn as nn


def _validate_even_d_model(d_model: int, message: str) -> None:
    if d_model % 2 != 0:
        raise ValueError(message)


def _resolve_device_dtype(
    *,
    device: torch.device | None,
    dtype: torch.dtype | None,
):
    resolved_device = torch.device("cpu") if device is None else device
    resolved_dtype = torch.float32 if dtype is None else dtype
    return resolved_device, resolved_dtype


class RotationBasedPE(nn.Module):
    """
    Rotation-based Positional Encoding (RoPE) for DPN-style agent embeddings.

    - Input: depot embedding [B, d_model] (projection is done outside)
    - Output: agent embeddings [B, M, d_model], where each agent m applies a RoPE rotation
      using base=1000 by default (as in DPN for VRP scale).
    """

    def __init__(self, d_model: int, base: float = 1000.0):
        super().__init__()
        _validate_even_d_model(
            d_model,
            f"d_model must be even for RoPE pairwise rotation, got {d_model}",
        )
        self.d_model = d_model
        self.base = float(base)

    def _get_rotation_cos_sin(
        self,
        num_agents: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.d_model, 2, device=device, dtype=dtype)
                / self.d_model
            )
        )

        m = torch.arange(num_agents, device=device, dtype=dtype)
        freqs = torch.einsum("m,d->md", m, inv_freq)

        cos = freqs.cos().repeat_interleave(2, dim=-1)
        sin = freqs.sin().repeat_interleave(2, dim=-1)
        return cos, sin

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def forward(self, depot_embed: torch.Tensor, num_agents: int) -> torch.Tensor:
        if num_agents <= 0:
            raise ValueError(f"num_agents must be a positive int, got {num_agents}")

        batch_size = depot_embed.size(0)
        device, dtype = depot_embed.device, depot_embed.dtype
        agent_embs = depot_embed.unsqueeze(1).expand(batch_size, num_agents, self.d_model)

        cos, sin = self._get_rotation_cos_sin(num_agents, device=device, dtype=dtype)
        cos = cos.unsqueeze(0).expand(batch_size, -1, -1)
        sin = sin.unsqueeze(0).expand(batch_size, -1, -1)
        return agent_embs * cos + self._rotate_half(agent_embs) * sin


class PositionalEncoder(nn.Module):
    """Sinusoidal positional encoder"""

    def __init__(self, d_model, max_seq_len=500):
        super().__init__()
        _validate_even_d_model(
            d_model,
            "d_model must be even for sinusoidal positional encoding",
        )

        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.encoding = torch.zeros(max_seq_len, d_model)
        self.encoding.requires_grad = False

        pos = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(dim=1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(math.log(10000.0) / d_model)
        )

        self.encoding[:, 0::2] = torch.sin(pos * div_term)
        self.encoding[:, 1::2] = torch.cos(pos * div_term)

    def forward(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum {self.max_seq_len}")
        return self.encoding[:seq_len, :]


class CircularPositionalEncoder(nn.Module):
    """
    Strict circular positional encoding for agent identities.

    For M agents, positions are mapped to angles φ_m = 2π·m/M and encoded as
    [sin(kφ), cos(kφ)] for integer k=1..d_model/2.

    This is strictly periodic on the circle and does not impose a max_seq_len cap.
    """

    def __init__(self, d_model: int):
        super().__init__()
        _validate_even_d_model(
            d_model,
            "d_model must be even for circular positional encoding",
        )
        self.d_model = int(d_model)

    def forward(
        self,
        seq_len: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if seq_len <= 0:
            raise ValueError(f"Sequence length must be positive, got {seq_len}")

        device, dtype = _resolve_device_dtype(device=device, dtype=dtype)

        m = torch.arange(seq_len, device=device, dtype=torch.float32)
        phi = (2.0 * math.pi) * m / float(seq_len)

        harmonic_count = self.d_model // 2
        k = torch.arange(1, harmonic_count + 1, device=device, dtype=torch.float32)
        angles = phi.unsqueeze(1) * k.unsqueeze(0)

        pe = torch.empty((seq_len, self.d_model), device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        return pe.to(dtype=dtype)
