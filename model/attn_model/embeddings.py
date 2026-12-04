from typing import Literal

import torch
import torch.nn as nn

from model.attn_model.position_encoder import (
    CircularPositionalEncoder,
    PositionalEncoder,
    RotationBasedPE,
)


def _position_encoder_for_type(pe_type, embed_dim: int):
    if pe_type in (None, "None"):
        return None
    if pe_type == "RoPE":
        return RotationBasedPE(embed_dim)
    if pe_type == "SinPE":
        return PositionalEncoder(embed_dim)
    if pe_type == "CircPE":
        return CircularPositionalEncoder(embed_dim)
    raise NotImplementedError


def _align_graph_embed(graph_embed: torch.Tensor, n_agents: int) -> torch.Tensor:
    if graph_embed.size(1) == n_agents:
        return graph_embed
    return graph_embed.expand(-1, n_agents, -1)


def _validate_embedding_dims(*, hidden_dim: int, embed_dim: int) -> None:
    if embed_dim <= 0:
        raise ValueError("embed_dim must be positive")
    if hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")


class CityEmbedding(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
    ) -> None:
        super().__init__()
        self.net = nn.Linear(input_dim, embed_dim)
        self.depot_type_emb = nn.Embedding(1, embed_dim)

    def forward(self, loc: torch.Tensor) -> torch.Tensor:
        x = self.net(loc)
        x[:, 0, :] = x[:, 0, :] + self.depot_type_emb.weight[0]
        return x


class IdentityEmbedding(nn.Module):
    def __init__(self, input_dim, hidden_dim, embed_dim, pe_type):
        super().__init__()
        _validate_embedding_dims(hidden_dim=hidden_dim, embed_dim=embed_dim)
        self.pe_type = pe_type
        self.position_encoder = _position_encoder_for_type(pe_type, embed_dim)

    def forward(self, embed: torch.Tensor, n_agents: int):
        if embed.dim() == 3:
            assert embed.size(1) == 1
            embed_1 = embed
            embed_0 = embed.squeeze(1)
        else:
            embed_0 = embed
            embed_1 = embed.unsqueeze(1)

        if self.pe_type == "SinPE":
            pe = self.position_encoder(n_agents).to(
                device=embed_1.device,
                dtype=embed_1.dtype,
            )
            return embed_1 + pe.unsqueeze(0)
        if self.pe_type == "CircPE":
            pe = self.position_encoder(
                n_agents,
                device=embed_1.device,
                dtype=embed_1.dtype,
            )
            return embed_1 + pe.unsqueeze(0)
        if self.pe_type == "RoPE":
            return self.position_encoder(embed_0, n_agents)
        return embed_1.expand(-1, n_agents, -1)


class StayEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
    ) -> None:
        super().__init__()
        self.stay_embed = nn.Parameter(torch.randn(1, 1, embed_dim))

    def forward(self, batch_size):
        return self.stay_embed.expand(batch_size, -1, -1)


class StaticEmbedding(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        embed_dim: int,
        include_stay_embed: bool = False,
        pe_type: Literal["RoPE", "SinPE", "CircPE", "None"] | None = None,
    ) -> None:
        super().__init__()
        self.include_stay_embed = include_stay_embed
        self.pe_type = pe_type

        self.city_embed_layer = CityEmbedding(
            input_dim=input_dim,
            embed_dim=embed_dim,
        )

        self.stay_embed_layer = None
        if self.include_stay_embed:
            self.stay_embed_layer = StayEmbedding(embed_dim=embed_dim)

        self.identity_embed_layer = IdentityEmbedding(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            pe_type=pe_type,
        )

    def forward(self, city, n_agents):
        batch_size = city.size(0)
        city_embed = self.city_embed_layer(city)
        stay_embed = (
            self.stay_embed_layer(batch_size=batch_size)
            if self.include_stay_embed
            else None
        )
        depot_embed = city_embed[:, :1]
        identity_embed = self.identity_embed_layer(depot_embed, n_agents)
        return city_embed, stay_embed, identity_embed


class AgentEmbedding(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        embed_dim: int,
    ) -> None:
        super().__init__()
        _validate_embedding_dims(hidden_dim=hidden_dim, embed_dim=embed_dim)

        self.embed_dim = embed_dim
        self.input_dim = input_dim
        self.salesman_embed = nn.Sequential(nn.Linear(input_dim, embed_dim))
        self.context_fusion = nn.Sequential(nn.Linear(embed_dim * 4, embed_dim))

    def forward(
        self,
        agent_state: torch.Tensor,
        graph_embed: torch.Tensor,
        identity_embed: torch.Tensor,
        cur_pos_embed: torch.Tensor,
    ) -> torch.Tensor:
        agent_num = agent_state.shape[1]
        salesman_embed = self.salesman_embed(agent_state)
        graph_embed = _align_graph_embed(graph_embed, agent_num)
        ctx_feat = torch.cat(
            [identity_embed, cur_pos_embed, graph_embed, salesman_embed],
            dim=-1,
        )
        return self.context_fusion(ctx_feat)
