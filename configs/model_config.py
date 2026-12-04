"""Shared model architecture settings for training and evaluation."""

from dataclasses import dataclass


def _model_info_summary(config: "ModelConfig") -> dict:
    return {
        "embed_dim": config.embed_dim,
        "encoder_layers": config.city_encoder_num_layers,
        "decoder_layers": config.action_decoder_num_layers,
        "norm_type": config.norm_type,
        "pe_type": config.pe_type,
    }


@dataclass
class ModelConfig:
    """Neural network architecture settings."""

    norm_type: str = "layer"
    """Normalization type: `layer`, `batch`, `rms`, `instance`, or `none`."""

    res_type: str = "layerscale"
    """Residual connection type: `plain`, `layerscale`, or `gate`."""

    pe_type: str = "CircPE"
    """Positional encoding type: `None`, `RoPE`, `SinPE`, or `CircPE`."""

    embed_dim: int = 128
    """Embedding dimension."""

    dropout: float = 0.0
    """Dropout rate."""

    agent_dim: int = 13
    """Agent feature dimension after removing the position index."""

    hidden_dim: int = 512
    """Shared hidden dimension for the City Encoder and Action Decoder."""

    city_encoder_num_layers: int = 3
    """Number of City Encoder layers."""

    city_encoder_num_heads: int = 8
    """Number of City Encoder attention heads."""

    action_decoder_num_layers: int = 1
    """Number of Action Decoder layers."""

    action_decoder_num_heads: int = 8
    """Number of Action Decoder attention heads."""

    include_stay_up_embed: bool = True
    """Whether to include the stay-up token embedding."""

    use_pos_embed: bool = True
    """Whether to use positional encoding."""

    tanh_clip_init: float = 10.0
    """Initial `tanh` clipping value."""

    tanh_clip_max: float = 10.0
    """Maximum `tanh` clipping value."""

    def get_model_info(self) -> dict:
        """Return a short summary of model settings."""
        return _model_info_summary(self)
