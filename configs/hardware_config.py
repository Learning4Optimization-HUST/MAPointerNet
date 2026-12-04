"""Hardware, precision, and performance settings."""

from dataclasses import dataclass


def _resolve_device_name(*, use_gpu: bool, cuda_id: int) -> str:
    if use_gpu:
        return f"cuda:{cuda_id}"
    return "cpu"


@dataclass
class HardwareConfig:
    """Hardware and runtime settings."""

    use_gpu: bool = True
    """Whether to use a GPU."""

    cuda_id: int = 0
    """CUDA device ID."""

    use_tf32: bool = True
    """Whether to enable TF32."""

    amp_dtype: str = "bf16"
    """Automatic mixed precision dtype: `fp16`, `bf16`, or `fp32`."""

    amp_enabled: bool = True
    """Whether to enable automatic mixed precision."""

    gradient_checkpointing: bool = False
    """Whether to enable gradient checkpointing."""

    use_sdpa_cross_attention: bool = True
    """Whether to enable the SDPA fast path for cross-attention."""

    use_fused_adamw: bool = False
    """Whether to prefer fused AdamW on CUDA when available."""

    def get_device_info(self) -> dict:
        """Return a short summary of device settings."""
        return {
            "use_gpu": self.use_gpu,
            "cuda_id": self.cuda_id,
            "amp_dtype": self.amp_dtype,
            "amp_enabled": self.amp_enabled,
            "tf32": self.use_tf32,
            "gradient_checkpointing": self.gradient_checkpointing,
            "use_sdpa_cross_attention": self.use_sdpa_cross_attention,
            "use_fused_adamw": self.use_fused_adamw,
        }

    @property
    def device(self) -> str:
        """Return the configured device string."""
        return _resolve_device_name(use_gpu=self.use_gpu, cuda_id=self.cuda_id)
