"""
Precision utilities for AMP training with fp16/bf16/fp32 support.

This module provides tools for managing training precision, including:
- Dtype conversion between string and torch.dtype
- Hardware capability detection
- Automatic precision degradation on numerical instability
- GradScaler management for different dtypes
"""

from typing import Literal, Optional
import torch

PrecisionType = Literal["fp16", "bf16", "fp32"]
_DTYPE_BY_NAME = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def get_torch_dtype(dtype_str: PrecisionType) -> torch.dtype:
    """Convert string dtype to torch.dtype.

    Args:
        dtype_str: String representation of dtype ("fp16", "bf16", "fp32")

    Returns:
        Corresponding torch.dtype

    Examples:
        >>> get_torch_dtype("fp16")
        torch.float16
        >>> get_torch_dtype("bf16")
        torch.bfloat16
    """
    return _DTYPE_BY_NAME.get(dtype_str, torch.bfloat16)


def _get_cuda_capability_major(device: Optional[torch.device] = None) -> Optional[int]:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability(device)[0]


def supports_fp16(device: Optional[torch.device] = None) -> bool:
    """Check if GPU supports native fp16.

    Native fp16 support requires compute capability 7.0+ (Volta, Turing, Ampere, etc.).

    Args:
        device: Device to check. If None, checks current CUDA device.

    Returns:
        True if device supports native fp16, False otherwise

    Examples:
        >>> supports_fp16()
        True  # On V100, A100, RTX 20/30/40 series, etc.
        >>> supports_fp16()
        False  # On older GPUs or CPU
    """
    capability_major = _get_cuda_capability_major(device)
    return capability_major is not None and capability_major >= 7


def get_recommended_dtype() -> PrecisionType:
    """Get recommended dtype based on hardware.

    Returns:
        Recommended dtype string: "bf16" for Ampere+, "fp16" for Volta/Turing,
        "fp32" for older GPUs or CPU

    Examples:
        >>> get_recommended_dtype()
        'bf16'  # On A100, RTX 30/40 series
        >>> get_recommended_dtype()
        'fp16'  # On V100, RTX 20 series
        >>> get_recommended_dtype()
        'fp32'  # On CPU or older GPUs
    """
    capability_major = _get_cuda_capability_major()
    if capability_major is None:
        return "fp32"
    if capability_major >= 8:
        return "bf16"
    if capability_major >= 7:
        return "fp16"
    return "fp32"


class PrecisionManager:
    """Manage training precision with automatic degradation.

    This class handles:
    - Automatic mixed precision (AMP) context management
    - GradScaler creation and management
    - Numerical stability detection
    - Automatic degradation to fp32 on instability

    Args:
        dtype_str: Precision type ("fp16", "bf16", "fp32")
        enabled: Whether to enable AMP
        device: Device to use for training
        max_nan_tolerance: Maximum consecutive NaN/Inf before degradation

    Examples:
        >>> manager = PrecisionManager("fp16", enabled=True, device=torch.device("cuda"))
        >>> with manager.get_autocast_context():
        ...     loss = model(input)
        >>> if manager.check_numerical_stability(loss):
        ...     scaler = manager.get_grad_scaler()
        ...     scaler.scale(loss).backward()
    """

    def __init__(
        self,
        dtype_str: PrecisionType = "bf16",
        enabled: bool = True,
        device: torch.device = torch.device("cuda"),
        max_nan_tolerance: int = 5
    ):
        self.enabled = enabled and device.type == "cuda"
        self.device = device
        self.dtype_str = dtype_str
        self.dtype = get_torch_dtype(dtype_str)
        self.max_nan_tolerance = max_nan_tolerance

        if self.enabled and self._is_fp16_requested(dtype_str) and not supports_fp16(device):
            print("Warning: FP16 not supported on this GPU, falling back to bf16")
            self.dtype = torch.bfloat16
            self.dtype_str = "bf16"

        self.degraded_to_fp32 = False
        self.nan_count = 0
        self._grad_scaler = self._make_grad_scaler(enabled=self.dtype == torch.float16)

        if self.enabled:
            print(f"PrecisionManager initialized: dtype={self.dtype_str}, enabled={self.enabled}")
            if self._is_fp16_requested(dtype_str) and not supports_fp16():
                capability = torch.cuda.get_device_capability(device) if torch.cuda.is_available() else (0, 0)
                print(f"  GPU compute capability: {capability}, requires 7.0+ for fp16")

    def _make_grad_scaler(self, *, enabled: bool) -> torch.GradScaler:
        return torch.GradScaler(enabled=enabled)

    def _is_fp16_requested(self, dtype_str: str) -> bool:
        return dtype_str == "fp16"

    def _current_dtype_name(self) -> str:
        if self.degraded_to_fp32:
            return "fp32 (degraded)"
        return self.dtype_str

    def get_autocast_context(self):
        """Get autocast context for training.

        Returns:
            torch.autocast context manager with appropriate dtype

        Note:
            If degraded_to_fp32 is True, uses fp32 regardless of initial dtype
        """
        if not self.enabled:
            return torch.autocast(
                device_type=self.device.type,
                dtype=torch.float32,
                enabled=False
            )

        actual_dtype = torch.float32 if self.degraded_to_fp32 else self.dtype
        return torch.autocast(
            device_type=self.device.type,
            dtype=actual_dtype,
            enabled=self.enabled
        )

    def check_numerical_stability(self, loss: torch.Tensor) -> bool:
        """Check for NaN/Inf and trigger degradation if needed.

        Args:
            loss: Loss tensor to check

        Returns:
            True if loss is finite (stable), False if NaN/Inf detected

        Note:
            After max_nan_tolerance consecutive NaN/Inf detections,
            automatically degrades to fp32 precision
        """
        if self._is_loss_finite(loss):
            if self.nan_count > 0:
                self.nan_count -= 1
            return True

        self.nan_count += 1
        print(f"Warning: NaN/Inf detected in loss (count: {self.nan_count}/{self.max_nan_tolerance})")
        if self.nan_count >= self.max_nan_tolerance and not self.degraded_to_fp32:
            print("Numerical instability detected, degrading to FP32")
            self.degraded_to_fp32 = True
        return False

    def _is_loss_finite(self, loss: torch.Tensor) -> bool:
        return torch.isfinite(loss)

    def get_grad_scaler(self) -> torch.GradScaler:
        """Get GradScaler instance.

        Returns:
            The GradScaler instance created during initialization

        Note:
            - fp16: GradScaler enabled (required for numerical stability)
            - bf16/fp32: GradScaler disabled (not needed)
            - degraded: GradScaler temporarily disabled (but instance persists)
            - The same scaler instance is used throughout the entire training
        """
        if self.degraded_to_fp32:
            return self._make_grad_scaler(enabled=False)
        return self._grad_scaler

    def get_status(self) -> dict:
        """Get current precision status.

        Returns:
            Dictionary with current precision state including:
            - dtype: Current precision type
            - enabled: Whether AMP is enabled
            - degraded: Whether degraded to fp32
            - nan_count: Current NaN/Inf count
        """
        return {
            "dtype": self._current_dtype_name(),
            "enabled": self.enabled,
            "degraded": self.degraded_to_fp32,
            "nan_count": self.nan_count,
        }

    def reset_degradation(self) -> None:
        """Reset degradation state.

        This allows recovering from fp32 degradation if desired.
        Use with caution - numerical instability may reoccur.
        """
        self.degraded_to_fp32 = False
        self.nan_count = 0
        print("PrecisionManager degradation reset")

    def __repr__(self) -> str:
        status = self.get_status()
        return (
            f"PrecisionManager(dtype={status['dtype']}, "
            f"enabled={status['enabled']}, "
            f"degraded={status['degraded']}, "
            f"nan_count={status['nan_count']})"
        )
