"""Tensor conversion utilities.

This module provides common tensor operations used throughout the codebase,
including conversion, shape manipulation, and sanitization.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor


def _expand_leading_dim(data: torch.Tensor | np.ndarray):
    if isinstance(data, torch.Tensor):
        return data.unsqueeze(0)
    return np.expand_dims(data, axis=0)


def _squeeze_leading_dim(data: torch.Tensor | np.ndarray):
    if isinstance(data, torch.Tensor):
        return data.squeeze(0)
    return np.squeeze(data, axis=0)


def _to_target_shape_dim(data: torch.Tensor | np.ndarray, target_shape_dim: int | None = None):
    if target_shape_dim is None:
        return data
    if not isinstance(target_shape_dim, int):
        raise TypeError("target_shape_dim must be int or None")
    if not isinstance(data, (torch.Tensor, np.ndarray)):
        raise TypeError("data must be torch.Tensor or np.ndarray")
    res = data
    if target_shape_dim != len(res.shape):
        shape_dim = len(res.shape)
        while shape_dim < target_shape_dim:
            res = _expand_leading_dim(res)
            shape_dim = len(res.shape)
        while shape_dim > target_shape_dim and res.shape[0] == 1:
            res = _squeeze_leading_dim(res)
            shape_dim = len(res.shape)
    return res


def _convert_one_tensor(
    data: Any,
    dtype: torch.dtype,
    target_device: torch.device,
    target_shape_dim: int | None,
):
    if isinstance(data, torch.Tensor):
        tensor_data = _to_target_shape_dim(data, target_shape_dim)
        if tensor_data.device != target_device:
            tensor_data = tensor_data.to(target_device)
        return tensor_data

    tensor_data = torch.tensor(data, dtype=dtype, device=target_device)
    return _to_target_shape_dim(tensor_data, target_shape_dim)


def _convert_tensor(
    data: Any,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    target_shape_dim: int | None = None,
):
    iter_data = data
    to_iter = False
    if not isinstance(data, (tuple, list)):
        iter_data = [data]
        to_iter = True

    target_device = torch.device(device)
    for idx, item in enumerate(iter_data):
        iter_data[idx] = _convert_one_tensor(item, dtype, target_device, target_shape_dim)

    return iter_data[0] if to_iter else iter_data


# =============================================================================
# Tensor Sanitization Utilities
# =============================================================================


def sanitize_tensor(
    tensor: Tensor,
    nan_val: float = 0.0,
    posinf_val: float = 0.0,
    neginf_val: float = 0.0,
) -> Tensor:
    """Replace NaN/Inf values in a tensor with specified values.

    This is a common operation throughout the codebase to handle numerical
    stability issues in log probabilities and attention scores.

    Args:
        tensor: Input tensor that may contain NaN or Inf values.
        nan_val: Value to replace NaN with (default: 0.0).
        posinf_val: Value to replace positive infinity with (default: 0.0).
        neginf_val: Value to replace negative infinity with (default: 0.0).

    Returns:
        Tensor with NaN/Inf values replaced by specified values.

    Example:
        >>> import torch
        >>> x = torch.tensor([1.0, float('nan'), float('inf'), -float('inf')])
        >>> sanitize_tensor(x)
        tensor([1., 0., 0., 0.])
    """
    return torch.nan_to_num(tensor, nan=nan_val, posinf=posinf_val, neginf=neginf_val)


def invert_mask(mask: Tensor) -> Tensor:
    """Invert a boolean mask.

    This is used to convert between environment and model mask conventions:
    - Environment: True means available/valid
    - Model: True means unavailable/invalid

    Args:
        mask: Boolean tensor to invert.

    Returns:
        Inverted boolean tensor.

    Example:
        >>> import torch
        >>> mask = torch.tensor([True, False, True])
        >>> invert_mask(mask)
        tensor([False, True, False])
    """
    return ~mask


def prepare_model_masks(env_masks: Tensor) -> Tensor:
    """Convert environment masks to model format.

    Environment uses mask=True for available cities, while the model expects
    mask=True for unavailable cities. This function handles the conversion.

    Args:
        env_masks: Boolean tensor from environment (True = available).

    Returns:
        Boolean tensor in model format (True = unavailable).

    Example:
        >>> import torch
        >>> env_mask = torch.tensor([True, False, True])  # Cities 0,2 available
        >>> prepare_model_masks(env_mask)
        tensor([False, True, False])  # Cities 0,2 not masked
    """
    return invert_mask(env_masks)
