"""Batch data processing utilities."""
from __future__ import annotations

import numpy as np
import torch


def _reshape_repeated_batch(
    repeated: np.ndarray | torch.Tensor,
    num_nodes: int,
    feature_dim: int,
):
    return repeated.reshape(-1, num_nodes, feature_dim)


def _batch_shape(arr: np.ndarray | torch.Tensor) -> tuple[int, int]:
    return arr.shape[1], arr.shape[-1]


def _repeat_torch_batch_adjacent(
    arr: torch.Tensor,
    repeat: int,
    num_nodes: int,
    feature_dim: int,
) -> torch.Tensor:
    expanded = arr.unsqueeze(1)
    repeated = expanded.repeat(1, repeat, 1, 1)
    return _reshape_repeated_batch(repeated, num_nodes, feature_dim)


def _repeat_numpy_batch_adjacent(
    arr: np.ndarray,
    repeat: int,
    num_nodes: int,
    feature_dim: int,
) -> np.ndarray:
    expanded = arr[:, None]
    repeated = np.repeat(expanded, repeats=repeat, axis=1)
    return _reshape_repeated_batch(repeated, num_nodes, feature_dim)


def repeat_batch_adjacent(arr: np.ndarray | torch.Tensor, repeat: int):
    """Repeat batch entries and interleave them adjacent to each other."""
    num_nodes, feature_dim = _batch_shape(arr)
    if isinstance(arr, torch.Tensor):
        return _repeat_torch_batch_adjacent(arr, repeat, num_nodes, feature_dim)

    return _repeat_numpy_batch_adjacent(arr, repeat, num_nodes, feature_dim)
