"""Random seed utilities."""

import random
from typing import Any, Dict, Optional

import numpy as np
import torch


RngState = Dict[str, Any]


def _seed_host_generators(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _seed_cuda_generators(seed: int) -> None:
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    _seed_host_generators(seed)
    _seed_cuda_generators(seed)

    # For deterministic runs, configure cuDNN flags in the caller.


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _get_cuda_rng_state() -> Optional[Any]:
    if _cuda_available():
        return torch.cuda.get_rng_state_all()
    return None


def _base_rng_state() -> RngState:
    return {
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
    }


def get_rng_state() -> RngState:
    """Capture RNG state for random, numpy, and torch (including CUDA)."""
    state: RngState = _base_rng_state()
    cuda_state = _get_cuda_rng_state()
    if cuda_state is not None:
        state["cuda"] = cuda_state
    return state


def _restore_cuda_rng_state(cuda_state: Optional[Any]) -> None:
    if cuda_state is not None and _cuda_available():
        torch.cuda.set_rng_state_all(cuda_state)


def _restore_base_rng_state(state: RngState) -> None:
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])


def set_rng_state(state: RngState) -> None:
    """Restore RNG state captured by get_rng_state."""
    _restore_base_rng_state(state)
    _restore_cuda_rng_state(state.get("cuda"))
