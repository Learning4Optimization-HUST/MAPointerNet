"""Sampling utilities."""
from typing import Callable

import random

import numpy as np


Sampler = Callable[[], int | np.integer]


def _upper_exclusive(high: int) -> int:
    return high + 1


def _inclusive_values(low: int, high: int) -> np.ndarray:
    return np.arange(low, _upper_exclusive(high))


def _linear_probabilities(weight_count: int, k: float) -> np.ndarray:
    linear_weights = np.linspace(k, 1, weight_count)
    return linear_weights / linear_weights.sum()


def create_linear_sampler(low: int, high: int, k: float = 1.0) -> Sampler:
    """Create a linear-decay sampler with P(low) = k * P(high)."""
    values = _inclusive_values(low, high)
    probabilities = _linear_probabilities(len(values), k)

    def sampler() -> int | np.integer:
        return np.random.choice(values, p=probabilities)

    return sampler


def triangular_sampler(low: int, high: int) -> int:
    """Sample from a triangular distribution biased toward low."""
    return int(np.floor(random.triangular(low, _upper_exclusive(high), low)))


def uniform_sampler(low: int, high: int) -> int | np.integer:
    """Sample uniformly from [low, high]."""
    return np.random.randint(low, _upper_exclusive(high))
