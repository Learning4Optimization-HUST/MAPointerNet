"""Evaluation configuration dataclasses for MTSP."""

import argparse
from dataclasses import dataclass
from typing import List, Optional

from configs.env_config import EnvConfig
from configs.hardware_config import HardwareConfig
from configs.model_config import ModelConfig


@dataclass
class EvalSpecificConfig:
    """Evaluation-only settings."""

    model_dir: str = "checkpoints"
    """Model directory."""

    agent_id: int = 0
    """Agent ID."""

    model_name: str = "MAPointerNet"
    """Model name."""

    action_mode: str = "greedy"
    """Evaluation action mode: `greedy` or `sample`."""

    eval_size: int = 10
    """Number of graphs per evaluation block."""

    sample_times: int = 16
    """Number of repeated runs in sampling mode."""

    eval_batch_size: int = 100
    """Evaluation batch size."""

    eval_seed: int = 3333
    """Evaluation data seed."""

    seed: int = 1234
    """Sampling seed."""

    store_trajectory: bool = False
    """Whether to store full trajectories."""


@dataclass
class EvalConfig(ModelConfig, EnvConfig, HardwareConfig, EvalSpecificConfig):
    """Complete evaluation configuration."""

    @classmethod
    def _kwargs_from_source(
        cls,
        source,
        *,
        apply_eval_city_override: bool = False,
    ) -> dict:
        """Extract known dataclass fields from a source object."""
        if isinstance(source, argparse.Namespace):
            items = vars(source).items()
        elif isinstance(source, dict):
            items = source.items()
        else:
            items = vars(source).items()

        kwargs = {k: v for k, v in items if k in cls.__dataclass_fields__}
        if apply_eval_city_override and "eval_city_num" in kwargs:
            kwargs["city_num"] = kwargs["eval_city_num"]
        return kwargs

    def __post_init__(self):
        """Run post-initialization hooks."""
        if self.city_num == self.eval_city_num:
            pass

    def get_eval_info(self) -> dict:
        """Return a short summary of evaluation settings."""
        return {
            "action_mode": self.action_mode,
            "eval_batch_size": self.eval_batch_size,
            "eval_seed": self.eval_seed,
            "seed": self.seed,
            "store_trajectory": self.store_trajectory,
            "eval_agent_nums": self.eval_agent_nums,
            "eval_city_num": self.eval_city_num,
            "eval_size": self.eval_size,
            "sample_times": self.sample_times,
            "device": self.device,
        }

    @classmethod
    def from_train_config(cls, train_config) -> "EvalConfig":
        """Create an evaluation config from a train config."""
        return cls(
            **cls._kwargs_from_source(
                train_config,
                apply_eval_city_override=True,
            )
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "EvalConfig":
        """Create an evaluation config from parsed CLI arguments."""
        return cls(**cls._kwargs_from_source(args))


def create_eval_config(
    agent_nums: Optional[List[int]] = None,
    city_num: int = 50,
    batch_size: int = 100,
    seed: int = 3333,
    action_mode: str = "greedy",
    eval_size: int = 10,
    sample_times: int = 16,
    use_gpu: bool = True,
    cuda_id: int = 0,
    **kwargs,
) -> EvalConfig:
    """Convenience helper for building an evaluation config."""
    if agent_nums is None:
        agent_nums = [3, 5, 7, 10]

    return EvalConfig(
        eval_agent_nums=agent_nums,
        eval_city_num=city_num,
        city_num=city_num,
        eval_batch_size=batch_size,
        eval_seed=seed,
        seed=seed,
        action_mode=action_mode,
        eval_size=eval_size,
        sample_times=sample_times,
        use_gpu=use_gpu,
        cuda_id=cuda_id,
        **kwargs,
    )
