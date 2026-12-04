"""Environment and task settings for MTSP."""

from dataclasses import dataclass, field
from typing import List

from configs.constants import DEFAULT_AGENT_NUM, DEFAULT_CITY_NUM


def _env_info_summary(config: "EnvConfig") -> dict:
    return {
        "agent_num": config.agent_num,
        "fixed_agent_num": config.fixed_agent_num,
        "city_num": config.city_num,
        "use_conflict_model": config.use_conflict_model,
        "conflict_resolution_mode": config.conflict_resolution_mode,
    }


@dataclass
class EnvConfig:
    """Environment settings for MTSP."""

    agent_num: int = DEFAULT_AGENT_NUM
    """Default number of agents."""

    fixed_agent_num: bool = False
    """Whether to keep the number of agents fixed."""

    agent_num_min: int = 2
    """Minimum number of agents when `fixed_agent_num` is disabled."""

    agent_num_sampler_k: float = 1.0
    """Sampling slope for the agent-count sampler."""

    use_conflict_model: bool = True
    """Whether to resolve collisions when multiple agents choose one city."""

    conflict_resolution_mode: str = "attention"
    """Conflict resolution mode: `attention`, `parco_priority`, or `random`."""

    max_agent_num: int = 10
    """Maximum number of agents used for dataset padding."""

    city_num: int = DEFAULT_CITY_NUM
    """Number of cities."""

    random_city_num: bool = False
    """Whether to randomize the city count."""

    repeat_times: int = 1
    """Repeat factor applied to generated data."""

    augment: bool = True
    """Whether to enable 8-fold data augmentation."""

    eval_agent_nums: List[int] = field(default_factory=lambda: [3, 5, 7, 10])
    """Agent counts used during evaluation."""

    eval_city_num: int = DEFAULT_CITY_NUM
    """City count used during evaluation."""

    @property
    def augment_factor(self) -> int:
        """Return the effective augmentation multiplier."""
        if isinstance(self.augment, bool):
            return 8 if self.augment else 1
        if isinstance(self.augment, int):
            return self.augment
        return 8 if bool(self.augment) else 1

    def get_env_info(self) -> dict:
        """Return a short summary of environment settings."""
        info = _env_info_summary(self)
        info["augment_factor"] = self.augment_factor
        return info
