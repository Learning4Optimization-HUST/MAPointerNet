"""Training configuration dataclasses for the MTSP project."""
import argparse
from dataclasses import dataclass
from typing import Optional

from configs.model_config import ModelConfig
from configs.env_config import EnvConfig
from configs.hardware_config import HardwareConfig
from configs.eval_config import EvalSpecificConfig


@dataclass
class TrainingSpecificConfig:
    """Training-only settings."""

    lr: float = 5.0e-4
    """Initial learning rate."""

    lr_min: float = 1e-5
    """Lower bound used by the learning rate scheduler."""

    lr_decay: float = 0.97
    """Per-epoch multiplicative learning rate decay."""

    use_lr_scheduler: bool = True
    """Whether to decay the learning rate each epoch."""

    reset_lr_on_load: bool = False
    """Whether to reset the learning rate when loading a checkpoint."""

    grad_max_norm: float = 0.5
    """Gradient clipping max norm."""

    batch_size: int = 512
    """Training batch size."""

    epoch_size: int = 1280000
    """Number of samples per epoch."""

    n_epoch: int = 100
    """Number of training epochs."""

    entropy_coef: float = 2e-2
    """Entropy regularization coefficient."""

    use_move_rl: bool = True
    """Whether to enable REINFORCE on the move gate."""

    move_rl_coef: float = 1.0
    """Loss weight for move-gate REINFORCE."""

    use_move_entropy: bool = True
    """Whether to regularize move-gate entropy."""

    move_entropy_coef: float = 2e-2
    """Entropy coefficient for the move gate."""

    use_entropy_loss: bool = True
    """Whether to include entropy loss."""

    use_entropy_coef_anneal: bool = True
    """Whether to cosine-anneal both action and move entropy coefficients."""

    entropy_coef_final: float = 1e-3
    """Final action entropy coefficient."""

    move_entropy_coef_final: float = 1e-3
    """Final move entropy coefficient."""

    use_step_penalty: bool = False
    """Whether to apply a step penalty to the team reward."""

    step_penalty_base: float = 1e-4
    """Base step-penalty coefficient for the action branch."""

    move_step_penalty_base: Optional[float] = 3e-4
    """Base step-penalty coefficient for the move branch."""

    use_action_step_penalty: Optional[bool] = True
    """Whether to apply a step penalty to the action branch."""

    use_move_step_penalty: Optional[bool] = True
    """Whether to apply a step penalty to the move branch."""

    step_advantage_weight: float = 0.0
    """Weight applied to step advantage in the action branch."""

    move_step_advantage_weight: float = 0.0
    """Weight applied to step advantage in the move branch."""

    advantage_norm_mode: str = "zscore"
    """Advantage normalization mode: `center`, `zscore`, or `relative`."""

    pg_divide_by_finished_step: bool = True
    """Whether to average policy-gradient logp by `finished_step`."""

    advantage_scale: float = 1.0
    """Scale applied after advantage normalization."""

    advantage_clip_abs: float = 0.0
    """Absolute clip applied after advantage normalization."""

    advantage_zscore_std_floor: float = 0.0
    """Lower bound for the z-score denominator."""

    use_joint_action_logp: bool = False
    """Whether to sum action log probabilities over all agents."""

    use_joint_action_entropy: bool = False
    """Whether to sum action entropy over all agents."""

@dataclass
class LoggingConfig:
    """Logging, checkpoint, and experiment metadata settings."""

    model_dir: str = "checkpoints"
    """Directory used for checkpoints."""

    agent_id: int = 0
    """Agent ID used to distinguish runs."""

    model_name: str = "MAPointerNet"
    """Model name used in checkpoints and logging."""

    description: str = ""
    """Free-form run description."""

    eval_interval: int = 500
    """Evaluation interval in steps."""

    save_model_interval: int = 1000
    """Checkpoint interval in steps."""

    log_interval: int = 10
    """Logging interval in steps."""

    seed: int = 1234
    """Random seed."""


@dataclass
class TrainConfig(
    ModelConfig,
    EnvConfig,
    HardwareConfig,
    TrainingSpecificConfig,
    EvalSpecificConfig,
    LoggingConfig,
):
    """Complete training configuration.

    Example:
        >>> config = TrainConfig(agent_num=5, lr=1e-3)
        >>> print(config.embed_dim)  # From ModelConfig
        128
        >>> print(config.augment_factor)  # From EnvConfig
        8
    """

    @classmethod
    def _kwargs_from_source(cls, source) -> dict:
        """Extract known dataclass fields and ignore extra inputs."""
        if isinstance(source, argparse.Namespace):
            items = vars(source).items()
        elif isinstance(source, dict):
            items = source.items()
        else:
            raise TypeError(
                "source must be an argparse.Namespace or dict, "
                f"got {type(source).__name__}"
            )
        return {k: v for k, v in items if k in cls.__dataclass_fields__}

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "TrainConfig":
        """Create a config from parsed CLI arguments."""
        return cls(**cls._kwargs_from_source(args))

    @classmethod
    def from_dict(cls, config_dict: dict) -> "TrainConfig":
        """Create a config from a dictionary."""
        return cls(**cls._kwargs_from_source(config_dict))

    def to_dict(self) -> dict:
        """Convert the config to a dictionary."""
        return {k: v for k, v in self.__dict__.items()}

    def get_train_info(self) -> dict:
        """Return a short summary of training settings."""
        return {
            "use_conflict_model": self.use_conflict_model,
            "batch_size": self.batch_size,
            "lr": self.lr,
        }

    def get_config_summary(self) -> dict:
        """Return a combined summary across config groups."""
        return {
            **self.get_model_info(),
            **self.get_env_info(),
            **self.get_device_info(),
            **self.get_train_info(),
        }

    def to_eval_config(self) -> "EvalConfig":
        """Create the matching evaluation config."""
        from configs.eval_config import EvalConfig

        eval_fields = EvalConfig.__dataclass_fields__.keys()
        kwargs = {k: getattr(self, k) for k in eval_fields if hasattr(self, k)}

        # Evaluation uses eval_city_num as the effective city count.
        kwargs['city_num'] = self.eval_city_num

        return EvalConfig(**kwargs)


def get_train_config(
    parser: Optional["argparse.ArgumentParser"] = None,
    argv: Optional[list[str]] = None,
) -> "TrainConfig":
    """Backward-compatible entry point for building TrainConfig from CLI args.

    The canonical implementation lives in `configs/cli_args.py`, but some trainers
    import it from `configs.train_config`. This wrapper avoids a hard import-time
    dependency to prevent circular imports.
    """
    from configs.cli_args import get_train_config as _get_train_config

    return _get_train_config(parser=parser, argv=argv)


# Re-export CLI helpers for backward compatibility.
from configs.cli_args import add_train_args, get_cli_alias_map
