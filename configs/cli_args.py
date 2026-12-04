"""CLI argument registration helpers for training and evaluation."""
import argparse
from typing import Optional

from configs.train_config import TrainConfig


_CLI_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    # Task/problem naming aliases (backward compatible)
    "city_num": ("cities",),
    "agent_num": ("salesmen",),
    "agent_num_min": ("salesmen_min",),
    # Training schedule aliases
    "batch_size": ("train_batch_size",),
    "epoch_size": ("steps_per_epoch",),
    "n_epoch": ("epochs",),
    # Hardware aliases
    "cuda_id": ("gpu_id",),
    # Evaluation aliases
    "eval_batch_size": ("eval_batch",),
}


def _flags_for(canonical_name: str) -> tuple[str, ...]:
    aliases = _CLI_ALIAS_MAP.get(canonical_name, ())
    return (f"--{canonical_name}", *(f"--{name}" for name in aliases))


def _help_with_alias(help_text: str, canonical_name: str) -> str:
    aliases = _CLI_ALIAS_MAP.get(canonical_name, ())
    if not aliases:
        return help_text
    alias_text = ", ".join(f"--{name}" for name in aliases)
    return f"{help_text} (aliases: {alias_text})"


def get_cli_alias_map() -> dict[str, list[str]]:
    """Return the CLI alias mapping for docs or debugging."""
    return {k: list(v) for k, v in _CLI_ALIAS_MAP.items()}


def _str2bool(value: object) -> bool:
    """Convert a string-like value to bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        raise argparse.ArgumentTypeError("Boolean value expected.")
    text = str(value).strip().lower()
    if text in ("1", "true", "t", "yes", "y"):
        return True
    if text in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def add_train_args(parser: argparse.ArgumentParser) -> None:
    """Register training arguments on an `ArgumentParser`."""

    model_group = parser.add_argument_group("Model Architecture")
    model_group.add_argument(
        "--norm_type", type=str, default="layer",
        choices=["layer", "batch", "rms", "instance", "none"],
        help="Normalization type"
    )
    model_group.add_argument(
        "--res_type", type=str, default="layerscale",
        choices=["plain", "layerscale", "gate"],
        help="Residual connection type"
    )
    model_group.add_argument(
        "--pe_type", type=str, default="CircPE",
        choices=["None", "RoPE", "SinPE", "CircPE"],
        help="Positional encoding type"
    )
    model_group.add_argument(
        "--embed_dim", type=int, default=128, help="Embedding dimension"
    )
    model_group.add_argument(
        "--hidden_dim", type=int, default=512, help="Hidden dimension"
    )
    model_group.add_argument(
        "--dropout", type=float, default=0.0, help="Dropout rate"
    )
    model_group.add_argument(
        "--agent_dim", type=int, default=13, help="Agent feature dimension"
    )
    model_group.add_argument(
        "--city_encoder_num_layers", type=int, default=3,
        help="Number of City Encoder layers"
    )
    model_group.add_argument(
        "--city_encoder_num_heads", type=int, default=8,
        help="Number of City Encoder attention heads"
    )
    model_group.add_argument(
        "--action_decoder_num_layers", type=int, default=1,
        help="Number of Action Decoder layers"
    )
    model_group.add_argument(
        "--action_decoder_num_heads", type=int, default=8,
        help="Number of Action Decoder attention heads"
    )
    model_group.add_argument(
        "--include_stay_up_embed", type=_str2bool, default=True,
        help="Include the stay-up token embedding"
    )
    model_group.add_argument(
        "--use_pos_embed", type=_str2bool, default=True,
        help="Use positional encoding"
    )
    model_group.add_argument(
        "--tanh_clip_init", type=float, default=10.0,
        help="Initial tanh clipping value"
    )
    model_group.add_argument(
        "--tanh_clip_max", type=float, default=10.0,
        help="Maximum tanh clipping value"
    )

    env_group = parser.add_argument_group("Environment & Task")
    env_group.add_argument(
        *_flags_for("agent_num"),
        dest="agent_num",
        type=int,
        default=10,
        help=_help_with_alias("Number of agents", "agent_num"),
    )
    env_group.add_argument(
        "--fixed_agent_num", type=_str2bool, default=False,
        help="Fix the number of agents"
    )
    env_group.add_argument(
        *_flags_for("agent_num_min"),
        dest="agent_num_min",
        type=int,
        default=2,
        help=_help_with_alias("Minimum number of agents", "agent_num_min"),
    )
    env_group.add_argument(
        "--agent_num_sampler_k", type=float, default=1.0,
        help="Agent-count sampling slope"
    )
    env_group.add_argument(
        "--use_conflict_model", type=_str2bool, default=True,
        help="Enable the conflict model"
    )
    env_group.add_argument(
        "--conflict_resolution_mode", type=str, default="attention",
        choices=["attention", "parco_priority", "random"],
        help="Conflict resolution mode: attention, parco_priority, or random (FreeRL only)"
    )
    env_group.add_argument(
        "--max_agent_num", type=int, default=10, help="Maximum number of agents"
    )
    env_group.add_argument(
        *_flags_for("city_num"),
        dest="city_num",
        type=int,
        default=50,
        help=_help_with_alias("Number of cities", "city_num"),
    )
    env_group.add_argument(
        "--random_city_num", type=_str2bool, default=False,
        help="Randomize the city count"
    )
    env_group.add_argument(
        "--repeat_times", type=int, default=1, help="Repeat factor"
    )
    env_group.add_argument(
        "--augment", action="store_true", default=True, help="Enable data augmentation"
    )
    env_group.add_argument(
        "--no-augment", action="store_false", dest="augment",
        help="Disable data augmentation"
    )

    train_group = parser.add_argument_group("Optimization & Schedule")
    train_group.add_argument("--lr", type=float, default=5.0e-4, help="Learning rate")
    train_group.add_argument(
        "--lr_min", type=float, default=1e-5, help="Minimum learning rate"
    )
    train_group.add_argument(
        "--lr_decay", type=float, default=0.97,
        help="Per-epoch learning rate decay"
    )
    train_group.add_argument(
        "--use_lr_scheduler", type=_str2bool, default=True,
        help="Enable the learning rate scheduler"
    )
    train_group.add_argument(
        "--reset_lr_on_load", type=_str2bool, default=False,
        help="Reset the learning rate when loading"
    )
    train_group.add_argument(
        "--grad_max_norm", type=float, default=0.5, help="Gradient clipping norm"
    )
    train_group.add_argument(
        *_flags_for("batch_size"),
        dest="batch_size",
        type=int,
        default=512,
        help=_help_with_alias("Training batch size", "batch_size"),
    )
    train_group.add_argument(
        *_flags_for("epoch_size"),
        dest="epoch_size",
        type=int,
        default=1280000,
        help=_help_with_alias("Samples per epoch", "epoch_size"),
    )
    train_group.add_argument(
        *_flags_for("n_epoch"),
        dest="n_epoch",
        type=int,
        default=100,
        help=_help_with_alias("Number of training epochs", "n_epoch"),
    )

    core_loss_group = parser.add_argument_group("Core RL Objective")
    core_loss_group.add_argument(
        "--entropy_coef", type=float, default=2e-2, help="Entropy coefficient"
    )
    core_loss_group.add_argument(
        "--use_entropy_loss", type=_str2bool, default=True, help="Include main-action entropy in the total loss"
    )
    core_loss_group.add_argument(
        "--use_joint_action_logp", type=_str2bool, default=False,
        help="Use joint action log probability summed over agents"
    )
    core_loss_group.add_argument(
        "--use_joint_action_entropy", type=_str2bool, default=False,
        help="Use joint action entropy summed over agents"
    )

    move_leader_group = parser.add_argument_group("Move Branch")
    move_leader_group.add_argument(
        "--use_move_rl", type=_str2bool, default=True,
        help="Enable move-gate REINFORCE"
    )
    move_leader_group.add_argument(
        "--move_rl_coef", type=float, default=1.0,
        help="Move-gate REINFORCE coefficient"
    )
    move_leader_group.add_argument(
        "--use_move_entropy", type=_str2bool, default=True,
        help="Enable move-gate entropy regularization"
    )
    move_leader_group.add_argument(
        "--move_entropy_coef", type=float, default=2e-2,
        help="Move-gate entropy coefficient"
    )

    adv_group = parser.add_argument_group("Advantage & Step")
    adv_group.add_argument(
        "--use_step_penalty", type=_str2bool, default=False, help="Enable step penalty"
    )
    adv_group.add_argument(
        "--step_penalty_base", type=float, default=1e-4,
        help="Base step-penalty coefficient"
    )
    adv_group.add_argument(
        "--move_step_penalty_base",
        type=float,
        default=3e-4,
        help="Base step-penalty coefficient for the move branch",
    )
    adv_group.add_argument(
        "--use_action_step_penalty",
        type=_str2bool,
        default=True,
        help="Enable step penalty for the action branch",
    )
    adv_group.add_argument(
        "--use_move_step_penalty",
        type=_str2bool,
        default=True,
        help="Enable step penalty for the move branch",
    )
    adv_group.add_argument(
        "--step_advantage_weight", type=float, default=0.0,
        help="Step advantage weight for the action branch"
    )
    adv_group.add_argument(
        "--move_step_advantage_weight", type=float, default=0.0,
        help="Step advantage weight for the move branch"
    )
    adv_group.add_argument(
        "--advantage_norm_mode", type=str, default="zscore",
        choices=["center", "zscore", "relative"], help="Advantage normalization mode"
    )
    adv_group.add_argument(
        "--pg_divide_by_finished_step", type=_str2bool, default=True,
        help="Average PG logp by finished_step"
    )
    adv_group.add_argument(
        "--advantage_scale", type=float, default=1.0,
        help="Scale after advantage normalization"
    )
    adv_group.add_argument(
        "--advantage_clip_abs", type=float, default=0.0,
        help="Absolute clip after advantage normalization (0 disables)"
    )
    adv_group.add_argument(
        "--advantage_zscore_std_floor", type=float, default=0.0,
        help="Lower bound for the z-score denominator (0 disables)"
    )
    entropy_anneal_group = parser.add_argument_group("Entropy Coefficient Annealing")
    entropy_anneal_group.add_argument(
        "--use_entropy_coef_anneal", type=_str2bool, default=True,
        help="Cosine-anneal both action and move entropy coefficients"
    )
    entropy_anneal_group.add_argument(
        "--entropy_coef_final", type=float, default=1e-3,
        help="Final action entropy coefficient"
    )
    entropy_anneal_group.add_argument(
        "--move_entropy_coef_final", type=float, default=1e-3,
        help="Final move entropy coefficient"
    )

    hw_group = parser.add_argument_group("Hardware & Precision")
    hw_group.add_argument(
        "--use_gpu", type=_str2bool, default=True, help="Use GPU"
    )
    hw_group.add_argument(
        *_flags_for("cuda_id"),
        dest="cuda_id",
        type=int,
        default=0,
        help=_help_with_alias("CUDA device ID", "cuda_id"),
    )
    hw_group.add_argument(
        "--use_tf32", type=_str2bool, default=True, help="Enable TF32"
    )
    hw_group.add_argument(
        "--amp_dtype", type=str, default="bf16",
        choices=["fp16", "bf16", "fp32"], help="AMP dtype"
    )
    hw_group.add_argument(
        "--amp_enabled", type=_str2bool, default=True, help="Enable AMP"
    )
    hw_group.add_argument(
        "--gradient_checkpointing",
        type=_str2bool,
        default=False,
        help="Enable gradient checkpointing",
    )
    hw_group.add_argument(
        "--use_sdpa_cross_attention",
        type=_str2bool,
        default=True,
        help="Enable the SDPA fast path for cross-attention",
    )
    hw_group.add_argument(
        "--use_fused_adamw",
        type=_str2bool,
        default=False,
        help="Prefer fused AdamW on CUDA when available",
    )

    eval_group = parser.add_argument_group("Evaluation")
    _add_evaluation_args(eval_group)

    log_group = parser.add_argument_group("Logging")
    log_group.add_argument(
        "--model_dir", type=str, default="checkpoints", help="Model directory"
    )
    log_group.add_argument(
        "--agent_id", type=int, default=0, help="Agent ID"
    )
    log_group.add_argument(
        "--model_name", type=str, default="MAPointerNet", help="Model name"
    )
    log_group.add_argument(
        "--description", type=str, default="", help="Run description"
    )
    log_group.add_argument(
        "--eval_interval", type=int, default=500, help="Evaluation interval"
    )
    log_group.add_argument(
        "--save_model_interval", type=int, default=1000, help="Checkpoint interval"
    )
    log_group.add_argument(
        "--log_interval", type=int, default=10, help="Logging interval (steps)"
    )
    log_group.add_argument(
        "--seed", type=int, default=1234, help="Random seed"
    )


def _add_evaluation_args(eval_group: argparse._ArgumentGroup) -> None:
    """Register evaluation arguments shared by train and eval CLIs."""
    eval_group.add_argument(
        "--action_mode", type=str, default="greedy",
        choices=["greedy", "sample"],
        help="Evaluation action mode: greedy or sample"
    )
    eval_group.add_argument(
        "--eval_size", type=int, default=10,
        help="Number of graphs per evaluation block"
    )
    eval_group.add_argument(
        "--sample_times", type=int, default=16,
        help="Number of runs in sampling mode"
    )
    eval_group.add_argument(
        "--eval_agent_nums", type=int, nargs="*", default=[3, 5, 7, 10],
        help="Agent counts used for evaluation"
    )
    eval_group.add_argument(
        "--eval_city_num", type=int, default=50, help="Evaluation city count"
    )
    eval_group.add_argument(
        *_flags_for("eval_batch_size"),
        dest="eval_batch_size",
        type=int,
        default=100,
        help=_help_with_alias("Evaluation batch size", "eval_batch_size"),
    )
    eval_group.add_argument(
        "--eval_seed", type=int, default=3333, help="Evaluation seed"
    )
    eval_group.add_argument(
        "--store_trajectory",
        action="store_true",
        default=False,
        help="Store full trajectories during evaluation",
    )


def get_train_config(
    parser: Optional[argparse.ArgumentParser] = None,
    argv: Optional[list[str]] = None,
) -> TrainConfig:
    """Build and return a `TrainConfig` from CLI arguments."""
    if parser is None:
        parser = argparse.ArgumentParser(
            description="MTSP training configuration",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )

    add_train_args(parser)
    args = parser.parse_args(argv)
    return TrainConfig.from_args(args)
