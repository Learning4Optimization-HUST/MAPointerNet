"""Logging utilities for Weights & Biases."""

from __future__ import annotations

from typing import Any, Dict, Optional
from datetime import datetime
import logging
import os

try:
    import wandb
except Exception:  # pragma: no cover - best-effort optional dependency
    wandb = None


class _NullWandbRun:
    """Fallback run object when wandb is unavailable or fails to initialize."""

    def __init__(
        self, *, run_name: str, log_path: str, error: Exception | None = None
    ) -> None:
        self.name = run_name
        self.dir = log_path
        self._error = error

    def _noop(self, *args: Any, **kwargs: Any) -> None:
        return None

    log = _noop
    finish = _noop
    log_artifact = _noop


_FILTERED_METRIC_GATES: tuple[tuple[str, bool, str], ...] = (
    ("use_entropy_loss", True, "act_ent_loss"),
    ("use_move_rl", True, "move_loss"),
    ("use_move_entropy", True, "move_entropy"),
)
_ACTIVE_AGENT_RATIO_FLAGS: tuple[tuple[str, bool], ...] = (
    ("use_move_rl", True),
    ("use_move_entropy", True),
)
_REMOVED_TRAIN_METRICS: frozenset[str] = frozenset(
    {"conflict_loss", "stay_logp_penalty", "leader_loss", "leader_entropy"}
)
_MISSING_METRIC = object()


def _config_getter(config):
    if isinstance(config, dict):
        return lambda key, default=None: config.get(key, default)
    return lambda key, default=None: getattr(config, key, default)


def _is_feature_enabled(get, flag: str, default: bool = False) -> bool:
    return bool(get(flag, default))


def _has_any_active_agent_ratio_source(is_on) -> bool:
    return any(is_on(flag, default) for flag, default in _ACTIVE_AGENT_RATIO_FLAGS)


def _active_agent_ratio_sources_disabled(is_on) -> bool:
    return not _has_any_active_agent_ratio_source(is_on)


def _active_agent_ratio_value(out: Dict[str, Any]) -> Any:
    return out.get("active_agent_ratio", _MISSING_METRIC)


def _is_active_agent_ratio_unavailable(out: Dict[str, Any]) -> bool:
    return _active_agent_ratio_value(out) is None


def _should_drop_active_agent_ratio(out: Dict[str, Any], is_on) -> bool:
    return (
        _active_agent_ratio_sources_disabled(is_on)
        or _is_active_agent_ratio_unavailable(out)
    )


def _non_none_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in metrics.items() if value is not None}


def _prefixed_metrics(prefix: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {f"{prefix}/{key}": value for key, value in metrics.items()}


def filter_learn_info_for_logging(config, learn_info: Dict) -> Dict:
    """Filter out metrics that are disabled for the current run.

    Goal: avoid logging constant-zero metrics when their corresponding feature
    switch (or coefficient) is disabled for this training run.
    """
    if not isinstance(learn_info, dict):
        return learn_info

    get = _config_getter(config)
    out = dict(learn_info)

    def drop(key: str) -> None:
        out.pop(key, None)

    def is_on(flag: str, default: bool = False) -> bool:
        return _is_feature_enabled(get, flag, default)

    for metric in _REMOVED_TRAIN_METRICS:
        drop(metric)

    for flag, default, metric in _FILTERED_METRIC_GATES:
        if not is_on(flag, default):
            drop(metric)

    if _should_drop_active_agent_ratio(out, is_on):
        drop("active_agent_ratio")

    return out


def _build_run_name(agent_name: str, description: Optional[str] = None) -> str:
    timestamp = _run_name_timestamp()
    return "-".join(
        _run_name_parts(agent_name=agent_name, timestamp=timestamp, description=description)
    )


def _run_name_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _run_name_parts(agent_name: str, timestamp: str, description: Optional[str] = None) -> list[str]:
    parts = [agent_name]
    if description:
        parts.append(description)
    parts.append(timestamp)
    return parts


def _build_log_path(log_dir: str, run_name: str) -> str:
    return f"{log_dir}/{run_name}"


def _warn_and_return_null_run(
    *,
    run_name: str,
    log_path: str,
    warning_message: str,
    error: Exception | None = None,
) -> tuple[Any, str]:
    logger = _module_logger()
    warning_args = _warning_args(error)
    logger.warning(warning_message, *warning_args)
    return _NullWandbRun(run_name=run_name, log_path=log_path, error=error), log_path


_SAVE_CODE_DISABLED_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


def _warning_args(error: Exception | None) -> tuple[Any, ...]:
    return () if error is None else (error,)


def _module_logger():
    return logging.getLogger(__name__)


def _is_save_code_artifact_disabled(raw_value: str) -> bool:
    return raw_value.lower() in _SAVE_CODE_DISABLED_VALUES


def _save_code_artifact_env_value() -> str:
    return os.environ.get("WANDB_SAVE_CODE_ARTIFACT", "1")


def _should_save_code_artifact() -> bool:
    raw_value = _save_code_artifact_env_value()
    return not _is_save_code_artifact_disabled(raw_value)


def _get_project_root(module_file: str) -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(module_file))))


def _find_project_python_files(project_root: str) -> list[str]:
    import glob

    old_cwd = os.getcwd()
    try:
        os.chdir(project_root)
        py_files = list(glob.glob("**/*.py", recursive=True))
    finally:
        os.chdir(old_cwd)

    return [path for path in py_files if _should_include_project_python_file(path)]


def _should_include_project_python_file(path: str) -> bool:
    return ".git" not in path and "wandb" not in path


def _log_project_code_artifact(run: Any, run_name: str, project_root: str) -> None:
    code_artifact = wandb.Artifact(
        name=f"project-code-{run_name}",
        type="project-code",
    )
    py_files = _find_project_python_files(project_root)
    wandb_logger = logging.getLogger("wandb")
    wandb_logger.info("Found %s Python files to save", len(py_files))

    for py_file in py_files:
        abs_path = os.path.join(project_root, py_file)
        code_artifact.add_file(abs_path, name=py_file)

    run.log_artifact(code_artifact)
    wandb_logger.info("Artifact uploaded: %s", code_artifact.name)


def _wandb_init_kwargs(*, run_name: str, config: Dict, log_path: str) -> Dict[str, Any]:
    return {
        "project": "m3tsp",
        "name": run_name,
        "config": config,
        "dir": log_path,
    }


def init_wandb_run(
    log_dir: str, agent_name: str, config: Dict, description: Optional[str] = None
) -> tuple[Any, str]:
    """Initialize wandb run and return run object and log path.

    Args:
        log_dir: Root directory for logs
        agent_name: Name of the agent (e.g., 'AttnAgent')
        config: Configuration dictionary to log to wandb
        description: Optional experiment description for run naming

    Returns:
        Tuple of (wandb run object, log path)
    """
    run_name = _build_run_name(agent_name, description)
    log_path = _build_log_path(log_dir, run_name)

    os.makedirs(log_path, exist_ok=True)

    if wandb is None:
        return _warn_and_return_null_run(
            run_name=run_name,
            log_path=log_path,
            warning_message="wandb is not available; continuing without wandb logging.",
        )

    try:
        run = wandb.init(
            **_wandb_init_kwargs(
                run_name=run_name,
                config=config,
                log_path=log_path,
            )
        )
    except Exception as exc:
        return _warn_and_return_null_run(
            run_name=run_name,
            log_path=log_path,
            warning_message="wandb.init failed; continuing without wandb logging: %s",
            error=exc,
        )

    if not _should_save_code_artifact():
        return run, log_path

    try:
        _log_project_code_artifact(
            run=run,
            run_name=run_name,
            project_root=_get_project_root(__file__),
        )
    except Exception as exc:
        _module_logger().warning(
            "Failed to save code artifact to wandb (ignored): %s",
            exc,
        )

    return run, log_path


def _add_prefixed_non_none_metrics(log_dict: Dict[str, Any], prefix: str, metrics: Dict) -> None:
    log_dict.update(_prefixed_metrics(prefix, _non_none_metrics(metrics)))


def _should_log_epoch_progress(
    *,
    samples_seen: Optional[int] = None,
    epoch_size: Optional[int] = None,
) -> bool:
    return samples_seen is not None and epoch_size is not None and epoch_size > 0


def _add_optional_train_metrics(
    log_dict: Dict[str, Any],
    *,
    tanh_clip: Optional[float] = None,
    samples_seen: Optional[int] = None,
    epoch_size: Optional[int] = None,
) -> None:
    _add_prefixed_non_none_metrics(
        log_dict,
        "train",
        _optional_train_metrics(
            tanh_clip=tanh_clip,
            samples_seen=samples_seen,
        ),
    )

    if _should_log_epoch_progress(samples_seen=samples_seen, epoch_size=epoch_size):
        log_dict["train/epoch_progress"] = _epoch_progress(
            samples_seen=samples_seen,
            epoch_size=epoch_size,
        )


def _optional_train_metrics(
    *,
    tanh_clip: Optional[float] = None,
    samples_seen: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "tanh_clip": tanh_clip,
        "samples_seen": samples_seen,
    }


def _epoch_progress(*, samples_seen: int, epoch_size: int) -> float:
    return samples_seen / epoch_size


def _agent_metric_key(prefix: str, metric: str, agent_num: int) -> str:
    return f"{prefix}/{metric}_agent{agent_num}"


def _build_agent_scoped_metrics(prefix: str, agent_num: int, metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        _agent_metric_key(prefix, metric, agent_num): value
        for metric, value in metrics.items()
    }


def _update_with_agent_scoped_metrics(
    log_dict: Dict[str, Any],
    *,
    prefix: str,
    agent_num: int,
    metrics: Dict[str, Any],
) -> None:
    log_dict.update(_build_agent_scoped_metrics(prefix, agent_num, metrics))


def _selected_agent_metrics(learn_info: Dict, per_agent_keys: Optional[set]) -> Dict[str, Any]:
    return _non_none_metrics({
        key: learn_info.get(key)
        for key in set(per_agent_keys or [])
    })


def _add_per_agent_train_metrics(
    log_dict: Dict[str, Any],
    *,
    learn_info: Dict,
    agent_num: Optional[int] = None,
    per_agent_keys: Optional[set] = None,
) -> None:
    if agent_num is None:
        return

    log_dict["train/agent_num"] = agent_num
    _update_with_agent_scoped_metrics(
        log_dict,
        prefix="train",
        agent_num=agent_num,
        metrics=_selected_agent_metrics(learn_info, per_agent_keys),
    )


def _build_train_log_dict(
    train_count: int,
    learn_info: Dict,
    lr: float,
    agent_num: Optional[int] = None,
    per_agent_keys: Optional[set] = None,
    tanh_clip: Optional[float] = None,
    samples_seen: Optional[int] = None,
    epoch_size: Optional[int] = None,
) -> Dict[str, Any]:
    log_dict = _base_train_metrics(train_count=train_count, lr=lr)
    _add_prefixed_non_none_metrics(log_dict, "train", learn_info)

    _add_optional_train_metrics(
        log_dict,
        tanh_clip=tanh_clip,
        samples_seen=samples_seen,
        epoch_size=epoch_size,
    )
    _add_per_agent_train_metrics(
        log_dict,
        learn_info=learn_info,
        agent_num=agent_num,
        per_agent_keys=per_agent_keys,
    )

    return log_dict


def _base_train_metrics(*, train_count: int, lr: float) -> Dict[str, Any]:
    return {
        "train/global_step": train_count,
        "train/lr": lr,
    }


def wandb_log_training_step(
    run: wandb.sdk.wandb_run.Run,
    train_count: int,
    learn_info: Dict,
    lr: float,
    agent_num: Optional[int] = None,
    per_agent_keys: Optional[set] = None,
    tanh_clip: Optional[float] = None,
    samples_seen: Optional[int] = None,
    epoch_size: Optional[int] = None,
) -> None:
    """Log training metrics to wandb.

    Automatically groups metrics by agent_num without needing to hardcode agent ranges.
    Wandb will dynamically create separate series for each unique agent_num value.

    Args:
        run: Wandb run object
        train_count: Current training step count
        learn_info: Dictionary of learning metrics (losses, gradients, etc.)
        lr: Learning rate
        agent_num: Number of agents (any integer value, wandb auto-groups)
        per_agent_keys: Set of metric keys that should be tracked per agent_num
        tanh_clip: Tanh clip scheduler value
        samples_seen: Cumulative number of samples seen (excluding augmentation)
        epoch_size: Number of samples per epoch (used to calculate current epoch number)
    """
    log_dict = _build_train_log_dict(
        train_count=train_count,
        learn_info=learn_info,
        lr=lr,
        agent_num=agent_num,
        per_agent_keys=per_agent_keys,
        tanh_clip=tanh_clip,
        samples_seen=samples_seen,
        epoch_size=epoch_size,
    )
    run.log(log_dict, step=train_count)


def _build_eval_log_dict(eval_agent_num: int, cost: float, finished_step: float) -> Dict[str, Any]:
    payload = _base_eval_metrics(eval_agent_num=eval_agent_num, cost=cost)
    _update_with_agent_scoped_metrics(
        payload,
        prefix="eval",
        agent_num=eval_agent_num,
        metrics=_eval_agent_metrics(cost=cost, finished_step=finished_step),
    )
    return payload


def _base_eval_metrics(*, eval_agent_num: int, cost: float) -> Dict[str, Any]:
    return {
        "eval/cost": cost,
        "eval/agent_num": eval_agent_num,
    }


def _eval_agent_metrics(*, cost: float, finished_step: float) -> Dict[str, Any]:
    return {
        "cost": cost,
        "finished_step": finished_step,
    }


def wandb_log_eval(
    run: wandb.sdk.wandb_run.Run,
    eval_agent_num: int,
    cost: float,
    old_cost: float,
    city_num: int,
    finished_step: float,
    time_taken: float,
    step: int,
) -> None:
    """Log evaluation metrics to wandb.

    Automatically groups metrics by agent_num without needing to hardcode agent ranges.
    Wandb will dynamically create separate series for each unique agent_num value.

    Note: Evaluation metrics use independent x-axis from training metrics to avoid
    mixing train and eval data on the same plot.

    Args:
        run: Wandb run object
        eval_agent_num: Number of agents used in evaluation (any integer value)
        cost: Greedy evaluation cost
        old_cost: Previous cost for comparison
        city_num: Number of cities in the problem
        finished_step: Average steps to complete tours
        time_taken: Time taken for evaluation
        step: Current training step
    """
    run.log(_build_eval_log_dict(eval_agent_num, cost, finished_step), step=step)
