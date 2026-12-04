"""Training log recorder."""

from __future__ import annotations

import csv
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


class TrainLogger:
    """Record training progress, evaluation, and checkpoints to disk."""
    _STEP_TIME_WINDOW = 100
    _TRAIN_LOG_INTERVAL = 100

    def __init__(
        self,
        log_dir: str | None = None,
        experiment_name: str | None = None,
        experiment_dir: str | None = None,
    ) -> None:
        self.experiment_dir = self._resolve_experiment_dir(
            log_dir=log_dir,
            experiment_name=experiment_name,
            experiment_dir=experiment_dir,
        )
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        self._init_log_paths()

        self.text_logger = self._setup_text_logger()
        self.eval_records: List[Dict[str, Any]] = []

        self.start_time = time.time()
        self.last_step_time = time.time()
        self.step_times: List[float] = []
        self.last_logged_step = 0

        self.summary: Dict[str, Any] = {
            "experiment_name": self.experiment_dir.name,
            "experiment_dir": str(self.experiment_dir),
            "start_time": self._current_iso_timestamp(),
            "end_time": None,
            "total_steps": 0,
            "total_epochs": 0,
            "best_eval_costs": {},
            "config": None,
        }

    @staticmethod
    def _current_iso_timestamp() -> str:
        return datetime.now().isoformat()

    @staticmethod
    def _default_experiment_name() -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"experiment_{timestamp}"

    def _resolve_experiment_dir(
        self,
        *,
        log_dir: str | None,
        experiment_name: str | None,
        experiment_dir: str | None,
    ) -> Path:
        if experiment_dir is not None:
            return Path(experiment_dir)

        self.log_dir = Path(log_dir) if log_dir else Path("../logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        name = experiment_name if experiment_name is not None else self._default_experiment_name()
        return self.log_dir / name

    def _init_log_paths(self) -> None:
        self.config_file = self.experiment_dir / "config.json"
        self.eval_log_file = self.experiment_dir / "eval_log.json"
        self.eval_csv_file = self.experiment_dir / "eval_log.csv"
        self.summary_file = self.experiment_dir / "summary.json"
        self.text_log_file = self.experiment_dir / "train.log"

    def _setup_text_logger(self) -> logging.Logger:
        """Create a text logger for training output."""
        logger = logging.getLogger(f"TrainLogger_{self.experiment_dir.name}")
        logger.setLevel(logging.INFO)

        logger.handlers.clear()

        file_handler = logging.FileHandler(self.text_log_file, mode="w", encoding="utf-8")
        file_handler.setLevel(logging.INFO)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        return logger

    @staticmethod
    def _write_json_file(path: Path, payload: Any) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=True)

    @staticmethod
    def _separator_line() -> str:
        return "=" * 80

    def _log_banner(self, title: str) -> None:
        self.text_logger.info(self._separator_line())
        self.text_logger.info(title)
        self.text_logger.info(self._separator_line())

    def _config_value_for_logging(self, value: Any) -> Any:
        if hasattr(value, "__dict__"):
            return str(value)
        return value

    def _config_to_dict(self, config: Any) -> Dict[str, Any]:
        if hasattr(config, "to_dict"):
            return config.to_dict()
        if hasattr(config, "__dict__"):
            return {
                key: self._config_value_for_logging(value)
                for key, value in config.__dict__.items()
            }
        if isinstance(config, dict):
            return config
        return {"config": str(config)}

    def _log_config_block(self, config_dict: Dict[str, Any]) -> None:
        self._log_banner("Training config")
        for key, value in config_dict.items():
            self.text_logger.info(f"  {key}: {value}")
        self.text_logger.info("=" * 80)

    def _update_best_eval_cost(self, eval_results: Dict[str, Any]) -> None:
        if "agent_num" not in eval_results or "cost" not in eval_results:
            return

        agent_num = eval_results["agent_num"]
        cost = float(eval_results["cost"])
        key = f"agent_{agent_num}"
        best_eval_costs = self._best_eval_costs()
        best_eval_costs[key] = min(best_eval_costs.get(key, cost), cost)

    def _format_eval_info(self, eval_results: Dict[str, Any]) -> str:
        formatters = (
            ("agent_num", lambda value: f"Agent: {value}"),
            ("cost", lambda value: f"Cost: {value:.6f}"),
            ("old_cost", lambda value: f"Old Cost: {value:.6f}"),
            ("city_num", lambda value: f"Cities: {value}"),
            ("finished_step", lambda value: f"Finished Step: {value:.2f}"),
            ("time", lambda value: f"Time: {value:.4f}s"),
        )
        return " | ".join(
            formatter(eval_results[key])
            for key, formatter in formatters
            if key in eval_results
        )

    @staticmethod
    def _sorted_unique_record_keys(records: List[Dict[str, Any]]) -> List[str]:
        return sorted({
            key
            for record in records
            for key in record.keys()
        })

    def _collect_eval_fieldnames(self) -> List[str]:
        return self._sorted_unique_record_keys(self.eval_records)

    def _append_step_times(self, step_duration: float, step_delta: int) -> None:
        self.step_times.extend(self._step_time_entries(step_duration, step_delta))
        self._trim_step_times()

    @staticmethod
    def _step_time_entries(step_duration: float, step_delta: int) -> List[float]:
        if step_delta > 0:
            return [step_duration / step_delta] * step_delta
        return [step_duration]

    def _trim_step_times(self) -> None:
        if len(self.step_times) > self._STEP_TIME_WINDOW:
            self.step_times = self.step_times[-self._STEP_TIME_WINDOW:]

    def _average_step_time(self) -> float:
        if not self.step_times:
            return 0.0
        return sum(self.step_times) / len(self.step_times)

    @staticmethod
    def _rate_or_zero(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator > 0 else 0.0

    def _current_speed(self) -> float:
        avg_time_per_step = self._average_step_time()
        return self._rate_or_zero(1.0, avg_time_per_step)

    def _overall_speed(self, step: int, current_time: float) -> float:
        total_time = current_time - self.start_time
        return self._rate_or_zero(float(step), total_time)

    @staticmethod
    def _format_loss_item(key: str, value: Any) -> str:
        if isinstance(value, (int, float)):
            return f"{key}: {value:.4f}"
        return f"{key}: {value}"

    def _format_loss_info(self, loss_info: Dict[str, Any]) -> str:
        return ", ".join(
            self._format_loss_item(key, value)
            for key, value in loss_info.items()
            if value is not None
        )

    def _format_agent_context(self, agent_num: int | None, city_num: int | None) -> str:
        agent_parts = tuple(
            part for part in (
                f"Agents: {agent_num}" if agent_num is not None else None,
                f"Cities: {city_num}" if city_num is not None else None,
            )
            if part is not None
        )
        return f"{' | '.join(agent_parts)} | " if agent_parts else ""

    def _checkpoint_log_file(self) -> Path:
        return self.experiment_dir / "checkpoints.json"

    def _load_checkpoint_records(self, checkpoint_log_file: Path) -> List[Dict[str, Any]]:
        if checkpoint_log_file.exists():
            with open(checkpoint_log_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _build_checkpoint_info(self, step: int, epoch: int, checkpoint_path: str) -> Dict[str, Any]:
        return {
            "step": step,
            "epoch": epoch,
            "path": checkpoint_path,
            "timestamp": self._current_iso_timestamp(),
        }

    def _build_checkpoint_infos(
        self,
        step: int,
        epoch: int,
        checkpoint_paths: List[str],
    ) -> List[Dict[str, Any]]:
        return [
            self._build_checkpoint_info(step, epoch, checkpoint_path)
            for checkpoint_path in checkpoint_paths
        ]

    def _append_checkpoint_records(self, checkpoint_infos: List[Dict[str, Any]]) -> None:
        checkpoint_log_file = self._checkpoint_log_file()
        checkpoints = self._load_checkpoint_records(checkpoint_log_file)
        checkpoints.extend(checkpoint_infos)
        self._write_json_file(checkpoint_log_file, checkpoints)

    def _save_checkpoint_infos(
        self,
        step: int,
        epoch: int,
        checkpoint_paths: List[str],
    ) -> List[Dict[str, Any]]:
        checkpoint_infos = self._build_checkpoint_infos(step, epoch, checkpoint_paths)
        self._append_checkpoint_records(checkpoint_infos)
        return checkpoint_infos

    def log_config(self, config: Any) -> None:
        """Persist configuration data and log it to the text logger."""
        config_dict = self._config_to_dict(config)

        self._write_json_file(self.config_file, config_dict)

        self.summary["config"] = config_dict
        self._log_config_block(config_dict)

    def log_training_step(
        self,
        step: int,
        epoch: int,
        loss_info: Dict[str, Any],
        lr: float,
        agent_num: int | None = None,
        city_num: int | None = None,
    ) -> None:
        """Log a training step to the text log every 100 steps."""
        current_time = time.time()
        step_duration = current_time - self.last_step_time
        self.last_step_time = current_time

        # Use the provided step value to measure the true logging interval.
        step_delta = step - self.last_logged_step
        self.last_logged_step = step

        # Weight step timing by the effective number of elapsed steps.
        self._append_step_times(step_duration, step_delta)

        if self._should_log_training_step(step):
            self.text_logger.info(
                self._training_step_message(
                    step=step,
                    epoch=epoch,
                    lr=lr,
                    overall_speed=self._overall_speed(step, current_time),
                    current_speed=self._current_speed(),
                    loss_info=loss_info,
                    agent_num=agent_num,
                    city_num=city_num,
                )
            )

    def _training_step_message(
        self,
        *,
        step: int,
        epoch: int,
        lr: float,
        overall_speed: float,
        current_speed: float,
        loss_info: Dict[str, Any],
        agent_num: int | None = None,
        city_num: int | None = None,
    ) -> str:
        loss_str = self._format_loss_info(loss_info)
        agent_info = self._format_agent_context(agent_num, city_num)
        return (
            f"[Step {step}] Epoch {epoch} | {agent_info}LR: {lr:.2e} | "
            f"Speed: {overall_speed:.2f} (overall) / {current_speed:.2f} (current) steps/s | "
            f"Losses: {loss_str}"
        )

    @classmethod
    def _should_log_training_step(cls, step: int) -> bool:
        return step % cls._TRAIN_LOG_INTERVAL == 0

    def _evaluation_record(self, step: int, eval_results: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "step": step,
            "timestamp": self._current_iso_timestamp(),
            **eval_results,
        }

    def log_evaluation(self, step: int, eval_results: Dict[str, Any]) -> None:
        """Record evaluation results in memory for later serialization."""
        eval_record = self._evaluation_record(step=step, eval_results=eval_results)
        self.eval_records.append(eval_record)
        self._update_best_eval_cost(eval_results)

    def log_evaluations_batch(self, step: int, eval_results_list: List[Dict[str, Any]]) -> None:
        """Record a batch of evaluations and emit a summary to the text log."""
        for eval_results in eval_results_list:
            self.log_evaluation(step, eval_results)

        self._save_eval_logs()

        self._log_messages(self._evaluation_result_messages(step, eval_results_list))

    def _evaluation_result_message(self, step: int, eval_results: Dict[str, Any]) -> str:
        return f"[Step {step}] Eval results: {self._format_eval_info(eval_results)}"

    def _evaluation_result_messages(
        self,
        step: int,
        eval_results_list: List[Dict[str, Any]],
    ) -> List[str]:
        return [
            self._evaluation_result_message(step, eval_results)
            for eval_results in eval_results_list
        ]

    def log_checkpoint(self, step: int, epoch: int, checkpoint_path: str) -> None:
        """Append a checkpoint record to the log."""
        self._save_checkpoint_infos(step, epoch, [checkpoint_path])

    @staticmethod
    def _checkpoint_saved_message(step: int, epoch: int, checkpoint_path: str) -> str:
        return f"[Step {step}] Saved checkpoint: Epoch {epoch} -> {checkpoint_path}"

    def _checkpoint_saved_messages(
        self,
        step: int,
        epoch: int,
        checkpoint_paths: List[str],
    ) -> List[str]:
        return [
            self._checkpoint_saved_message(step, epoch, checkpoint_path)
            for checkpoint_path in checkpoint_paths
        ]

    def log_checkpoints_batch(self, step: int, epoch: int, checkpoint_paths: List[str]) -> None:
        """Log a batch of checkpoint paths to file and text logger."""
        if not checkpoint_paths:
            return

        self._save_checkpoint_infos(step, epoch, checkpoint_paths)

        self._log_messages(self._checkpoint_saved_messages(step, epoch, checkpoint_paths))

    def _write_eval_json(self) -> None:
        self._write_json_file(self.eval_log_file, self.eval_records)

    def _write_eval_csv(self) -> None:
        fieldnames = self._collect_eval_fieldnames()
        with open(self.eval_csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for record in self.eval_records:
                writer.writerow(record)

    def _save_eval_logs(self) -> None:
        """Persist evaluation records to JSON and CSV."""
        self._write_eval_json()

        if not self.eval_records:
            return

        self._write_eval_csv()

    @staticmethod
    def _artifact_path_message(label: str, path: Any) -> str:
        return f"  - {label}: {path}"

    def _artifact_paths(self) -> List[tuple[str, Any]]:
        return [
            ("Config file", self.config_file),
            ("Eval logs", f"{self.eval_log_file}, {self.eval_csv_file}"),
            ("Checkpoint log", self._checkpoint_log_file()),
            ("Summary", self.summary_file),
            ("Text log", self.text_log_file),
        ]

    def _artifact_path_messages(self) -> List[str]:
        return [
            self._artifact_path_message(label, path)
            for label, path in self._artifact_paths()
        ]

    def _log_messages(self, messages: List[str]) -> None:
        for message in messages:
            self.text_logger.info(message)

    def _best_eval_costs(self) -> Dict[str, Any]:
        return self.summary["best_eval_costs"]

    def _has_best_eval_costs(self) -> bool:
        return bool(self._best_eval_costs())

    def _log_best_eval_results(self) -> None:
        if not self._has_best_eval_costs():
            return
        self.text_logger.info("Best eval results:")
        self._log_messages(self._best_eval_result_messages())

    def _best_eval_result_messages(self) -> List[str]:
        return [
            f"  {key}: {value:.6f}"
            for key, value in self._best_eval_costs().items()
        ]

    def _summary_value(self, key: str) -> Any:
        return self.summary[key]

    @staticmethod
    def _summary_total_messages(total_steps: int, total_epochs: int) -> List[str]:
        return [
            f"Total steps: {total_steps}",
            f"Total epochs: {total_epochs}",
        ]

    def _summary_time_messages(self) -> List[str]:
        return [
            f"Start time: {self._summary_value('start_time')}",
            f"End time: {self._summary_value('end_time')}",
        ]

    def _summary_messages(self, total_steps: int, total_epochs: int) -> List[str]:
        return [
            *self._summary_total_messages(total_steps, total_epochs),
            *self._summary_time_messages(),
        ]

    def _training_logs_saved_message(self) -> str:
        return f"Training logs saved to: {self.experiment_dir}"

    def _finalize_footer_messages(self) -> List[str]:
        return [
            self._separator_line(),
            "",
            self._training_logs_saved_message(),
            *self._artifact_path_messages(),
        ]

    def _update_summary_totals(self, total_steps: int, total_epochs: int, end_time: str) -> None:
        self.summary["total_steps"] = total_steps
        self.summary["total_epochs"] = total_epochs
        self.summary["end_time"] = end_time

    def finalize(self, total_steps: int, total_epochs: int) -> None:
        """Finalize logs and write summary files."""
        self._save_eval_logs()

        self._update_summary_totals(
            total_steps=total_steps,
            total_epochs=total_epochs,
            end_time=self._current_iso_timestamp(),
        )

        self._write_json_file(self.summary_file, self.summary)

        self._log_banner("Training complete")
        self._log_messages(self._summary_messages(total_steps, total_epochs))
        self._log_best_eval_results()

        self._log_messages(self._finalize_footer_messages())

    def get_experiment_dir(self) -> Path:
        """Return the experiment directory."""
        return self.experiment_dir
