"""Refactored RL Agent for StopFlat model.

This module provides a clean, modular implementation for RL training.
The Agent class now coordinates three specialized components:
- PolicyEngine: Action prediction and probability computation
- EpisodeRunner: Episode execution and trajectory recording
- TrainingManager: Loss computation and gradient updates

Key design principles:
- Single `config` object throughout
- Named return types (dataclasses) instead of tuples
- Clear separation of concerns across components
- RL-only focus (single training path)
- Checkpoint compatible with existing models
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional, Type

import torch
from torch import Tensor

from configs.train_config import TrainConfig
from algorithm.attn.policy_engine import PolicyEngine
from algorithm.attn.episode_runner import EpisodeRunner, EpisodeResult, EvalResult
from algorithm.attn.training_manager import TrainingManager, TrainStats


def _agent_name(config: TrainConfig) -> str:
    return getattr(config, "model_name", None) or "Agent"


def _should_try_fused_adamw(*, use_fused_adamw: bool, device: torch.device) -> bool:
    return bool(use_fused_adamw) and getattr(device, "type", None) == "cuda"


def _resolve_optional_override(*, override, default, cast):
    value = default if override is None else override
    return cast(value)


def _mix_step_advantage(*, base_adv, step_adv, step_weight: float):
    if step_adv is None or float(step_weight) == 0.0:
        return base_adv
    return base_adv + float(step_weight) * step_adv


class Agent:
    """StopFlat agent for RL training.

    The Agent class coordinates three specialized components:
    - Model management (init, save, load)
    - Delegates policy operations to PolicyEngine
    - Delegates episode running to EpisodeRunner
    - Delegates training operations to TrainingManager

    Args:
        global_config: Training configuration (TrainConfig)
        model_cls: Model class to instantiate

    Attributes:
        config: Training configuration
        device: Torch device (cuda or cpu)
        policy_engine: Handles action selection and probability computation
        episode_runner: Handles episode execution
        training_manager: Handles loss computation and optimization
        name: Agent name for checkpoint files
    """

    def __init__(
        self,
        global_config: TrainConfig,
        model_cls,
        episode_runner_cls: Type[EpisodeRunner] = EpisodeRunner,
        training_manager_cls: Type[TrainingManager] = TrainingManager,
        eval_mode: bool = False,
    ):
        self.config = global_config
        self.device = self._resolve_device()
        self.model = model_cls(config=self.config).to(self.device)
        self.eval_mode = eval_mode
        if not eval_mode:
            self.optimizer = self._create_optimizer()
            self.lr_scheduler = self._create_lr_scheduler()
        else:
            self.optimizer = None
            self.lr_scheduler = None
        self.train_count = 0
        self.name = _agent_name(global_config)
        self.policy_engine = PolicyEngine(self.model, global_config, self.device)
        self.episode_runner = episode_runner_cls(
            self.model, self.policy_engine, global_config, self.device
        )
        if not eval_mode:
            self.training_manager = training_manager_cls(
                self.model, self.optimizer, global_config, self.device
            )
        else:
            self.training_manager = None

    def _resolve_device(self) -> torch.device:
        """Resolve compute device from config."""
        use_gpu = bool(getattr(self.config, "use_gpu", True))
        cuda_id = int(getattr(self.config, "cuda_id", 0))
        if use_gpu and torch.cuda.is_available():
            torch.cuda.set_device(cuda_id)
            return torch.device(f"cuda:{cuda_id}")
        return torch.device("cpu")

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create AdamW optimizer with optional fused backend on CUDA."""
        lr = float(self.config.lr)
        use_fused_adamw = bool(getattr(self.config, "use_fused_adamw", False))
        should_try_fused = _should_try_fused_adamw(
            use_fused_adamw=use_fused_adamw,
            device=self.device,
        )

        if should_try_fused:
            try:
                return torch.optim.AdamW(
                    self.model.parameters(),
                    lr=lr,
                    fused=True,
                )
            except (TypeError, RuntimeError):
                # Older PyTorch builds or unsupported devices may reject fused=True.
                pass

        return torch.optim.AdamW(self.model.parameters(), lr=lr)

    def _create_lr_scheduler(self):
        """Create multiplicative LR scheduler with floor."""
        if not getattr(self.config, "use_lr_scheduler", True):
            return None

        base_lr = float(self.optimizer.param_groups[0]["lr"])
        target_lr = float(getattr(self.config, "lr_min", 1e-5))
        decay = float(getattr(self.config, "lr_decay", 0.9))

        if base_lr <= 0.0:
            return torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=lambda _: 1.0,
            )

        decay = min(max(decay, 0.0), 1.0)
        if target_lr <= 0.0:
            min_ratio = 0.0
        else:
            min_ratio = min(target_lr / base_lr, 1.0)

        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda epoch: max(decay ** epoch, min_ratio),
        )

    def update_entropy_coefs(
        self,
        *,
        entropy_coef: float | None = None,
        move_entropy_coef: float | None = None,
    ) -> None:
        """Update entropy coefficients for current training run (epoch-level scheduling)."""
        if entropy_coef is not None:
            setattr(self.config, "entropy_coef", float(entropy_coef))
        if move_entropy_coef is not None:
            setattr(self.config, "move_entropy_coef", float(move_entropy_coef))

        if self.training_manager is not None:
            self.training_manager.update_entropy_coefs(
                entropy_coef=entropy_coef,
                move_entropy_coef=move_entropy_coef,
            )

    def save_model(self, model_id: int, info: Optional[dict] = None) -> Path:
        """Save model checkpoint.

        Checkpoints only persist model/optimizer/scaler state.
        """
        filename = f"{self.name}_{model_id}"
        path = Path(self.config.model_dir)
        path.mkdir(parents=True, exist_ok=True)
        save_path = path / f"{filename}.pth"

        scaler = self.training_manager.precision_manager.get_grad_scaler()

        payload = {
            "model": self.model.state_dict(),
            "optim": self.optimizer.state_dict(),
            "scaler": scaler.state_dict(),
        }
        torch.save(payload, save_path)
        return save_path

    def load_model(self, model_id: int) -> bool:
        """Load model checkpoint.

        Returns True when checkpoint exists and is loaded, False otherwise.
        """
        filename = f"{self.name}_{model_id}"
        load_path = Path(self.config.model_dir) / f"{filename}.pth"

        if not load_path.exists():
            print(f"Load model: {load_path} does not exist, starting from scratch")
            return False

        try:
            payload = torch.load(
                load_path, map_location=self.device, weights_only=True
            )
        except TypeError:
            payload = torch.load(load_path, map_location=self.device)
        except Exception as exc:
            warnings.warn(
                f"Falling back to weights_only=False for {load_path}: {exc}",
                RuntimeWarning,
            )
            payload = torch.load(
                load_path, map_location=self.device, weights_only=False
            )

        # Load model weights strictly to catch checkpoint/model mismatches early.
        model_state = payload.get("model", {})
        if model_state:
            missing_keys, unexpected_keys = self.model.load_state_dict(model_state, strict=True)
            if missing_keys:
                warnings.warn(f"Missing keys in checkpoint: {missing_keys}", RuntimeWarning)
            if unexpected_keys:
                warnings.warn(f"Unexpected keys in checkpoint: {unexpected_keys}", RuntimeWarning)

        if not self.eval_mode:
            optim_state = payload.get("optim")
            if optim_state is not None and self.optimizer is not None:
                self.optimizer.load_state_dict(optim_state)

            scaler_state = payload.get("scaler")
            if scaler_state is not None and self.training_manager is not None:
                scaler = self.training_manager.precision_manager.get_grad_scaler()
                scaler.load_state_dict(scaler_state)

        print(f"Load model: {load_path} loaded successfully")
        return True

    def reset_graph(self, graph: Tensor, agent_num: int) -> None:
        """Initialize model state for a new graph batch."""
        self.episode_runner.reset_graph(graph, agent_num)

    def update_tanh_clip(self, tanh_clip: float) -> None:
        """Update tanh clipping value in model."""
        self.episode_runner.update_tanh_clip(tanh_clip)

    def run_episode(
        self,
        env,
        batch_graph: Tensor,
        agent_num: int,
        info: Optional[dict] = None,
        agent_mask: Optional[Tensor] = None,
    ) -> EpisodeResult:
        """Run RL episode and return structured result."""
        result = self.episode_runner.run_episode(
            env, batch_graph, agent_num, info, agent_mask
        )

        city_num = batch_graph.shape[1]
        global_use_step_penalty = bool(
            getattr(
                self.config,
                "use_step_penalty",
                getattr(self.training_manager, "use_step_penalty", False),
            )
        )
        action_step_penalty_override = getattr(self.config, "use_action_step_penalty", None)
        move_step_penalty_override = getattr(self.config, "use_move_step_penalty", None)
        action_use_step_penalty = (
            global_use_step_penalty
            if action_step_penalty_override is None
            else bool(action_step_penalty_override)
        )
        move_use_step_penalty = (
            global_use_step_penalty
            if move_step_penalty_override is None
            else bool(move_step_penalty_override)
        )
        action_step_penalty_base = float(
            getattr(
                self.config,
                "step_penalty_base",
                getattr(self.training_manager, "step_penalty_base", 3e-4),
            )
        )
        move_step_penalty_base_override = getattr(self.config, "move_step_penalty_base", None)
        move_step_penalty_base = (
            action_step_penalty_base
            if move_step_penalty_base_override is None
            else float(move_step_penalty_base_override)
        )
        action_team_rewards = self.training_manager.compute_team_rewards(
            result.costs,
            result.finished_step,
            city_num=city_num,
            agent_num=agent_num,
            use_step_penalty=action_use_step_penalty,
            step_penalty_base=action_step_penalty_base,
        )
        move_team_rewards = self.training_manager.compute_team_rewards(
            result.costs,
            result.finished_step,
            city_num=city_num,
            agent_num=agent_num,
            use_step_penalty=move_use_step_penalty,
            step_penalty_base=move_step_penalty_base,
        )
        action_cost_adv = self.training_manager.normalize_advantages(
            action_team_rewards, finished_step=None
        )
        move_cost_adv = self.training_manager.normalize_advantages(
            move_team_rewards, finished_step=None
        )
        action_cost_adv = (
            action_cost_adv
            if torch.is_tensor(action_cost_adv)
            else torch.as_tensor(
                action_cost_adv, device=self.device, dtype=torch.float32
            )
        ).to(device=self.device, dtype=torch.float32)
        move_cost_adv = (
            move_cost_adv
            if torch.is_tensor(move_cost_adv)
            else torch.as_tensor(
                move_cost_adv, device=self.device, dtype=torch.float32
            )
        ).to(device=self.device, dtype=torch.float32)

        action_step_weight = float(getattr(self.config, "step_advantage_weight", 0.0))
        move_weight = float(getattr(self.config, "move_step_advantage_weight", 0.0))
        step_adv = None
        if (
            (action_step_weight != 0.0 or move_weight != 0.0)
            and result.finished_step is not None
        ):
            step_adv = self.training_manager.normalize_step_advantages(result.finished_step)
            if not torch.is_tensor(step_adv):
                step_adv = torch.as_tensor(
                    step_adv, device=self.device, dtype=action_cost_adv.dtype
                )
            else:
                step_adv = step_adv.to(device=self.device, dtype=action_cost_adv.dtype)
            result.step_adv_zero_ratio = (
                torch.isclose(step_adv, torch.zeros_like(step_adv)).sum().item()
                / step_adv.numel()
            )
        else:
            result.step_adv_zero_ratio = None

        # Action logits: update from cost advantage (+ optional step advantage).
        result.advantages = _mix_step_advantage(
            base_adv=action_cost_adv,
            step_adv=step_adv,
            step_weight=action_step_weight,
        )

        # Move REINFORCE: use cost advantage plus optional step advantage.
        result.move_advantages = _mix_step_advantage(
            base_adv=move_cost_adv,
            step_adv=step_adv,
            step_weight=move_weight,
        )

        return result

    def eval_episode(
        self,
        env,
        batch_graph: Tensor,
        agent_num: int,
        exploit_mode: str = "sample",
        info: Optional[dict] = None,
    ) -> EvalResult:
        """Run evaluation episode."""
        return self.episode_runner.eval_episode(
            env, batch_graph, agent_num, exploit_mode, info
        )

    def predict(
        self,
        states: Tensor,
        masks: Tensor,
        info: Optional[dict] = None,
        agent_mask: Optional[Tensor] = None,
        to_numpy: bool = True,
    ):
        """Sample actions with gradients for training."""
        return self.policy_engine.predict(states, masks, info, agent_mask, to_numpy)

    def exploit(
        self,
        states: Tensor,
        masks: Tensor,
        mode: str = "greedy",
        info: Optional[dict] = None,
        agent_mask: Optional[Tensor] = None,
        to_numpy: bool = True,
    ):
        """Select actions without gradients for evaluation."""
        return self.policy_engine.exploit(states, masks, mode, info, agent_mask, to_numpy)

    def compute_team_rewards(
        self,
        costs,
        finished_step: Tensor,
        city_num: Optional[int] = None,
        agent_num: Optional[int] = None,
        use_step_penalty: Optional[bool] = None,
        step_penalty_base: Optional[float] = None,
    ):
        """Compute team rewards with optional step penalty."""
        return self.training_manager.compute_team_rewards(
            costs,
            finished_step,
            city_num=city_num,
            agent_num=agent_num,
            use_step_penalty=use_step_penalty,
            step_penalty_base=step_penalty_base,
        )

    def normalize_advantages(self, advs, finished_step):
        """Normalize advantages within augmentation groups."""
        return self.training_manager.normalize_advantages(advs, finished_step)

    def learn(self, result: EpisodeResult) -> TrainStats:
        """Update model from episode result."""
        return self.training_manager.learn(result)
