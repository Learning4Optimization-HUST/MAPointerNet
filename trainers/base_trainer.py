"""Base trainer with common functionality for all trainer implementations.

This module provides a base class that handles:
- Common initialization (config, device, state tracking)
- Shared setup utilities (seed, TF32, logging infrastructure)
- Training loop structure (steps per epoch, resume position computation)
- Abstract interface for trainer-specific implementations
"""

from abc import ABC, abstractmethod
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from configs.train_config import TrainConfig
from tools.seed_utils import set_seed


class BaseTrainer(ABC):
    """Base trainer with common functionality.

    Provides shared infrastructure for all trainer implementations:
    - Configuration and device management
    - Training state tracking (total_step, current_epoch)
    - Common setup methods (seed, TF32)
    - Training loop utilities (steps computation, resume logic)
    - Abstract interface for trainer-specific behavior

    Subclasses must implement:
    - setup(): Initialize model, env, optimizer, etc.
    - _train_step(): Execute a single training step
    - _evaluate(): Run evaluation on held-out data
    - _save_checkpoint(): Save model checkpoint
    """

    def __init__(self, config: TrainConfig):
        """Initialize the trainer with its configuration.

        Args:
            config: Training configuration
        """
        self.config = config
        self.total_step = 0
        self.current_epoch = 0
        self.samples_seen = 0

        # Device setup
        self.device_type = (
            "cuda" if config.use_gpu and torch.cuda.is_available() else "cpu"
        )

        # Components (to be initialized by subclasses)
        self.env = None
        self.agent = None
        self.logger = None
        self.wandb_run = None

        # State tracking
        self.eval_min_costs = []
        self.eval_graph = None

    # =========================================================================
    # Common Setup Methods (shared by all trainers)
    # =========================================================================

    def _setup_seed(self) -> None:
        """Set random seed for reproducibility."""
        set_seed(self.config.seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)

    def _setup_tf32(self) -> None:
        """Enable TF32 for faster training on Ampere+ GPUs."""
        if self.config.use_gpu and torch.cuda.is_available() and self.config.use_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

    # =========================================================================
    # Training Loop Utilities (shared logic)
    # =========================================================================

    def _compute_steps_per_epoch(self) -> int:
        """Compute number of training steps per epoch.

        Returns:
            Number of steps per epoch
        """
        return (
            self.config.epoch_size
            // self.config.batch_size
            * self.config.repeat_times
        )

    def _compute_resume_position(self, steps_per_epoch: int) -> tuple:
        """Compute starting epoch and step for resumed training.

        Args:
            steps_per_epoch: Number of steps in one epoch

        Returns:
            Tuple of (start_epoch, start_step)
        """
        start_epoch = self.total_step // steps_per_epoch if steps_per_epoch > 0 else 0
        start_step = self.total_step % steps_per_epoch if steps_per_epoch > 0 else 0
        return start_epoch, start_step

    def _should_evaluate(self) -> bool:
        """Check if evaluation should run this step.

        Returns:
            True if evaluation should run
        """
        return self.total_step % self.config.eval_interval == 0

    def _should_checkpoint(self) -> bool:
        """Check if checkpoint should be saved this step.

        Returns:
            True if checkpoint should be saved
        """
        return self.total_step % self.config.save_model_interval == 0

    # =========================================================================
    # Abstract Methods (must be implemented by subclasses)
    # =========================================================================

    @abstractmethod
    def setup(self) -> None:
        """Set up training components (model, optimizer, env, logger)."""
        pass

    @abstractmethod
    def train(self) -> None:
        """Main training loop."""
        pass

    @abstractmethod
    def _train_step(self, epoch: int, step: int, steps_per_epoch: int) -> None:
        """Execute single training step.

        Args:
            epoch: Current epoch number
            step: Current step number within epoch
            steps_per_epoch: Total steps in this epoch
        """
        pass

    @abstractmethod
    def _evaluate(self) -> None:
        """Run evaluation on held-out graphs."""
        pass

    @abstractmethod
    def _save_checkpoint(self, epoch: int) -> None:
        """Save model checkpoint.

        Args:
            epoch: Current epoch number
        """
        pass
