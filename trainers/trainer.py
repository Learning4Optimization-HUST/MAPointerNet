"""Trainer for FreeRL model variant."""

import sys
from pathlib import Path

# Add project root to sys.path BEFORE importing model
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.attn_model.model import Model
from trainers.model_trainer import ModelTrainer
from envs.mtsp.m3tsp_env import M3TSP6DEnv as Env


class Trainer(ModelTrainer):
    """Trainer for FreeRL model."""
    MODEL_CLASS = Model
    ENV_CLASS = Env

    def _setup_logging(self) -> None:
        super()._setup_logging()
        self.logger.text_logger.info(f"ENV_CLASS={self.ENV_CLASS}")
        self.logger.text_logger.info(f"MODEL_CLASS={self.MODEL_CLASS}")

if __name__ == "__main__":
    Trainer.main()
