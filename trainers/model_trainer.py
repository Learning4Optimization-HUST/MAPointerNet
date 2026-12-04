"""Shared trainer implementation for model variants."""

import sys
import warnings
from pathlib import Path
from typing import Optional, Type

import numpy as np
import torch
import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.project_utils import ensure_project_root

ensure_project_root()

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module=r"torch\._inductor",
)

from algorithm.attn.agent import Agent, TrainStats
from configs.train_config import TrainConfig, get_train_config
from envs.mtsp.m3tsp_env import M3TSP6DEnv
from evaluators.eval_tools import EvalTools
from trainers.base_trainer import BaseTrainer
from tools.data.data_processing import repeat_batch_adjacent
from tools.graph_generator import GraphGenerator
from tools.logging.train_logger import TrainLogger
from tools.project_utils import resolve_path
from tools.samplers import create_linear_sampler
from tools.scheduler import ParamCosineScheduler
from tools.seed_utils import get_rng_state, set_rng_state, set_seed
from tools.logging.logging_utils import (
    filter_learn_info_for_logging,
    init_wandb_run,
    wandb_log_eval,
    wandb_log_training_step,
)


class ModelTrainer(BaseTrainer):
    """Reusable trainer base for model variants.

    Subclasses typically import `model.attn_model.model` and set `MODEL_CLASS`.
    """

    MODEL_CLASS: Optional[Type] = None
    ENV_CLASS = M3TSP6DEnv

    def __init__(self, config: TrainConfig):
        """Initialize the trainer with its configuration.

        Args:
            config: Training configuration
        """
        super().__init__(config)

        if self.MODEL_CLASS is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} must set MODEL_CLASS attribute. "
                f"Example: class MyTrainer(ModelTrainer): MODEL_CLASS = MyModel"
            )

        self.graph_generator: Optional[GraphGenerator] = None
        self.tanh_clip_scheduler: Optional[ParamCosineScheduler] = None
        self.agent_num_sampler = None

    def setup(self) -> None:
        """Initialize all training components."""
        super()._setup_seed()
        super()._setup_tf32()
        self._setup_environment()
        self._setup_agent()
        self._setup_graph_generator()
        self._setup_schedulers()
        self._setup_logging()
        self._setup_evaluation()

    def _setup_environment(self) -> None:
        """Initialize MTSP environment with ENV_CLASS."""
        self.env = self.ENV_CLASS(self.config)
        # The model receives agent_state without the leading cur_pos column.
        if hasattr(self.env, "dim"):
            expected_agent_dim = int(getattr(self.env, "dim")) - 1
            if getattr(self.config, "agent_dim", None) != expected_agent_dim:
                self.config.agent_dim = expected_agent_dim

    def _setup_agent(self) -> None:
        """Initialize agent and load checkpoint if available."""
        self.config.model_dir = str(resolve_path(self.config.model_dir))
        self.agent = Agent(self.config, self.MODEL_CLASS)

        self.agent.load_model(self.config.agent_id)
        self.total_step = 0
        self.samples_seen = 0

    def _setup_graph_generator(self) -> None:
        """Initialize graph generator."""
        graph_num = self.config.batch_size // self.config.repeat_times
        self.graph_generator = GraphGenerator(graph_num, self.config.city_num, 2)

    def _setup_schedulers(self) -> None:
        """Initialize parameter schedulers."""
        self.tanh_clip_scheduler = ParamCosineScheduler(
            self.config.tanh_clip_init,
            self.config.tanh_clip_max,
            self.config.n_epoch,
        )
        self.entropy_coef_scheduler = None
        self.move_entropy_coef_scheduler = None
        if getattr(self.config, "use_entropy_coef_anneal", False):
            self.entropy_coef_scheduler = ParamCosineScheduler(
                float(self.config.entropy_coef),
                float(getattr(self.config, "entropy_coef_final", 0.0)),
                int(self.config.n_epoch),
            )
            self.move_entropy_coef_scheduler = ParamCosineScheduler(
                float(self.config.move_entropy_coef),
                float(getattr(self.config, "move_entropy_coef_final", 0.0)),
                int(self.config.n_epoch),
            )
        self.agent_num_sampler = create_linear_sampler(
            self.config.agent_num_min,
            self.config.agent_num,
            self.config.agent_num_sampler_k,
        )

    def _setup_logging(self) -> None:
        """Initialize logging (wandb + tensorboard)."""
        log_name = (
            getattr(self.config, "model_name", None)
            or self.agent.__class__.__name__
        )
        log_root = resolve_path("logs")

        self.wandb_run, tensorboard_log_path = init_wandb_run(
            str(log_root), log_name, self.config.to_dict(),
            getattr(self.config, "description", None)
        )

        self.logger = TrainLogger(experiment_dir=tensorboard_log_path)

        config_dict = (
            self.config.to_dict()
            if hasattr(self.config, "to_dict")
            else self.config.__dict__
        )
        self.logger.log_config(config_dict)

    def _setup_evaluation(self) -> None:
        """Initialize evaluation with logging of initial greedy costs."""
        self.logger.text_logger.info("=" * 80)
        self.logger.text_logger.info("Initial Evaluation")
        self.logger.text_logger.info("=" * 80)

        rng_state = get_rng_state()
        set_seed(self.config.eval_seed)
        eval_graph_generator = GraphGenerator(
            self.config.eval_batch_size, self.config.eval_city_num, 2
        )
        self.eval_graph = eval_graph_generator.generate()
        set_rng_state(rng_state)

        self.eval_min_costs = []

        for eval_agent_num in self.config.eval_agent_nums:
            greedy_old_cost, greedy_cost, _, greedy_time, finished_step = (
                EvalTools.eval_greedy(
                    self.eval_graph,
                    eval_agent_num,
                    self.agent,
                    self.env,
                    info={"use_conflict_model": True},
                )
            )
            self.eval_min_costs.append(greedy_cost)

            self.logger.text_logger.info(
                f"Initial greedy evaluation - Agents: {eval_agent_num}, "
                f"Cities: {self.config.eval_city_num}, "
                f"Cost: {greedy_cost:.4f}"
            )

            if self.wandb_run is not None:
                self.wandb_run.log(
                    {f"eval/cost_agent{eval_agent_num}": greedy_cost},
                    commit=False,
                )

        if self.wandb_run is not None:
            self.wandb_run.log({}, commit=True)

        self.logger.text_logger.info("=" * 80)

    def train(self) -> None:
        """Main training loop."""
        self.setup()

        steps_per_epoch = self._compute_steps_per_epoch()
        start_epoch, start_step = self._compute_resume_position(steps_per_epoch)

        for epoch in range(start_epoch, self.config.n_epoch):
            self.current_epoch = epoch
            self._train_epoch(epoch, steps_per_epoch, start_step if epoch == start_epoch else 0)
            self._on_epoch_end(epoch)

        self.logger.finalize(self.total_step, self.config.n_epoch)

    def _train_epoch(self, epoch: int, steps_per_epoch: int, start_step: int) -> None:
        """Train single epoch."""
        self.logger.text_logger.info("=" * 80)
        self.logger.text_logger.info(
            f"Starting epoch {epoch}/{self.config.n_epoch - 1}"
        )
        self.logger.text_logger.info("=" * 80)

        for step in tqdm.tqdm(range(start_step, steps_per_epoch), mininterval=1):
            self._train_step(epoch, step, steps_per_epoch)

    def _train_step(self, epoch: int, step: int, steps_per_epoch: int) -> None:
        """Execute single training step."""
        self.total_step = epoch * steps_per_epoch + step + 1

        if step == 0:
            tanh_clip = self.tanh_clip_scheduler.get_value(epoch)
            self.agent.update_tanh_clip(tanh_clip)
            self.wandb_run.log({"train/tanh_clip": tanh_clip}, step=self.total_step)

            if self.entropy_coef_scheduler is not None:
                entropy_coef = self.entropy_coef_scheduler.get_value(epoch)
                move_entropy_coef = self.move_entropy_coef_scheduler.get_value(epoch)
                self.agent.update_entropy_coefs(
                    entropy_coef=entropy_coef,
                    move_entropy_coef=move_entropy_coef,
                )
                self.wandb_run.log(
                    {
                        "train/entropy_coef": entropy_coef,
                        "train/move_entropy_coef": move_entropy_coef,
                    },
                    step=self.total_step,
                )

        agent_num = self._sample_agent_num()
        batch_graph = self._generate_graph()

        # Track source graphs before augmentation or repetition expands the batch.
        graph_num = self.config.batch_size // self.config.repeat_times
        self.samples_seen += graph_num

        train_info = {"use_conflict_model": self.config.use_conflict_model}
        autocast_ctx = self.agent.training_manager.precision_manager.get_autocast_context()
        with autocast_ctx:
            result = self.agent.run_episode(self.env, batch_graph, agent_num, info=train_info)

        stats = self.agent.learn(result)

        if self.total_step % self.config.log_interval == 0:
            self._log_step(stats, agent_num, batch_graph)

        if self._should_evaluate():
            self._evaluate()

        if self._should_checkpoint():
            self._save_checkpoint(epoch)

    def _sample_agent_num(self) -> int:
        """Sample number of agents for this step."""
        if self.config.fixed_agent_num:
            return self.config.agent_num
        return self.agent_num_sampler()

    def _generate_graph(self) -> torch.Tensor:
        """Generate graph batch for training."""
        graph_num = self.config.batch_size // self.config.repeat_times
        city_num = self._get_city_num()
        use_torch = self.env.return_tensors

        augment_fn, generate_kwargs = self._resolve_graph_generation_ops(use_torch)
        graph = self.graph_generator.generate(graph_num, city_num, **generate_kwargs)

        if self.config.augment:
            graph = augment_fn(graph)
        if self.config.repeat_times > 1:
            graph = repeat_batch_adjacent(graph, self.config.repeat_times)

        return graph

    def _resolve_graph_generation_ops(self, use_torch: bool):
        """Resolve generation kwargs and augmentation function by backend type."""
        cache = getattr(self, "_graph_generation_ops_cache", None)
        if cache is None:
            cache = {}
            self._graph_generation_ops_cache = cache

        key = bool(use_torch)
        cached = cache.get(key)
        if cached is not None:
            return cached

        if key:
            ops = (
                GraphGenerator.augment_xy_data_by_8_fold,
                {"return_tensors": True, "device": self.agent.device},
            )
        else:
            ops = (GraphGenerator.augment_xy_data_by_8_fold_numpy, {})
        cache[key] = ops
        return ops

    def _get_city_num(self) -> int:
        """Get city count for this step."""
        if self.config.random_city_num:
            return np.random.randint(
                self.config.city_num, self.config.city_num * 2 + 1
            )
        return self.config.city_num

    def _log_step(
        self,
        stats: TrainStats,
        agent_num: int,
        batch_graph: torch.Tensor,
    ) -> None:
        """Log training step metrics."""
        lr = self.agent.optimizer.param_groups[0]["lr"]
        city_num = int(batch_graph.shape[1])
        tanh_clip = None
        try:
            tanh_clip = float(self.agent.model.decoder.action.tanh_clip)
        except Exception:
            tanh_clip = None

        learn_info = stats.to_dict()
        learn_info.update(
            {
                "entropy_coef": float(getattr(self.config, "entropy_coef", 0.0)),
                "move_entropy_coef": float(getattr(self.config, "move_entropy_coef", 0.0)),
            }
        )

        learn_info = filter_learn_info_for_logging(self.config, learn_info)

        wandb_log_training_step(
            self.wandb_run,
            self.total_step,
            learn_info,
            lr,
            agent_num=agent_num,
            tanh_clip=tanh_clip,
            samples_seen=self.samples_seen,
            epoch_size=self.config.epoch_size,
            per_agent_keys=(
                "group_invalid_ratio",
                "act_loss",
                "grad",
                "act_ent_loss",
                "valid_logp_ratio",
                "avg_stay_prob",
                "move_entropy",
                "active_agent_ratio",
            ),
        )

        self.logger.log_training_step(
            self.total_step,
            self.current_epoch,
            learn_info,
            lr,
            agent_num=agent_num,
            city_num=city_num,
        )

    def _evaluate(self) -> None:
        """Run evaluation on held-out graphs."""
        eval_results_list = []
        checkpoint_paths = []

        for i, eval_agent_num in enumerate(self.config.eval_agent_nums):
            greedy_old_cost, greedy_cost, _, greedy_time, finished_step = (
                EvalTools.eval_greedy(
                    self.eval_graph,
                    eval_agent_num,
                    self.agent,
                    self.env,
                    info={"use_conflict_model": True},
                )
            )

            wandb_log_eval(
                self.wandb_run,
                eval_agent_num,
                float(greedy_cost),
                float(greedy_old_cost),
                int(self.eval_graph.shape[1]),
                float(finished_step),
                float(greedy_time),
                self.total_step,
            )

            eval_result = {
                "agent_num": eval_agent_num,
                "cost": float(greedy_cost),
                "old_cost": float(greedy_old_cost),
                "city_num": int(self.eval_graph.shape[1]),
                "finished_step": float(finished_step),
                "time": float(greedy_time),
            }
            eval_results_list.append(eval_result)

            if greedy_cost < self.eval_min_costs[i]:
                save_info = {
                    "args": self.config,
                    "total_step": self.total_step,
                }
                checkpoint_id = 1000 + int(eval_agent_num)
                self.agent.save_model(checkpoint_id, save_info)
                self.eval_min_costs[i] = min(greedy_cost, self.eval_min_costs[i])

                checkpoint_path = (
                    f"{self.config.model_dir}/{self.agent.name}_{checkpoint_id}.pth"
                )
                checkpoint_paths.append(checkpoint_path)

        if eval_results_list:
            self.logger.log_evaluations_batch(self.total_step, eval_results_list)

        if checkpoint_paths:
            self.logger.log_checkpoints_batch(
                self.total_step, self.current_epoch, checkpoint_paths
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _save_checkpoint(self, epoch: int) -> None:
        """Save model checkpoint."""
        save_info = {
            "args": self.config,
            "total_step": self.total_step,
        }
        checkpoint_id = epoch + 1
        self.agent.save_model(checkpoint_id, save_info)

        checkpoint_path = (
            f"{self.config.model_dir}/{self.agent.name}_{checkpoint_id}.pth"
        )
        self.logger.log_checkpoint(self.total_step, epoch, checkpoint_path)

    def _on_epoch_end(self, epoch: int) -> None:
        """Handle end of epoch operations."""
        # Step the LR scheduler first so resumed runs keep the same next-epoch LR.
        if self.agent.lr_scheduler is not None:
            self.agent.lr_scheduler.step()

        save_info = {
            "args": self.config,
            "total_step": self.total_step,
        }
        checkpoint_id = epoch + 1
        self.agent.save_model(checkpoint_id, save_info)

        checkpoint_path = (
            f"{self.config.model_dir}/{self.agent.name}_{checkpoint_id}.pth"
        )
        self.logger.log_checkpoint(self.total_step, epoch, checkpoint_path)


    @classmethod
    def main(cls):
        """Main entry point for training.

        This classmethod provides a shared main() function that:
        1. Configures logging
        2. Parses command-line arguments
        3. Creates trainer instance
        4. Runs training
        5. Handles cleanup (wandb, KeyboardInterrupt)

        Subclasses inherit this method automatically - no need to redefine main().
        """
        config = get_train_config()
        trainer = cls(config)

        try:
            trainer.train()
        except KeyboardInterrupt:
            trainer.logger.text_logger.info("Training interrupted by user")
        finally:
            if trainer.wandb_run is not None:
                trainer.logger.text_logger.info("Finishing wandb run...")
                trainer.wandb_run.finish()
