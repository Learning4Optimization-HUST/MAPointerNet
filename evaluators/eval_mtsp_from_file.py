"""MTSP file-based evaluation runner with per-instance statistics."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.project_utils import ensure_project_root, resolve_path

ensure_project_root()

from tools.warning_config import setup_warnings

setup_warnings()

from algorithm.attn.agent import Agent
from configs import EvalConfig
from configs.train_config import add_train_args
from envs.mtsp.m3tsp_env import M3TSP6DEnv as Env
from evaluators.eval_setup import build_eval_context
from evaluators.eval_tools import EvalTools
from model.attn_model.model import Model as BaseModel
from tools.data.data_utils import load_graph_dataset
from tools.seed_utils import set_seed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate MTSP model from file dataset and report avg/std + per-instance time."
    )
    add_train_args(parser)
    parser.add_argument(
        "--eval_dataset_path",
        type=str,
        default="data/mtsp/mtsp100_test_seed3333.pkl",
        help="Path to MTSP evaluation dataset file (.pkl/.npy/.npz)",
    )
    parser.add_argument(
        "--eval_dataset_key",
        type=str,
        default="",
        help="Optional key for dict/npz datasets",
    )
    parser.add_argument(
        "--eval_offset",
        type=int,
        default=0,
        help="Start index in dataset",
    )
    parser.add_argument(
        "--eval_limit",
        type=int,
        default=0,
        help="Number of instances to evaluate (0 means use all after offset)",
    )
    parser.add_argument(
        "--print_instance_costs",
        action="store_true",
        help="Print each instance cost",
    )
    return parser


def run_eval(config: EvalConfig, args: argparse.Namespace) -> None:
    dataset_path = resolve_path(args.eval_dataset_path)
    dataset_key = args.eval_dataset_key or None
    eval_limit = None if args.eval_limit <= 0 else int(args.eval_limit)

    all_graph = load_graph_dataset(
        str(dataset_path),
        key=dataset_key,
        offset=int(args.eval_offset),
        num_samples=eval_limit,
        city_num=None,
    )
    if all_graph.shape[0] == 0:
        raise ValueError("No samples loaded. Check eval_offset/eval_limit.")

    dataset_city_num = int(all_graph.shape[1])
    config.city_num = dataset_city_num

    if config.eval_size <= 0:
        raise ValueError(f"eval_size must be positive, got {config.eval_size}")

    # seed controls stochastic sampling reproducibility only
    if config.action_mode == "sample":
        set_seed(config.seed)

    agent, env = build_eval_context(config, Agent, BaseModel, env_cls=Env)

    num_instances = int(all_graph.shape[0])
    eval_block = int(config.eval_size)
    block_count = int(np.ceil(num_instances / eval_block))

    all_cost_values = []
    total_elapsed = 0.0
    total_finished_weighted = 0.0

    for i in range(block_count):
        start = i * eval_block
        end = min((i + 1) * eval_block, num_instances)
        eval_graph = all_graph[start:end]

        info = {
            "use_conflict_model": config.use_conflict_model,
            "allow_set_runtime": True,
        }
        if config.action_mode == "sample":
            stat = EvalTools.eval_sample_stats(
                eval_graph,
                config.agent_num,
                agent,
                env,
                info=info,
                augment=bool(config.augment),
                run_times=int(config.sample_times),
            )
        else:
            stat = EvalTools.eval_greedy_stats(
                eval_graph,
                config.agent_num,
                agent,
                env,
                info=info,
                augment=bool(config.augment),
            )

        all_cost_values.append(stat["cost_values"])
        total_elapsed += float(stat["elapsed"])
        total_finished_weighted += float(stat["finished_step_mean"]) * int(stat["batch_size"])

    cost_values = np.concatenate(all_cost_values, axis=0)

    avg_cost = float(np.mean(cost_values))
    std_cost = float(np.std(cost_values))
    avg_time_per_instance = float(total_elapsed)
    avg_finished_step = float(total_finished_weighted / num_instances)

    print("=" * 80)
    print(f"dataset: {dataset_path}")
    print(f"instances: {num_instances}, city_num: {dataset_city_num}, agent_num: {config.agent_num}")
    print(f"mode: {config.action_mode}, augment: {bool(config.augment)}, sample_times: {config.sample_times}")
    print("-" * 80)
    print(f"cost_avg: {avg_cost:.6f}")
    print(f"cost_std: {std_cost:.6f}")
    print(f"total_eval_time_sec: {total_elapsed:.6f}")
    print(f"avg_time_per_instance_sec: {avg_time_per_instance:.6f}")
    print(f"avg_finished_step: {avg_finished_step:.6f}")
    print("=" * 80)

    if args.print_instance_costs:
        for idx, value in enumerate(cost_values.tolist()):
            print(f"instance[{idx}] cost={value:.6f}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    config = EvalConfig.from_args(args)
    run_eval(config, args)


if __name__ == "__main__":
    main()
