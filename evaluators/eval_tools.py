"""Evaluation helpers used by the supported MTSP entrypoints."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from tools.graph_generator import GraphGenerator as GG


def _compress_trajectory(env, trajectory, fallback):
    if isinstance(trajectory, np.ndarray):
        return env.compress_adjacent_duplicates_optimized(trajectory)
    if fallback:
        return fallback
    return trajectory


class EvalTools:
    """Evaluation helpers for greedy and sampling-based MTSP evaluation."""

    @staticmethod
    def _to_instance_values(values: np.ndarray) -> np.ndarray:
        array = np.asarray(values)
        if array.ndim == 0:
            return array.reshape(1)
        if array.ndim == 1:
            return array
        return array.reshape(array.shape[0], -1).mean(axis=1)

    @staticmethod
    def _select_best_augmented(
        cost: np.ndarray,
        old_cost: np.ndarray,
        trajectory,
        finished_step,
        batch_size: int,
        group_size: int,
    ):
        cost_group = cost.reshape(batch_size, group_size, -1)
        min_max_arg = np.argmin(cost_group, axis=1)
        cost = cost_group[np.arange(batch_size)[:, None], min_max_arg]

        old_group = old_cost.reshape(batch_size, group_size, -1)
        old_cost = old_group[np.arange(batch_size)[:, None], min_max_arg]

        if finished_step is not None:
            finished_group = finished_step.reshape(batch_size, group_size, -1)
            finished_step = finished_group[np.arange(batch_size)[:, None], min_max_arg]

        if isinstance(trajectory, np.ndarray):
            trajectory_group = trajectory.reshape(
                batch_size,
                group_size,
                trajectory.shape[1],
                trajectory.shape[2],
            )
            trajectory = trajectory_group[
                np.arange(batch_size)[:, None],
                min_max_arg,
            ].squeeze(1)
        elif trajectory is not None:
            selected = []
            for batch_index, selected_index in enumerate(min_max_arg.reshape(-1)):
                selected.append(trajectory[batch_index * group_size + selected_index])
            trajectory = selected

        return cost, old_cost, trajectory, finished_step

    @staticmethod
    def check_graph(graph: np.ndarray) -> tuple[int, np.ndarray]:
        """Ensure graph is [B, N, 2] and return (batch_size, graph)."""
        if graph.ndim == 2:
            return 1, graph[np.newaxis, :]
        if graph.ndim == 3:
            return graph.shape[0], graph
        raise ValueError("graph must have shape [N, 2] or [B, N, 2]")

    @staticmethod
    def _run_eval_episode(
        graph: np.ndarray,
        agent_num: int,
        agent,
        env,
        *,
        action_mode: str,
        info=None,
        augment: bool = True,
        run_times: int = 1,
    ) -> dict[str, Any]:
        batch_size, graph = EvalTools.check_graph(graph)
        samples_per_graph = 1

        start_time = time.time_ns()
        if augment:
            graph = GG.augment_xy_data_by_8_fold_numpy(graph)
            samples_per_graph *= 8

        if action_mode == "sample":
            graph = graph[:, np.newaxis, ...].repeat(run_times, axis=1)
            graph = graph.reshape(
                run_times * graph.shape[0],
                graph.shape[2],
                graph.shape[3],
            )
            samples_per_graph *= run_times

        result = agent.eval_episode(env, graph, agent_num, action_mode, info=info)
        elapsed = (time.time_ns() - start_time) / 1e9

        cost = result.cost.cpu().numpy()
        old_cost = result.new_cost.cpu().numpy()
        trajectory = result.trajectory
        finished_step = (
            result.finished_step.cpu().numpy()
            if result.finished_step is not None
            else None
        )

        selected_trajectory = []
        if samples_per_graph > 1:
            raw_trajectory = trajectory
            cost, old_cost, trajectory, finished_step = EvalTools._select_best_augmented(
                cost,
                old_cost,
                trajectory,
                finished_step,
                batch_size,
                samples_per_graph,
            )
            if not isinstance(raw_trajectory, np.ndarray):
                selected_trajectory = trajectory
                trajectory = raw_trajectory

        return {
            "batch_size": int(batch_size),
            "cost": cost,
            "old_cost": old_cost,
            "trajectory": trajectory,
            "selected_trajectory": selected_trajectory,
            "finished_step": finished_step,
            "elapsed": elapsed,
        }

    @staticmethod
    def eval_greedy(
        graph: np.ndarray,
        agent_num: int,
        agent,
        env,
        info=None,
        instance_name: str = "mtsp",
        augment: bool = True,
    ):
        _ = instance_name
        stat = EvalTools._run_eval_episode(
            graph,
            agent_num,
            agent,
            env,
            action_mode="greedy",
            info=info,
            augment=augment,
        )
        trajectory = _compress_trajectory(
            env,
            stat["trajectory"],
            stat["selected_trajectory"],
        )

        finished_step = stat["finished_step"]
        finished_step_mean = (
            float(np.mean(finished_step))
            if finished_step is not None
            else 0.0
        )

        return (
            float(np.mean(stat["old_cost"])),
            float(np.mean(stat["cost"])),
            trajectory,
            stat["elapsed"],
            finished_step_mean,
        )

    @staticmethod
    def eval_sample(
        graph: np.ndarray,
        agent_num: int,
        agent,
        env,
        info=None,
        augment: bool = True,
        run_times: int = 32,
        instance_name: str = "mtsp",
    ):
        _ = instance_name
        stat = EvalTools._run_eval_episode(
            graph,
            agent_num,
            agent,
            env,
            action_mode="sample",
            info=info,
            augment=augment,
            run_times=run_times,
        )
        trajectory = _compress_trajectory(
            env,
            stat["trajectory"],
            stat["selected_trajectory"],
        )

        finished_step = stat["finished_step"]
        finished_step_mean = (
            float(np.mean(finished_step))
            if finished_step is not None
            else 0.0
        )

        return (
            float(np.mean(stat["old_cost"])),
            float(np.mean(stat["cost"])),
            trajectory,
            stat["elapsed"],
            finished_step_mean,
        )

    @staticmethod
    def eval_greedy_stats(
        graph: np.ndarray,
        agent_num: int,
        agent,
        env,
        info=None,
        augment: bool = True,
    ) -> dict[str, Any]:
        stat = EvalTools._run_eval_episode(
            graph,
            agent_num,
            agent,
            env,
            action_mode="greedy",
            info=info,
            augment=augment,
        )
        finished_step = stat["finished_step"]
        finished_values = (
            EvalTools._to_instance_values(finished_step)
            if finished_step is not None
            else np.zeros((stat["batch_size"],), dtype=np.float32)
        )

        return {
            "cost_mean": float(np.mean(EvalTools._to_instance_values(stat["cost"]))),
            "trajectory": _compress_trajectory(
                env,
                stat["trajectory"],
                stat["selected_trajectory"],
            ),
            "elapsed": stat["elapsed"],
            "finished_step_mean": float(np.mean(finished_values)),
            "cost_values": EvalTools._to_instance_values(stat["cost"]),
            "finished_step_values": finished_values,
            "batch_size": stat["batch_size"],
        }

    @staticmethod
    def eval_sample_stats(
        graph: np.ndarray,
        agent_num: int,
        agent,
        env,
        info=None,
        augment: bool = True,
        run_times: int = 32,
    ) -> dict[str, Any]:
        stat = EvalTools._run_eval_episode(
            graph,
            agent_num,
            agent,
            env,
            action_mode="sample",
            info=info,
            augment=augment,
            run_times=run_times,
        )
        finished_step = stat["finished_step"]
        finished_values = (
            EvalTools._to_instance_values(finished_step)
            if finished_step is not None
            else np.zeros((stat["batch_size"],), dtype=np.float32)
        )

        return {
            "cost_mean": float(np.mean(EvalTools._to_instance_values(stat["cost"]))),
            "trajectory": _compress_trajectory(
                env,
                stat["trajectory"],
                stat["selected_trajectory"],
            ),
            "elapsed": stat["elapsed"],
            "finished_step_mean": float(np.mean(finished_values)),
            "cost_values": EvalTools._to_instance_values(stat["cost"]),
            "finished_step_values": finished_values,
            "batch_size": stat["batch_size"],
        }
