"""Shared setup helpers for evaluation scripts."""

from typing import Type

import torch

from envs.mtsp.m3tsp_env import M3TSP6DEnv
from tools.project_utils import resolve_path


def setup_torch_backend(config) -> None:
    if config.use_gpu and torch.cuda.is_available() and config.use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def build_env(config, env_cls: Type[M3TSP6DEnv] = M3TSP6DEnv):
    return env_cls(config)


def build_agent(config, agent_cls, model_cls):
    if agent_cls is None or model_cls is None:
        raise ValueError("agent_cls and model_cls must be provided.")
    config.model_dir = str(resolve_path(config.model_dir))
    agent = agent_cls(config, model_cls, eval_mode=True)
    agent.load_model(config.agent_id)
    return agent


def build_eval_context(config, agent_cls, model_cls, env_cls: Type[M3TSP6DEnv] = M3TSP6DEnv):
    setup_torch_backend(config)
    env = build_env(config, env_cls=env_cls)
    # Keep evaluator agent_state dim aligned with env state slicing semantics.
    if hasattr(env, "dim"):
        expected_agent_dim = int(getattr(env, "dim")) - 1
        if getattr(config, "agent_dim", None) != expected_agent_dim:
            setattr(config, "agent_dim", expected_agent_dim)
    agent = build_agent(config, agent_cls=agent_cls, model_cls=model_cls)
    return agent, env
