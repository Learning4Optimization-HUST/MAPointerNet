"""Episode Runner for StopFlat model.

This module contains the EpisodeRunner class which handles episode execution
for both training and evaluation modes.

Key responsibilities:
- Running full training episodes with gradient tracking
- Running evaluation episodes without gradients
- Recording episode data (log probabilities, entropy, costs, etc.)
- Computing episode outputs (advantages, finished steps, etc.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from configs.train_config import TrainConfig
from algorithm.attn.policy_engine import PolicyEngine
from tools.data.tensor_utils import _convert_tensor


_OPTIONAL_STEP_INFO_KEYS = (
    "stay_prob",
    "move_logp",
    "move_entropy",
    "active_agent_mask",
)
_OPTIONAL_ENV_INFO_KEYS = (
    "allow_heterogeneous_agents",
    "agent_num_tensor",
    "agent_mask",
    "max_agent",
)


def _optional_env_info_keys() -> tuple[str, str, str, str]:
    return _OPTIONAL_ENV_INFO_KEYS


def _apply_optional_env_flags(
    target: dict,
    *,
    copy_export_tensors: bool | None = None,
    export_costs_as_numpy: bool | None = None,
    minimal_step_info: bool | None = None,
) -> None:
    optional_flags = {
        "copy_export_tensors": copy_export_tensors,
        "export_costs_as_numpy": export_costs_as_numpy,
        "minimal_step_info": minimal_step_info,
    }
    for key, value in optional_flags.items():
        if value is not None:
            target[key] = bool(value)


def _apply_optional_env_info_entries(target: dict, info: dict) -> None:
    for key in _optional_env_info_keys():
        if key in info:
            target[key] = info[key]


def _normalize_info_dict(info: Optional[dict]) -> dict:
    return {} if info is None else dict(info)


def _enabled_with_nonzero_coef(
    config: TrainConfig,
    *,
    use_attr: str,
    coef_attr: str,
    default_use: bool,
) -> bool:
    return bool(getattr(config, use_attr, default_use)) and float(
        getattr(config, coef_attr, 0.0)
    ) != 0.0


def _build_optional_step_info_pairs() -> tuple[tuple[str, str], ...]:
    """Build (info_key, episode_state_list_key) pairs for step info recording."""
    return tuple((key, f"{key}_list") for key in _OPTIONAL_STEP_INFO_KEYS)


@dataclass
class EpisodeResult:
    """Output from RL episode execution.

    All tensors are on the same device as the model.
    """

    act_logp: Tensor  # [B, A, T] - log probabilities of actions
    act_entropy: Tensor  # scalar - mean action entropy
    costs: np.ndarray  # [B, A] - per-agent costs
    advantages: Optional[Tensor]  # [B, 1] - action advantages (filled by Agent)
    move_advantages: Optional[Tensor]  # [B, 1] - move advantages (filled by Agent)
    finished_step: Tensor  # [B] - number of steps each episode took
    sample_mask: Tensor  # [B, T] - valid step mask
    avg_stay_prob: Optional[Tensor]  # scalar - average stay probability
    move_logits: Optional[Tensor]  # [B, A, T] - move logits history
    # Move REINFORCE
    move_logp: Optional[Tensor]  # [B, A, T]
    move_entropy: Optional[Tensor]  # [B, A, T]
    active_agent_mask: Optional[Tensor]  # [B, A, T] - effective active agent mask for logging
    step_adv_zero_ratio: Optional[float] = None  # Fraction of zero step-adv values when computed


@dataclass
class EvalResult:
    """Output from evaluation episode execution.

    All tensors are detached (no gradients) and on the same device as the model.
    """

    cost: Tensor  # [B] - maximum cost per episode
    new_cost: Tensor  # [B] - maximum new costs per episode
    trajectory: Any  # The trajectory data from environment
    finished_step: Optional[Tensor]  # [B] - number of steps each episode took


class EpisodeRunner:
    """Handles episode execution for MTSP RL training and evaluation.

    The EpisodeRunner is responsible for:
    - Running training episodes with gradient tracking
    - Running evaluation episodes in inference mode
    - Recording episode trajectory data
    - Computing final episode outputs (rewards, advantages, etc.)

    Args:
        model: The neural network model
        policy_engine: PolicyEngine for action selection
        config: Training configuration
        device: Torch device for computations
    """

    def __init__(
        self,
        model: torch.nn.Module,
        policy_engine: PolicyEngine,
        config: TrainConfig,
        device: torch.device,
    ):
        self.model = model
        self.policy_engine = policy_engine
        self.config = config
        self.device = device
        self._current_agent_num: Optional[int] = None
        self._env_returns_tensors = False
        self._use_joint_action_entropy = getattr(config, "use_joint_action_entropy", False)

    def reset_graph(self, graph: Tensor, agent_num: int) -> None:
        """Initialize model state for a new graph batch."""
        self._current_agent_num = agent_num
        graph_t = _convert_tensor(graph, device=self.device)
        self.model.init_city(graph_t, agent_num, repeat_times=1)

    def update_tanh_clip(self, tanh_clip: float) -> None:
        """Update tanh clipping value in model."""
        self.model.update_tanh_clip(tanh_clip)

    def run_episode(
        self,
        env,
        batch_graph: Tensor,
        agent_num: int,
        info: Optional[dict] = None,
        agent_mask: Optional[Tensor] = None,
    ) -> EpisodeResult:
        """Run RL episode and return structured result.

        Args:
            env: MTSP environment
            batch_graph: Graph coordinates [B, num_cities, 2]
            agent_num: Number of agents
            info: Additional info dict
            agent_mask: Optional agent validity mask (TODO: heterogeneous)

        Returns:
            EpisodeResult with all training data
        """
        info = _normalize_info_dict(info)

        # Trainer path: avoid env.set_runtime() to prevent per-episode RNG reseeding.
        reset_config = self._build_env_reset_config(
            batch_graph=batch_graph,
            agent_num=agent_num,
            info=info,
            store_trajectory=False,
            copy_export_tensors=False,
            export_costs_as_numpy=False,
            minimal_step_info=True,
        )
        states, env_info = env.reset(config=reset_config, graph=batch_graph)
        self._env_returns_tensors = isinstance(states, torch.Tensor)

        graph = env_info["graph"]
        self.reset_graph(graph, agent_num)

        collect_entropy = self._should_collect_entropy()
        episode_state = self._init_episode_state(
            collect_entropy=collect_entropy,
        )

        done = False
        while not done:
            states, env_info, done = self._run_episode_step(
                env, states, env_info, info, episode_state
            )

        return self._compute_episode_outputs(episode_state, env_info)

    def _build_env_reset_config(
        self,
        batch_graph: Tensor,
        agent_num: int,
        info: dict,
        *,
        store_trajectory: bool,
        copy_export_tensors: bool | None = None,
        export_costs_as_numpy: bool | None = None,
        minimal_step_info: bool | None = None,
    ) -> dict:
        """Build environment reset config for env.reset(config=...)."""
        reset_config = {
            "cities": int(batch_graph.shape[1]),
            "salesmen": int(agent_num),
            "mode": "fixed",
            "N_aug": int(batch_graph.shape[0]),
            "use_conflict_model": bool(info.get("use_conflict_model", False)),
            "store_trajectory": bool(store_trajectory),
        }
        _apply_optional_env_flags(
            reset_config,
            copy_export_tensors=copy_export_tensors,
            export_costs_as_numpy=export_costs_as_numpy,
            minimal_step_info=minimal_step_info,
        )
        _apply_optional_env_info_entries(reset_config, info)
        return reset_config

    def _build_env_runtime_kwargs(
        self,
        batch_graph: Tensor,
        agent_num: int,
        info: dict,
        *,
        store_trajectory: bool,
        copy_export_tensors: bool | None = None,
        export_costs_as_numpy: bool | None = None,
        minimal_step_info: bool | None = None,
    ) -> dict:
        """Build environment runtime kwargs for set_runtime()."""
        runtime_kwargs = {
            "cities": int(batch_graph.shape[1]),
            "salesmen": int(agent_num),
            "mode": "fixed",
            "problem_size": int(batch_graph.shape[0]),
            "use_conflict_model": bool(info.get("use_conflict_model", False)),
            "store_trajectory": bool(store_trajectory),
        }
        _apply_optional_env_flags(
            runtime_kwargs,
            copy_export_tensors=copy_export_tensors,
            export_costs_as_numpy=export_costs_as_numpy,
            minimal_step_info=minimal_step_info,
        )
        _apply_optional_env_info_entries(runtime_kwargs, info)
        return runtime_kwargs

    @staticmethod
    def _apply_env_runtime(env, runtime_kwargs: dict) -> None:
        set_runtime = getattr(env, "set_runtime", None)
        if callable(set_runtime):
            set_runtime(**runtime_kwargs)

    def _init_episode_state(
        self,
        *,
        collect_entropy: bool = True,
    ) -> dict:
        """Initialize episode tracking containers."""
        optional_step_info_pairs = _build_optional_step_info_pairs()
        optional_step_info_keys = tuple(key for key, _ in optional_step_info_pairs)
        state = {
            "act_logp_list": [],
            "act_ent_list": [],
            "activate_list": [],
            "stay_prob_list": [],
            "move_logits_list": [],  # move gate logits
            "move_logp_list": [],
            "move_entropy_list": [],
            "active_agent_mask_list": [],  # FreeRL effective active agents per step
            "collect_entropy": bool(collect_entropy),
            "optional_step_info_keys": optional_step_info_keys,
            "optional_step_info_pairs": optional_step_info_pairs,
        }
        return state

    def _should_collect_entropy(self) -> bool:
        """Whether rollout should retain per-step entropy tensors."""
        return _enabled_with_nonzero_coef(
            self.config,
            use_attr="use_entropy_loss",
            coef_attr="entropy_coef",
            default_use=True,
        )

    def _run_episode_step(
        self,
        env,
        states: Tensor,
        env_info: dict,
        info: dict,
        episode_state: dict,
    ) -> Tuple[Tensor, dict, bool]:
        """Execute single episode step.

        Returns:
            Tuple of (new_states, new_env_info, done)
        """
        activate = env_info.get("activate")
        dones = env_info.get("dones")
        self._record_activate_mask(episode_state, activate, dones)

        states_t, salesmen_masks_t = self._prepare_step_policy_inputs(
            states, env_info, info
        )

        acts, act_logp, act_nf, act_entropy = self._get_step_actions(
            states_t, salesmen_masks_t, info
        )

        self._record_step_data(episode_state, act_logp, act_entropy, info)

        step_actions = self._resolve_step_actions(acts, act_nf)
        states, _, done, env_info = env.step(step_actions)

        # Use env.step returned done directly; avoid redundant dones aggregation.
        return states, env_info, bool(done)

    def _record_activate_mask(
        self, episode_state: dict, activate: Any, dones: Any = None
    ) -> None:
        """Record activation mask for current step.

        Args:
            episode_state: Episode state dict to update
            activate: Activation mask from environment
        """
        if activate is None and dones is not None:
            activate = ~self._to_bool_tensor(dones)
        if activate is not None:
            episode_state["activate_list"].append(self._to_bool_tensor(activate))

    def _get_step_actions(
        self, states_t: Tensor, salesmen_masks_t: Tensor, info: dict
    ) -> Tuple:
        """Get actions for the current step.

        Args:
            states_t: State tensor on device
            salesmen_masks_t: Salesmen mask tensor on device
            info: Info dict containing masks

        Returns:
            Tuple of (acts, act_logp, act_nf, act_entropy)
        """
        action_to_numpy = not self._env_returns_tensors
        return self.policy_engine.predict(
            states_t, salesmen_masks_t, info, to_numpy=action_to_numpy
        )

    def _prepare_step_policy_inputs(
        self,
        states: Tensor,
        env_info: dict,
        info: dict,
    ) -> Tuple[Tensor, Tensor]:
        """Prepare model inputs for one step and update policy info masks."""
        salesmen_masks = env_info["salesmen_masks"]
        city_mask = env_info["city_mask"]
        dones = env_info.get("dones")

        states_t, salesmen_masks_t, city_mask_t, dones_t = self._prepare_step_inputs(
            states, salesmen_masks, city_mask, dones
        )
        info["city_mask"] = city_mask_t
        info["dones"] = dones_t
        return states_t, salesmen_masks_t

    def _resolve_step_actions(self, acts, acts_no_conflict):
        """Resolve env step actions (prefer conflict-resolved actions when available)."""
        return acts_no_conflict if acts_no_conflict is not None else acts

    def _record_step_data(
        self,
        episode_state: dict,
        act_logp: Tensor,
        act_entropy: Tensor,
        info: dict,
    ) -> None:
        """Record training data from current step.

        Args:
            episode_state: Episode state dict to update
            act_logp: Action log probabilities
            act_entropy: Action entropy
            info: Info dict containing stay_prob, move_logits/move_*, and active-agent masks
        """
        episode_state["act_logp_list"].append(act_logp)
        if episode_state.get("collect_entropy", True):
            episode_state["act_ent_list"].append(act_entropy)

        # Record optional fields
        step_info_pairs = episode_state.get("optional_step_info_pairs")
        if step_info_pairs is None:
            step_info_pairs = tuple(
                (key, f"{key}_list")
                for key in episode_state.get(
                    "optional_step_info_keys", _OPTIONAL_STEP_INFO_KEYS
                )
            )
        for info_key, state_key in step_info_pairs:
            value = info.get(info_key)
            if value is not None:
                episode_state[state_key].append(value)

        # move_logits needs special handling (squeeze dimension)
        move_logits = info.get("move_logits")
        if move_logits is not None:
            episode_state["move_logits_list"].append(move_logits.squeeze(1))

    def _prepare_step_inputs(
        self,
        states,
        salesmen_masks,
        city_mask,
        dones,
    ):
        """Convert and invert mask tensors for model input.

        Mask semantics:
        - Environment: mask=True means city/agent is AVAILABLE
        - Model: mask=True means city/agent is UNAVAILABLE

        This method inverts environment bool masks before passing to model.

        Mask dtype handling:
        - bool masks: env True=available -> model True=unavailable (invert)
        - float masks: env 1=available (keep). For attention masks in this codebase:
            - float mask uses 1=available / 0=unavailable (see mask handling in attention code)
        """
        states_t = _convert_tensor(states, device=self.device)
        # IMPORTANT (autograd safety):
        # When env.return_tensors=True, some envs reuse a single internal state buffer and
        # mutate it in-place each step for performance. In REINFORCE we keep the computation
        # graph across many steps and backprop at episode end, so model inputs must remain
        # immutable after each forward. Snapshot states to avoid inplace-version errors.
        if self._env_returns_tensors and torch.is_grad_enabled():
            states_t = states_t.clone()

        salesmen_masks_t = self._convert_env_mask_to_model(salesmen_masks, "agent_city_mask")
        city_mask_t = self._convert_env_mask_to_model(city_mask, "city_mask")
        dones_t = self._to_bool_tensor(dones) if dones is not None else None
        return states_t, salesmen_masks_t, city_mask_t, dones_t

    def _convert_env_mask_to_model(self, value, mask_name: str = "mask") -> Tensor:
        """Convert mask from env semantics to model semantics.

        Env semantics:
            - bool: True = available
            - float/int: 1 = available, 0 = unavailable

        Model semantics:
            - bool: True = unavailable

        Args:
            value: The mask value to convert
            mask_name: Name of the mask for error messages

        Returns:
            Boolean tensor where True means unavailable
        """
        mask = _convert_tensor(value, device=self.device)
        if mask.dtype == torch.bool:
            env_available = mask
        elif mask.dtype.is_floating_point:
            env_available = mask > 0.5
        elif mask.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            env_available = mask > 0
        else:
            raise ValueError(f"Unsupported {mask_name} dtype: {mask.dtype}")
        return ~env_available

    def _to_bool_tensor(self, value) -> Optional[Tensor]:
        """Convert value to boolean tensor on device."""
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=torch.bool)
        return _convert_tensor(value, device=self.device, dtype=torch.bool)

    def _stack_and_permute(self, data_list: list, dims: tuple) -> Optional[Tensor]:
        """Stack list of tensors and permute dimensions.

        Args:
            data_list: List of tensors to stack
            dims: Permute dimensions (e.g., (1, 2, 0) for [T, B, A] -> [B, A, T])

        Returns:
            Stacked and permuted tensor, or None if list is empty
        """
        if not data_list:
            return None
        stacked = torch.stack(data_list, dim=0)
        return stacked.permute(*dims)

    def _compute_episode_outputs(
        self,
        episode_state: dict,
        env_info: dict,
    ) -> EpisodeResult:
        """Compute final episode outputs from tracked data."""
        # Stack tracked tensors
        act_logp = torch.stack(episode_state["act_logp_list"], dim=-1)
        stay_probs = (
            torch.stack(episode_state["stay_prob_list"], dim=-1)
            if episode_state["stay_prob_list"]
            else None
        )

        # Stack and permute optional tensors using helper
        move_logits = self._stack_and_permute(episode_state["move_logits_list"], (1, 2, 0))  # [T, B, A] -> [B, A, T]
        move_logp = self._stack_and_permute(episode_state["move_logp_list"], (1, 2, 0))  # [T, B, A] -> [B, A, T]
        move_entropy = self._stack_and_permute(episode_state["move_entropy_list"], (1, 2, 0))  # [T, B, A] -> [B, A, T]
        active_agent_mask = self._stack_and_permute(episode_state["active_agent_mask_list"], (1, 2, 0))  # [T, B, A] -> [B, A, T]

        # Build sample mask from activate list
        sample_mask = self._build_sample_mask(act_logp, episode_state["activate_list"])
        finished_step = torch.count_nonzero(sample_mask, dim=-1)

        # Reduce action entropy only when collected; otherwise keep exact zero behavior.
        if episode_state["act_ent_list"]:
            act_ent = torch.stack(episode_state["act_ent_list"], dim=-1)
            act_entropy = self._reduce_action_entropy(
                act_ent, finished_step, sample_mask=sample_mask
            )
        else:
            act_entropy = act_logp.new_zeros(())

        costs = (
            env_info["final_costs"]
            if "final_costs" in env_info
            else env_info["costs"]
        )

        avg_stay_prob = None
        if stay_probs is not None:
            avg_stay_prob = self._compute_avg_stay_prob(
                stay_probs, sample_mask
            )

        # Return EpisodeResult (advantages will be computed by TrainingManager)
        return EpisodeResult(
            act_logp=act_logp,
            act_entropy=act_entropy,
            costs=costs,
            advantages=None,  # Filled by Agent (action advantage)
            move_advantages=None,  # Filled by Agent (move advantage)
            finished_step=finished_step,
            sample_mask=sample_mask,
            avg_stay_prob=avg_stay_prob,
            move_logits=move_logits,
            move_logp=move_logp,
            move_entropy=move_entropy,
            active_agent_mask=active_agent_mask,
        )

    def _build_sample_mask(
        self,
        act_logp: Tensor,
        activate_list: List[Tensor],
    ) -> Tensor:
        """Build boolean mask for valid steps."""
        if activate_list:
            activate_mask = torch.stack(activate_list, dim=1)
            return activate_mask.to(device=act_logp.device, dtype=torch.bool)

        # Fallback: all steps valid
        steps = act_logp.size(-1)
        return torch.ones(
            act_logp.size(0), steps, device=act_logp.device, dtype=torch.bool
        )

    def _reduce_action_entropy(
        self, act_ent_seq: Tensor, finished_step: Tensor, sample_mask: Optional[Tensor] = None
    ) -> Tensor:
        """Reduce action entropy sequence to single value."""
        if sample_mask is not None:
            # [B, T] -> [B, 1, T] for broadcasting over agents
            mask_expanded = sample_mask[:, None, :].to(dtype=act_ent_seq.dtype, device=act_ent_seq.device)
            act_ent_seq = act_ent_seq * mask_expanded

        if self._use_joint_action_entropy:
            # Sum over steps then agents: [B, A, T] -> [B]
            act_ent_sum = act_ent_seq.sum(dim=-1).sum(dim=-1)
        else:
            # Mean over agents, then sum over active steps: [B, A, T] -> [B]
            act_ent_sum = act_ent_seq.mean(dim=-2).sum(dim=-1)
        # Clamp finished_step to avoid division by zero
        finished_step_safe = finished_step.float().clamp(min=1)
        result = (act_ent_sum / finished_step_safe).mean()
        # Ensure result is valid
        return torch.nan_to_num(result, nan=0.0, posinf=10.0, neginf=0.0)

    def _compute_avg_stay_prob(
        self,
        stay_probs: Tensor,
        sample_mask: Tensor,
    ) -> Optional[Tensor]:
        """Compute average squared stay probability."""
        if stay_probs is None:
            return None

        stay_probs, sample_mask = self._align_step_tensors(stay_probs, sample_mask)

        active_mask = sample_mask[:, None, :]
        active_steps = active_mask.sum().clamp(min=1)
        active_count = active_steps * stay_probs.size(1)
        return (stay_probs**2 * active_mask).sum() / active_count

    def _align_step_tensors(self, *tensors: Tensor) -> tuple[Tensor, ...]:
        """Align multiple tensors by truncating the last dimension to min steps."""
        min_steps = min(t.size(-1) for t in tensors)
        return tuple(t[..., :min_steps] for t in tensors)

    def eval_episode(
        self,
        env,
        batch_graph: Tensor,
        agent_num: int,
        exploit_mode: str = "sample",
        info: Optional[dict] = None,
    ) -> EvalResult:
        """Run evaluation episode.

        Args:
            env: MTSP environment
            batch_graph: Graph coordinates
            agent_num: Number of agents
            exploit_mode: Action selection mode
            info: Additional info

        Returns:
            EvalResult containing cost, new_cost, trajectory, finished_step as tensors
        """
        with torch.inference_mode():
            eval_info = self._run_eval_episode(
                env, batch_graph, agent_num, exploit_mode, info
            )
            # Convert to tensors if needed (environment may return numpy arrays)
            costs = eval_info["costs"]
            if isinstance(costs, np.ndarray):
                costs = torch.from_numpy(costs)

            cost = torch.max(costs, dim=1)[0]  # [B]
            trajectory = eval_info.get("trajectories")
            finished_step = eval_info.get("finished_step", None)

            # Always keep as detached tensor if present
            if finished_step is not None:
                if isinstance(finished_step, torch.Tensor):
                    finished_step = finished_step.detach()
                else:
                    # Convert non-tensor to tensor
                    finished_step = torch.as_tensor(finished_step)

            new_cost = torch.max(costs, dim=1)[0]  # [B]

            return EvalResult(
                cost=cost,
                new_cost=new_cost,
                trajectory=trajectory,
                finished_step=finished_step,
            )

    def _run_eval_episode(
        self,
        env,
        batch_graph: Tensor,
        agent_num: int,
        exploit_mode: str,
        info: Optional[dict],
    ) -> dict:
        """Run evaluation episode and return env_info."""
        info = _normalize_info_dict(info)
        use_set_runtime = bool(info.get("allow_set_runtime", False))
        if use_set_runtime:
            runtime_kwargs = self._build_env_runtime_kwargs(
                batch_graph=batch_graph,
                agent_num=agent_num,
                info=info,
                store_trajectory=bool(
                    info.get("store_trajectory", getattr(self.config, "store_trajectory", False))
                ),
                copy_export_tensors=False,
                export_costs_as_numpy=False,
                minimal_step_info=True,
            )
            self._apply_env_runtime(env, runtime_kwargs)
            states, env_info = env.reset(graph=batch_graph)
        else:
            reset_config = self._build_env_reset_config(
                batch_graph=batch_graph,
                agent_num=agent_num,
                info=info,
                store_trajectory=bool(
                    info.get("store_trajectory", getattr(self.config, "store_trajectory", False))
                ),
                copy_export_tensors=False,
                export_costs_as_numpy=False,
                minimal_step_info=True,
            )
            states, env_info = env.reset(config=reset_config, graph=batch_graph)
        self._env_returns_tensors = isinstance(states, torch.Tensor)

        graph = env_info["graph"]
        self.reset_graph(graph, agent_num)

        done = False
        while not done:
            states, env_info, done = self._run_eval_step(
                env, states, env_info, exploit_mode, info
            )

        return env_info

    def _run_eval_step(
        self,
        env,
        states: Tensor,
        env_info: dict,
        exploit_mode: str,
        info: dict,
    ) -> Tuple[Tensor, dict, bool]:
        """Execute single evaluation step.

        Args:
            env: MTSP environment
            states: Current states
            env_info: Environment info dict
            exploit_mode: Action selection mode
            info: Info dict for masks

        Returns:
            Tuple of (new_states, new_env_info, done)
        """
        states_t, salesmen_masks_t = self._prepare_step_policy_inputs(
            states, env_info, info
        )

        action_to_numpy = not self._env_returns_tensors
        acts, act_nf = self.policy_engine.exploit(
            states_t, salesmen_masks_t, action_mode=exploit_mode, info=info, to_numpy=action_to_numpy
        )

        step_actions = self._resolve_step_actions(acts, act_nf)
        states, _, done, env_info = env.step(step_actions)

        return states, env_info, bool(done)
