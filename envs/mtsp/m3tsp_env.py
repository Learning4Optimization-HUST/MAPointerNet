
import math
from collections.abc import Mapping
from typing import Any, Tuple

import numpy as np
import torch
from torch import Tensor

from configs.env_config import EnvConfig
from configs.eval_config import EvalConfig
from configs.train_config import TrainConfig
from tools.graph_generator import GraphGenerator as GG

DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FP_DTYPE = torch.float32
ACC_DTYPE = torch.float32
ConfigLike = EnvConfig | TrainConfig | EvalConfig


def _build_graph_plot():
    from tools.visualization.graph_plot import GraphPlot

    return GraphPlot()


def _np2th(
    x,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    target_device = device or DEFAULT_DEVICE
    tgt_dtype = dtype or FP_DTYPE
    if isinstance(x, torch.Tensor):
        return x.to(target_device)

    if isinstance(x, np.ndarray):
        if x.dtype == np.bool_:
            return torch.as_tensor(x, device=target_device, dtype=torch.bool)
        if np.issubdtype(x.dtype, np.integer):
            return torch.as_tensor(x, device=target_device, dtype=torch.long)
        return torch.as_tensor(x, device=target_device, dtype=FP_DTYPE)

    return torch.as_tensor(x, device=target_device, dtype=tgt_dtype)


def _th2np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x


class M3TSP6DEnv:
    """Standalone optimized 7D MTSP environment.

    This class is intentionally independent from `M3TSPEnv` and
    `M3TSPEssential7DEnv` (no inheritance). It keeps the same reset/step
    dynamics, masks, rewards and termination semantics while exposing
    the 7D state contract used by essential-7d/7dopt variants.
    """

    def __init__(self, cfg: ConfigLike | None = None) -> None:
        self.finished_step = None
        self.stage_2: torch.Tensor | None = None
        self.cur_pos: torch.Tensor | None = None
        self.cities = 50
        self.salesmen = 5
        self.seed = None
        self.mode = "rand"
        self.problem_size = 1
        self.use_conflict_model = False
        self.graph_acc: torch.Tensor | None = None
        self._state_buf: torch.Tensor | None = None
        self._cities_per_agent_ratio: torch.Tensor | None = None
        self._zero_pos: torch.Tensor | None = None
        self.dim = 6

        self.step_count = 0
        self.max_steps = None
        self.timeout_penalty = 50.0
        self.use_max_steps = True
        self.timeout_mask: torch.Tensor | None = None
        self.graph: torch.Tensor | None = None
        self.graph_matrix: torch.Tensor | None = None
        self.trajectories: np.ndarray | torch.Tensor | None = None
        self.costs: torch.Tensor | None = None
        self.mask: torch.Tensor | None = None
        self.traj_stages: torch.Tensor | None = None
        self.salesmen_mask: torch.Tensor | None = None
        self.actions: torch.Tensor | None = None
        self.ori_actions: torch.Tensor | None = None
        self.conflict_count_exp: torch.Tensor | None = None
        self.conflict_count: torch.Tensor | None = None
        self.dones: torch.Tensor | None = None
        self.states: torch.Tensor | None = None
        self.batch_indices: torch.Tensor | None = None
        self.batch_salesmen_indices: torch.Tensor | None = None
        self.rewards: torch.Tensor | None = None
        self.done: bool = False
        self._min_distance: np.ndarray | None = None

        self.device = DEFAULT_DEVICE
        self.return_tensors = False
        self.store_trajectory = True
        # Safety default: keep exported torch tensors detached+cloned unless
        # runtime explicitly disables copying for internal fast paths.
        self.copy_export_tensors = True
        self.export_costs_as_numpy = True
        # Optional runtime fast path: emit only policy-required step info fields.
        self.minimal_step_info = False

        self._progress_buf: torch.Tensor | None = None
        self._salesmen_mask_buf: torch.Tensor | None = None
        self._city_pair_dist: torch.Tensor | None = None
        self._city_pair_dist_flat: torch.Tensor | None = None
        self._city_pair_dist_1d: torch.Tensor | None = None
        self._city_pair_rows: torch.Tensor | None = None
        self._city_row_max: torch.Tensor | None = None
        self._city_row_max_flat: torch.Tensor | None = None
        self._batch_agent_indices: torch.Tensor | None = None
        self._batch_base_offsets: torch.Tensor | None = None
        self._batch_city_offsets: torch.Tensor | None = None

        self._apply_cfg(cfg)
        self._refresh_rng_and_generator()

    @staticmethod
    def _ensure_cfg_type(cfg: ConfigLike | None) -> None:
        if cfg is not None and isinstance(cfg, Mapping):
            raise TypeError(
                "M3TSP6DEnv expects a configs.* object, not a dict-like mapping."
            )

    def _apply_cfg(self, cfg: ConfigLike | None) -> None:
        self._ensure_cfg_type(cfg)
        if cfg is None:
            return

        if hasattr(cfg, "city_num"):
            self.cities = int(getattr(cfg, "city_num"))
        if hasattr(cfg, "agent_num"):
            self.salesmen = int(getattr(cfg, "agent_num"))
        if hasattr(cfg, "seed"):
            self.seed = int(getattr(cfg, "seed"))
        if hasattr(cfg, "mode"):
            self.mode = str(getattr(cfg, "mode"))
        if hasattr(cfg, "problem_size"):
            self.problem_size = int(getattr(cfg, "problem_size"))
        if hasattr(cfg, "use_conflict_model"):
            self.use_conflict_model = bool(getattr(cfg, "use_conflict_model"))
        if hasattr(cfg, "store_trajectory"):
            self.store_trajectory = bool(getattr(cfg, "store_trajectory"))
        if hasattr(cfg, "copy_export_tensors"):
            self.copy_export_tensors = bool(getattr(cfg, "copy_export_tensors"))
        if hasattr(cfg, "export_costs_as_numpy"):
            self.export_costs_as_numpy = bool(getattr(cfg, "export_costs_as_numpy"))
        if hasattr(cfg, "minimal_step_info"):
            self.minimal_step_info = bool(getattr(cfg, "minimal_step_info"))
        if hasattr(cfg, "use_max_steps"):
            self.use_max_steps = bool(getattr(cfg, "use_max_steps"))
        if hasattr(cfg, "timeout_penalty"):
            self.timeout_penalty = float(getattr(cfg, "timeout_penalty"))

        explicit_return_tensors = getattr(cfg, "return_tensors", None)
        if explicit_return_tensors is not None:
            self.return_tensors = bool(explicit_return_tensors)

        if hasattr(cfg, "use_gpu"):
            use_gpu = bool(getattr(cfg, "use_gpu")) and torch.cuda.is_available()
            cuda_id = int(getattr(cfg, "cuda_id", 0))
            self.device = torch.device(f"cuda:{cuda_id}") if use_gpu else torch.device("cpu")
            if explicit_return_tensors is None:
                self.return_tensors = bool(use_gpu)
        elif hasattr(cfg, "device"):
            self.device = torch.device(str(getattr(cfg, "device")))

        if bool(getattr(cfg, "allow_heterogeneous_agents", False)):
            raise NotImplementedError(
                "heterogeneous agents are not supported in M3TSP6DEnv"
            )

    def _refresh_rng_and_generator(self) -> None:
        if self.seed is not None:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
        self.GG = GG(self.problem_size, self.cities, 2, self.seed)

    def _sync_graph_generator_shape(self) -> None:
        """Sync GraphGenerator dimensions without touching global RNG state."""
        if hasattr(self, "GG") and self.GG is not None:
            self.GG.batch_size = int(self.problem_size)
            self.GG.num = int(self.cities)
            self.GG.dim = 2

    def _apply_reset_config(self, config: Mapping[str, Any]) -> None:
        """Apply per-episode reset config without reseeding RNG."""
        if config.get("allow_heterogeneous_agents"):
            raise NotImplementedError(
                "heterogeneous agents are not supported in M3TSP6DEnv"
            )

        if "cities" in config:
            self.cities = int(config["cities"])
        if "salesmen" in config:
            self.salesmen = int(config["salesmen"])
        if "mode" in config:
            self.mode = str(config["mode"])
        if "N_aug" in config:
            self.problem_size = int(config["N_aug"])
        if "problem_size" in config:
            self.problem_size = int(config["problem_size"])
        if "use_conflict_model" in config:
            self.use_conflict_model = bool(config["use_conflict_model"])
        if "store_trajectory" in config:
            self.store_trajectory = bool(config["store_trajectory"])
        if "copy_export_tensors" in config:
            self.copy_export_tensors = bool(config["copy_export_tensors"])
        if "export_costs_as_numpy" in config:
            self.export_costs_as_numpy = bool(config["export_costs_as_numpy"])
        if "minimal_step_info" in config:
            self.minimal_step_info = bool(config["minimal_step_info"])
        if "use_max_steps" in config:
            self.use_max_steps = bool(config["use_max_steps"])
        if "timeout_penalty" in config:
            self.timeout_penalty = float(config["timeout_penalty"])
        if "return_tensors" in config:
            self.return_tensors = bool(config["return_tensors"])
        if "device" in config:
            self.device = torch.device(str(config["device"]))

        self._sync_graph_generator_shape()

    def set_runtime(
        self,
        *,
        problem_size: int | None = None,
        cities: int | None = None,
        salesmen: int | None = None,
        mode: str | None = None,
        use_conflict_model: bool | None = None,
        store_trajectory: bool | None = None,
        copy_export_tensors: bool | None = None,
        export_costs_as_numpy: bool | None = None,
        minimal_step_info: bool | None = None,
        allow_heterogeneous_agents: bool | None = None,
    ) -> None:
        if allow_heterogeneous_agents:
            raise NotImplementedError(
                "heterogeneous agents are not supported in M3TSP6DEnv"
            )

        if problem_size is not None:
            self.problem_size = int(problem_size)
        if cities is not None:
            self.cities = int(cities)
        if salesmen is not None:
            self.salesmen = int(salesmen)
        if mode is not None:
            self.mode = str(mode)
        if use_conflict_model is not None:
            self.use_conflict_model = bool(use_conflict_model)
        if store_trajectory is not None:
            self.store_trajectory = bool(store_trajectory)
        if copy_export_tensors is not None:
            self.copy_export_tensors = bool(copy_export_tensors)
        if export_costs_as_numpy is not None:
            self.export_costs_as_numpy = bool(export_costs_as_numpy)
        if minimal_step_info is not None:
            self.minimal_step_info = bool(minimal_step_info)

        self._refresh_rng_and_generator()

    @torch.no_grad()
    def _init(self, graph: np.ndarray | torch.Tensor | None = None) -> None:
        if graph is not None:
            tg = _np2th(graph, device=self.device)
            if tg.ndim == 2:
                tg = tg.unsqueeze(0)
            elif tg.ndim != 3:
                raise ValueError("graph must be [N,2] or [B,N,2]")
            self.graph = tg
            self.problem_size = self.graph.size(0)
        elif self.graph is None or self.mode == "rand":
            g_np = self.GG.generate(self.problem_size, self.cities, 2)
            self.graph = _np2th(g_np, device=self.device)

        self.graph_acc = (
            self.graph if self.graph.dtype == ACC_DTYPE else self.graph.to(dtype=ACC_DTYPE)
        )

        batch_size, num_agents, city_num = self.problem_size, self.salesmen, self.cities
        self._init_state_storage(batch_size, num_agents, city_num)

        cities_coord = self.graph_acc
        diff = cities_coord.unsqueeze(2) - cities_coord.unsqueeze(1)
        self._city_pair_dist = torch.norm(diff, dim=-1)
        self._city_pair_dist_flat = self._city_pair_dist.view(self.problem_size, -1)
        self._city_pair_dist_1d = self._city_pair_dist_flat.reshape(-1)
        self._city_row_max = self._city_pair_dist.max(dim=-1).values

        if self.device.type == "cuda":
            self._city_pair_rows = self._city_pair_dist.reshape(batch_size * city_num, city_num)
            self._city_row_max_flat = self._city_row_max.reshape(-1)
            self._batch_city_offsets = (
                torch.arange(batch_size, device=self.device, dtype=torch.long)
                .unsqueeze(-1)
                * city_num
            )
        else:
            self._city_pair_rows = None
            self._city_row_max_flat = None
            self._batch_city_offsets = None

        self._batch_agent_indices = (
            torch.arange(batch_size, device=self.device)
            .unsqueeze(-1)
            .expand(-1, num_agents)
        )
        self._batch_base_offsets = (
            torch.arange(batch_size, device=self.device, dtype=torch.long)
            .unsqueeze(-1)
            .expand(-1, num_agents)
            * (city_num * city_num)
        )

    def _init_state_storage(self, batch_size: int, n_salesmen: int, n_cities: int) -> None:
        # Clear metrics cache at start of each episode
        self._metrics_cache = None
        self.step_count = 0
        if self.store_trajectory:
            if self.return_tensors:
                self.trajectories = torch.ones(
                    (batch_size, n_salesmen, n_cities + 1),
                    dtype=torch.long,
                    device=self.device,
                )
            else:
                self.trajectories = np.ones(
                    (batch_size, n_salesmen, n_cities + 1), dtype=np.int_
                )
        else:
            self.trajectories = None

        self.cur_pos = torch.zeros(batch_size, n_salesmen, dtype=torch.long, device=self.device)
        self.last_pos = torch.zeros_like(self.cur_pos)
        self._zero_pos = torch.zeros_like(self.cur_pos)

        self.costs = torch.zeros(batch_size, n_salesmen, dtype=ACC_DTYPE, device=self.device)
        self.mask = torch.ones(batch_size, n_cities, dtype=torch.bool, device=self.device)
        self.mask[:, 0] = False

        self.traj_stages = torch.zeros(batch_size, n_salesmen, dtype=torch.long, device=self.device)
        self.stage_2 = torch.zeros_like(self.traj_stages, dtype=torch.bool)
        self.dones = torch.all(self.stage_2, dim=1)

        batch_indices = torch.arange(batch_size, device=self.device)
        self.batch_indices = batch_indices.unsqueeze(-1)
        self.batch_salesmen_indices = batch_indices.repeat_interleave(n_salesmen)

        self.conflict_count_exp = torch.zeros(
            batch_size, n_salesmen, dtype=torch.int32, device=self.device
        )
        self.conflict_count = torch.zeros(
            batch_size, n_salesmen, dtype=torch.int32, device=self.device
        )
        self.finished_step = torch.zeros(batch_size, dtype=torch.int32, device=self.device)

        total_cities = max(n_cities - 1, 1)
        if n_salesmen > 0:
            ratio = float(total_cities) / float(n_salesmen)
            ratio = ratio / (1.0 + ratio)
        else:
            ratio = 0.0
        self._cities_per_agent_ratio = torch.full(
            (batch_size, n_salesmen), ratio, dtype=ACC_DTYPE, device=self.device
        )
        if self.dim > 0:
            self._state_buf = torch.empty(
                batch_size, n_salesmen, self.dim, dtype=ACC_DTYPE, device=self.device
            )

        # Default max steps equals number of cities.
        # Keep `use_max_steps` behavior configurable via config parsing.
        if self.use_max_steps:
            self.max_steps = n_cities
        else:
            self.max_steps = None


        # Initialize timeout tracking
        self.timeout_mask = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

    def _export(
        self, tensor: torch.Tensor | np.ndarray | None, dtype: torch.dtype | None = None, as_numpy: bool = False
    ):
        if tensor is None:
            return None
        if isinstance(tensor, torch.Tensor):
            if dtype is not None:
                tensor = tensor.to(dtype)
            tensor = tensor.detach()
            if as_numpy or not self.return_tensors:
                return tensor.cpu().numpy().copy()
            if self.copy_export_tensors:
                return tensor.clone()
            return tensor
        if as_numpy or not self.return_tensors:
            return np.array(tensor, copy=True)
        out = torch.as_tensor(tensor, device=self.device, dtype=dtype)
        if self.copy_export_tensors:
            return out.clone()
        return out

    def pair_distance(self, idxA: torch.Tensor, idxB: torch.Tensor) -> torch.Tensor:
        if self._city_pair_dist_flat is not None:
            city_num = self.cities
            idxA_long = idxA.to(torch.long)
            idxB_long = idxB.to(torch.long)

            if (
                self._batch_base_offsets is None
                or self._batch_base_offsets.shape != idxA_long.shape
            ):
                batch_offsets = (
                    torch.arange(idxA_long.size(0), device=self.device, dtype=torch.long)
                    .unsqueeze(-1)
                    .expand_as(idxA_long)
                    * (city_num * city_num)
                )
            else:
                batch_offsets = self._batch_base_offsets

            linear_indices = batch_offsets + idxA_long * city_num + idxB_long
            pair_1d = self._city_pair_dist_1d
            if pair_1d is None:
                pair_1d = self._city_pair_dist_flat.reshape(-1)
            gathered = torch.gather(pair_1d, dim=0, index=linear_indices.reshape(-1))
            return gathered.view_as(idxA_long)

        if self._city_pair_dist is not None:
            idxA_long = idxA.to(torch.long)
            idxB_long = idxB.to(torch.long)
            if (
                self._batch_agent_indices is None
                or self._batch_agent_indices.shape != idxA_long.shape
            ):
                batch_indices = (
                    torch.arange(idxA_long.size(0), device=self.device)
                    .unsqueeze(-1)
                    .expand_as(idxA_long)
                )
            else:
                batch_indices = self._batch_agent_indices
            return self._city_pair_dist[batch_indices, idxA_long, idxB_long]

        coordA = self.graph[self.batch_indices, idxA]
        coordB = self.graph[self.batch_indices, idxB]
        return torch.norm(coordA - coordB, dim=-1)

    def _record_trajectory_step(self, actions: Tensor) -> None:
        if not self.store_trajectory or self.trajectories is None:
            return
        if self.return_tensors:
            self.trajectories[..., self.step_count] = actions
        else:
            self.trajectories[..., self.step_count] = _th2np(actions)

    @torch.no_grad()
    def _compute_progress(self) -> torch.Tensor:
        batch_size = self.problem_size
        progress = self._progress_buf
        if progress is None or progress.shape != (batch_size, 1):
            progress = torch.empty(batch_size, 1, dtype=ACC_DTYPE, device=self.device)
            self._progress_buf = progress

        remain_cities = torch.sum(self.mask, dim=1, keepdim=True)
        total_cities = max(self.cities - 1, 1)
        progress.copy_(1.0 - (remain_cities.to(ACC_DTYPE) / float(total_cities)))
        progress.clamp_(0.0, 1.0)
        return progress

    def _compute_all_metrics(self) -> dict:
        if self._metrics_cache is not None:
            return self._metrics_cache

        if (
            self.device.type == "cuda"
            and self._city_pair_rows is not None
            and self._batch_city_offsets is not None
            and self._city_row_max_flat is not None
            and self._batch_city_offsets.shape[0] == self.problem_size
            and self._batch_city_offsets.shape[1] == 1
        ):
            row_ids = self._batch_city_offsets + self.cur_pos
            row_ids_flat = row_ids.reshape(-1)
            dist_agent_city = self._city_pair_rows.index_select(0, row_ids_flat).view(
                self.problem_size, self.salesmen, self.cities
            )
            row_max_selected = self._city_row_max_flat.index_select(0, row_ids_flat).view(
                self.problem_size, self.salesmen
            )
            graph_scale = row_max_selected.max(dim=-1, keepdim=True).values
        elif self._city_pair_dist is not None and self._batch_agent_indices is not None:
            dist_agent_city = self._city_pair_dist[self._batch_agent_indices, self.cur_pos]
            if self._city_row_max is not None:
                row_max_selected = self._city_row_max[self._batch_agent_indices, self.cur_pos]
                graph_scale = row_max_selected.max(dim=-1, keepdim=True).values
            else:
                graph_scale = dist_agent_city.view(self.problem_size, -1).max(dim=-1, keepdim=True).values
        else:
            cities_coord = (
                self.graph_acc
                if self.graph_acc is not None
                else self.graph.to(dtype=ACC_DTYPE)
            )
            cur_pos_coord = cities_coord[self.batch_indices, self.cur_pos]
            diff = cur_pos_coord.unsqueeze(2) - cities_coord.unsqueeze(1)
            dist_agent_city = torch.norm(diff, dim=-1)
            graph_scale = dist_agent_city.view(self.problem_size, -1).max(dim=-1, keepdim=True).values

        depot_dist = dist_agent_city[..., 0]
        expect_dist = self.costs + depot_dist
        max_expect_dist = expect_dist.max(dim=1, keepdim=True).values

        scale = torch.maximum(max_expect_dist, graph_scale) + 1e-8
        expect_len_norm = expect_dist / scale

        remaining_mask_agent = self.mask[:, None, :].expand(-1, self.salesmen, -1)

        return_len_norm = depot_dist / scale
        gap_to_max_norm = (expect_dist - max_expect_dist) / scale

        dist_min_masked = dist_agent_city.masked_fill(~remaining_mask_agent, float("inf"))
        min_remaining_dist = dist_min_masked.min(dim=-1).values
        has_remaining_batch = self.mask.any(dim=-1, keepdim=True)
        min_remaining_dist = min_remaining_dist.masked_fill(~has_remaining_batch, 0.0) / scale

        self._metrics_cache = {
            "depot_dist": depot_dist,
            "expect_dist": expect_dist,
            "max_expect_dist": max_expect_dist,
            "dist_agent_city": dist_agent_city,
            "remaining_mask_agent": remaining_mask_agent,
            "scale": scale,
            "expect_len_norm": expect_len_norm,
            "return_len_norm": return_len_norm,
            "gap_to_max_norm": gap_to_max_norm,
            "min_remaining_dist": min_remaining_dist,
        }
        return self._metrics_cache

    def _clear_metrics_cache(self) -> None:
        """Clear cached metrics (should be called at start of each step or reset)."""
        self._metrics_cache = None

    def _clear_reset_caches(self) -> None:
        """Clear reset-sensitive caches.

        These buffers may be allocated under `torch.inference_mode()` during eval.
        Reusing such inference tensors in later training resets can trigger inplace
        update errors, so we recreate them on every reset.
        """
        self._clear_metrics_cache()
        self._progress_buf = None
        self._salesmen_mask_buf = None

    def _compute_scale(self) -> torch.Tensor:
        return self._compute_all_metrics()["scale"]

    def _compute_distance_features(self, _scale: torch.Tensor | None = None) -> dict:
        metrics = self._compute_all_metrics()

        scale = metrics["scale"]
        expect_dist = metrics["expect_dist"]
        max_expect_dist = metrics["max_expect_dist"]
        dist_agent_city = metrics["dist_agent_city"]
        remaining_mask_agent = metrics["remaining_mask_agent"]

        mean_expect_dist = torch.mean(expect_dist, dim=1, keepdim=True)
        route_len_norm = self.costs.to(ACC_DTYPE) / scale
        gap_to_mean_norm = (expect_dist - mean_expect_dist).to(ACC_DTYPE) / scale

        dist_max_masked = dist_agent_city.masked_fill(~remaining_mask_agent, 0.0)
        max_remaining_dist, _ = dist_max_masked.max(dim=-1)

        dist_agent_city_unv = dist_agent_city.masked_fill(
            ~remaining_mask_agent, float("inf")
        )
        min_dist_per_city, _ = dist_agent_city_unv.min(dim=1)
        tail_dist = min_dist_per_city.clone()
        tail_dist[~self.mask] = 0.0
        global_tail_risk = (
            tail_dist.max(dim=-1, keepdim=True).values.to(ACC_DTYPE) / scale
        )

        return {
            "depot_dist": metrics["depot_dist"],
            "expect_dist": expect_dist,
            "max_expect_dist": max_expect_dist,
            "mean_expect_dist": mean_expect_dist,
            "dist_agent_city": dist_agent_city,
            "remaining_mask_agent": remaining_mask_agent,
            "route_len_norm": route_len_norm,
            "return_len_norm": metrics["return_len_norm"],
            "gap_to_max_norm": metrics["gap_to_max_norm"],
            "gap_to_mean_norm": gap_to_mean_norm,
            "min_remaining_dist": metrics["min_remaining_dist"],
            "max_remaining_dist": max_remaining_dist.to(ACC_DTYPE) / scale,
            "global_tail_risk": global_tail_risk,
        }

    @torch.no_grad()
    def _get_salesmen_states(self):
        batch_size, num_agents = self.problem_size, self.salesmen

        progress = self._compute_progress()
        metrics = self._compute_all_metrics()
        expect_len_norm = metrics["expect_len_norm"]

        if self._cities_per_agent_ratio is not None:
            cities_per_agent_ratio = self._cities_per_agent_ratio
        elif num_agents > 0:
            total_cities = max(self.cities - 1, 1)
            raw_cities_per_agent = float(total_cities) / float(num_agents)
            cities_per_agent_ratio = raw_cities_per_agent / (1.0 + raw_cities_per_agent)
        else:
            cities_per_agent_ratio = 0.0

        states = self._state_buf
        if states is None or states.shape != (batch_size, num_agents, self.dim):
            states = torch.empty(
                batch_size, num_agents, self.dim, dtype=ACC_DTYPE, device=self.device
            )
            self._state_buf = states

        states[..., 0] = self.cur_pos
        states[..., 1] = expect_len_norm
        states[..., 2] = metrics["return_len_norm"]
        states[..., 3] = metrics["gap_to_max_norm"]
        states[..., 4] = metrics["min_remaining_dist"]
        # states[..., 5] = cities_per_agent_ratio
        states[..., 5] = progress.expand(-1, num_agents)

        return self._export(states.float())

    @torch.no_grad()
    def _get_salesmen_masks(self):
        batch_size, num_agents = self.problem_size, self.salesmen
        n_cities = self.mask.size(-1)

        masks = self._salesmen_mask_buf
        expected_shape = (batch_size, num_agents, n_cities + 1)
        if masks is None or masks.shape != expected_shape:
            masks = torch.empty(expected_shape, dtype=torch.bool, device=self.device)
            self._salesmen_mask_buf = masks

        city_part = masks[..., :n_cities]
        city_part.copy_(self.mask[:, None, :].expand(-1, num_agents, -1))
        city_part[..., 0] = False

        masks[..., n_cities] = self.traj_stages == 1

        if self.stage_2 is not None:
            masks[self.stage_2] = False
            masks[..., 0] |= self.stage_2

        self.salesmen_mask = masks
        return self._export(masks)

    def _get_distance(self, id1: int, id2: int) -> float:
        p1 = self.graph[0, id1 - 1].float()
        p2 = self.graph[0, id2 - 1].float()
        return math.sqrt(float(torch.sum((p1 - p2) ** 2)))

    def _extra_reset_info(self) -> dict[str, Any]:
        return {}

    def _extra_step_info(self) -> dict[str, Any]:
        return {}

    def _build_reset_info(self) -> dict[str, Any]:
        info = {
            "graph": self._export(self.graph.float()),
            "salesmen": self.salesmen,
            "cities": self.cities,
            "city_mask": self._export(self.mask),
            "salesmen_masks": self._get_salesmen_masks(),
            "masks_in_salesmen": None,
            "min_distance": self._min_distance,
            "dones": None,
            "activate": self._export(~self.dones),
        }
        return info

    def _build_step_info(self, dones_ratio: bool | None = None) -> dict[str, Any]:
        info = {
            "city_mask": self._export(self.mask),
            "salesmen_masks": self._get_salesmen_masks(),
            "dones": self._export(self.dones),
        }
        if not self.minimal_step_info:
            info["masks_in_salesmen"] = None
            info["activate"] = self._export(~self.dones)
        return info

    def _build_final_info(self, info: dict[str, Any]) -> None:
        """Add final episode information to info dict.

        Args:
            info: The info dictionary to update in-place
        """
        # Add return-to-depot costs
        self._update_costs(self.cur_pos, self._zero_pos)
        self._get_reward()

        export_costs_np = bool(getattr(self, "export_costs_as_numpy", True))
        info.update(
            costs=self._export(self.costs.float(), as_numpy=export_costs_np),
            conflict_count=self._export(self.conflict_count, as_numpy=True),
        )

        # finished_step is useful for evaluation/diagnostics even when we are not
        # storing full trajectories (store_trajectory=False).
        info["finished_step"] = self._export(self.finished_step.detach(), as_numpy=False)

        if self.store_trajectory and self.trajectories is not None:
            info["trajectories"] = self._export(
                self.trajectories[..., : self.step_count + 2], as_numpy=True
            )

    @torch.no_grad()
    def reset(self, config: Mapping[str, Any] | None = None, graph=None):
        self._clear_reset_caches()
        if config is not None:
            if not isinstance(config, Mapping):
                raise TypeError("reset config must be a mapping.")
            self._apply_reset_config(config)
        self._init(graph)

        env_info = self._build_reset_info()
        env_info.update(self._extra_reset_info())
        return self._get_salesmen_states(), env_info

    def _get_reward(self):
        self.dones = torch.all(self.stage_2, dim=1)
        self.done = bool(torch.all(self.dones))
        max_cost = torch.max(self.costs, dim=1).values
        self.rewards = torch.where(self.dones, -max_cost, torch.zeros_like(max_cost))
        return self.rewards

    def _reset_actions_homogeneous(self, actions: torch.Tensor, n_cities: int) -> torch.Tensor:
        stay_mask = actions >= n_cities
        actions = torch.where(stay_mask, self.cur_pos, actions)
        return actions.clamp_(0, n_cities - 1)

    def reset_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Process actions with stay-in-place handling in homogeneous mode."""
        n_cities = self.graph.size(1)
        return self._reset_actions_homogeneous(actions, n_cities)

    def _do_actions(self, ori_actions: torch.Tensor) -> None:
        """Execute actions for homogeneous agents."""
        actions = _np2th(ori_actions, dtype=torch.long, device=self.device)
        actions = self.reset_actions(actions)

        self.actions = actions
        self.step_count += 1

        max_steps = self.max_steps if (self.use_max_steps and self.max_steps is not None) else self.cities
        if self.step_count > max_steps:
            raise RuntimeError(
                f"M3TSP exceeded max steps: {self.step_count} > {max_steps} (cities={self.cities}, agents={self.salesmen})"
            )

        self.last_pos = self.cur_pos
        self.cur_pos = actions
        self._record_trajectory_step(actions)

    @torch.no_grad()
    def step(
        self, ori_actions: np.ndarray | torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        """Execute one environment step.

        Args:
            ori_actions: Actions to execute (0-based or 1-based depending on caller)

        Returns:
            Tuple of (states, rewards, done, info)
        """
        # Clear metrics cache at start of each step (state will change)
        self._metrics_cache = None
        self._do_actions(ori_actions)

        # Normal step processing
        self._update_normal_city_masks()

        is_stay_up = self.last_pos == self.cur_pos
        not_stay_up = ~is_stay_up

        self._update_costs(self.last_pos, self.cur_pos)
        self._update_conflict_count(is_stay_up, not_stay_up)

        batch_complete = torch.all(~self.mask, dim=1)
        self.mask[batch_complete, 0] = True
        self._update_stages(batch_complete, not_stay_up, self.last_pos)

        self._get_reward()
        self._update_finished_step()

        info = self._build_step_info()
        info.update(self._extra_step_info())

        if self.done:
            self._build_final_info(info)

        return self._get_salesmen_states(), self._export(self.rewards.float()), self.done, info

    def _update_normal_city_masks(self):
        self.mask[self.batch_indices, self.cur_pos] = False

    def _update_costs(self, last_pos, cur_pos):
        self.costs += self.pair_distance(last_pos, cur_pos)

    def _update_conflict_count(self, is_stay_up, not_stay_up):
        self.conflict_count_exp += is_stay_up.long()
        update_mask = (self.cur_pos != 0) & not_stay_up
        self.conflict_count[update_mask] = self.conflict_count_exp[update_mask]

    def _update_stages(self, batch_complete, not_stay_up, last_pos):
        inc_move = not_stay_up & ((last_pos == 0) | (self.cur_pos == 0))
        delta = inc_move.to(self.traj_stages.dtype)
        batch_complete_col = batch_complete[:, None]
        delta.masked_fill_(batch_complete_col, 2)
        self.traj_stages += delta
        self.stage_2 = self.traj_stages >= 2

    def _handle_timeout(self) -> Tuple[bool, dict[str, Any]] | None:
        """Check if step count exceeds city count (N)."""
        if self.step_count <= self.cities:
            return None

        raise RuntimeError(
            f"M3TSP exceeded max steps: {self.step_count} > {self.cities} (cities={self.cities}, agents={self.salesmen})"
        )

    def _update_finished_step(self, timeout_mask: torch.Tensor | None = None) -> None:
        """Update the step count when episodes finish.

        Args:
            timeout_mask: If provided, use this mask to identify timed-out batches.
        """
        if timeout_mask is not None:
            # For timeout case, update only timed-out batches with zero step count
            mask = timeout_mask & (self.finished_step == 0)
        else:
            # For normal completion, update only done batches with zero step count
            mask = self.dones & (self.finished_step == 0)
        self.finished_step = torch.where(mask, self.step_count, self.finished_step)

    def draw(
        self, graph, cost, trajectory, used_time=0, agent_name="agent", draw=True
    ):
        graph_plot = _build_graph_plot()
        one_based = agent_name != "or_tools"
        return graph_plot.draw_route(
            graph,
            trajectory,
            draw=draw,
            title=f"{agent_name}_cost:{cost:.5f}_time:{used_time:.3f}",
            one_based=one_based,
        )

    @staticmethod
    def compress_adjacent_duplicates_optimized(arr):
        arr_np = _th2np(arr)
        B, A, T = arr_np.shape
        if T == 0:
            return [[[] for _ in range(A)] for _ in range(B)]

        arr_2d = arr_np.reshape(-1, T)
        mask = np.ones_like(arr_2d, dtype=bool)
        if T > 1:
            mask[:, 1:] = arr_2d[:, 1:] != arr_2d[:, :-1]

        compressed_2d = [arr_2d[i, mask[i]].tolist() for i in range(arr_2d.shape[0])]
        return [compressed_2d[i * A : (i + 1) * A] for i in range(B)]

    def check_array_structure(self) -> np.ndarray:
        traj_np = _th2np(self.trajectories)
        B, A, T = traj_np.shape
        ones_mask = traj_np == 1

        first_one = np.argmax(ones_mask, axis=-1)
        last_one = T - 1 - np.argmax(ones_mask[..., ::-1], axis=-1)
        valid_ones = (first_one < last_one) & np.all(
            ones_mask
            & (np.arange(T) < first_one[..., None])
            | (np.arange(T) > last_one[..., None]),
            axis=-1,
        )

        diff_mask = np.diff(traj_np, axis=-1) != 0
        valid_unique = np.all(diff_mask | (traj_np == 1)[..., 1:], axis=-1)

        return np.all(valid_ones & valid_unique, axis=-1)
