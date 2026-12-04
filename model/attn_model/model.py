from typing import Optional

import torch
import torch.nn as nn

from configs.train_config import TrainConfig
from model.attn_model.encoder import StaticEncoder, DynamicEncoder
from model.attn_model.decoder import FreeRLActionDecoder
from model.attn_model.model_utils import TensorContext, ConflictDeal, resolve_action_mode


def _conflict_fallback_action(*, include_stay_up_embed: bool, stay_index: int) -> int:
    return (2 * stay_index) if include_stay_up_embed else 0


def _conflict_stay_index(action_layer) -> int:
    return action_layer._cached_k.size(-1) - 1


def _conflict_fallback_action_for_decoder(decoder) -> int:
    return _conflict_fallback_action(
        include_stay_up_embed=decoder.include_stay_up_embed,
        stay_index=_conflict_stay_index(decoder.action),
    )


def _apply_conflict_fallback_mask(*, acts, conflict_mask, fallback_action):
    acts_no_conflict = acts.clone()
    acts_no_conflict.masked_fill_(conflict_mask, fallback_action)
    return acts_no_conflict

class Model(nn.Module):
    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self.config = config
        self.shared_context = TensorContext()
        self._init_context(config)

        self.include_stay_up_embed = self.config.include_stay_up_embed
        self.use_pos_embed = self.config.use_pos_embed

        self.static_encoder = StaticEncoder(
            input_dim = 2,
            hidden_dim = self.config.hidden_dim,
            embed_dim = self.config.embed_dim,
            num_heads = self.config.city_encoder_num_heads,
            num_layers = self.config.city_encoder_num_layers,
            dropout = 0,
            include_stay_embed = self.include_stay_up_embed,
            norm_type = self.config.norm_type,
            res_type = self.config.res_type,
            pe_type = self.shared_context.require("pe_type"),
            shared_context = self.shared_context,
        )

        self.dynamic_encoder = DynamicEncoder(
            input_dim=self.shared_context.get("agent_dim"),
            hidden_dim=self.config.hidden_dim,
            embed_dim=self.config.embed_dim,
            num_heads=self.config.action_decoder_num_heads,
            num_layers=self.config.action_decoder_num_layers,
            dropout=0,
            norm_type=self.config.norm_type,
            res_type=self.config.res_type,
            shared_context=self.shared_context,

        )

        self.decoder = FreeRLActionDecoder(
            hidden_dim=self.config.hidden_dim,
            embed_dim=self.config.embed_dim,
            shared_context=self.shared_context,
        )

        self.conflict_model = ConflictDeal()
        self.step = 0
        # Keep conflict sampling independent from the global torch RNG state.
        self._conflict_rng_by_device: dict[torch.device, torch.Generator] = {}

        self._init_weights()

        self.city_embed = None
        self.stay_embed = None
        self.identity_embed = None
        # Reuse restore buffers only when autograd is disabled.
        self._restore_buffer_cache: dict[tuple, torch.Tensor] = {}

    def _init_weights(self):
        for m in self.modules():

            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)

            elif isinstance(m, (nn.LayerNorm, nn.RMSNorm)):
                if getattr(m, "weight", None) is not None:
                    nn.init.ones_(m.weight)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, (nn.BatchNorm1d, nn.InstanceNorm1d)):
                if getattr(m, "weight", None) is not None:
                    nn.init.ones_(m.weight)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def _init_context(self, config):
        self.shared_context.clear()
        self.shared_context.set("config", config)
        self.shared_context.set("include_stay_up_embed", config.include_stay_up_embed)
        self.shared_context.set("norm_type", config.norm_type)
        self.shared_context.set("res_type", config.res_type)
        self.shared_context.set("pe_type", config.pe_type)
        self.shared_context.set("agent_dim", config.agent_dim)
        self.shared_context.set("include_stay_embed", config.include_stay_up_embed)


    def init_city(self, city, n_agents, repeat_times=1):
        self._init_context(self.config)
        self.shared_context.set("n_agents", n_agents)
        self.city_embed, self.stay_embed, self.identity_embed = self.static_encoder(city, n_agents)
        # Cache episode-static decoder inputs once per rollout.
        self.dynamic_encoder.clear_cache()
        action_embed = self.shared_context.require("action_embed")
        action_embed_final = self.dynamic_encoder.cache_static_kv_and_action_embed(action_embed)
        action_k = self.decoder.action.precompute_k(action_embed_final)
        self.shared_context.set("action_k", action_k)
        self.step = 0

    def update_tanh_clip(self, tanh_clip):
        self.decoder.action.tanh_clip = tanh_clip

    @torch.no_grad()
    def _handle_conflict_model(self, acts, actions_logits, use_conflict_model):
        if not use_conflict_model:
            return None

        conflict_mode = getattr(self.config, 'conflict_resolution_mode', 'attention')

        if conflict_mode == 'parco_priority':
            from algorithm.attn.conflict_resolution import parco_priority_loser_mask
            agent_mask = self.shared_context.get("agent_mask_step")
            loser_mask = parco_priority_loser_mask(acts, actions_logits, agent_mask)
            return self._apply_conflict_resolution_from_loser_mask(acts, loser_mask)
        if conflict_mode == "random":
            agent_mask = self.shared_context.get("agent_mask_step")
            loser_mask = self._random_loser_mask(acts, action_dim=int(actions_logits.size(-1)), agent_mask=agent_mask)
            return self._apply_conflict_resolution_from_loser_mask(acts, loser_mask)
        act2agent_logits = self._compute_conflict_scores(acts)
        winner_ids = self._find_conflict_winners(act2agent_logits)
        has_conflict = self._identify_conflicts(winner_ids)
        return self._apply_conflict_resolution(acts, has_conflict)

    def _get_conflict_rng(self, device: torch.device) -> torch.Generator:
        rng = self._conflict_rng_by_device.get(device)
        if rng is None:
            rng = torch.Generator(device=device)
            rng.manual_seed(int(getattr(self.config, "seed", 1234)))
            self._conflict_rng_by_device[device] = rng
        return rng

    @torch.no_grad()
    def _random_loser_mask(
        self,
        acts: torch.Tensor,
        *,
        action_dim: int,
        agent_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Random conflict resolution: pick 1 random winner per conflicted city.

        Args:
            acts: Selected actions [B, A] (0-based city indices, with optional stay token).
            action_dim: Total number of action tokens (cities + optional stay token).
            agent_mask: Optional agent validity mask [B, A], True=valid agent.

        Returns:
            loser_mask: Boolean mask [B, A], True=agent loses the conflict.
        """
        if acts.dim() != 2:
            raise ValueError(f"acts must be 2D [B, A], got shape {tuple(acts.shape)}")

        B, A = acts.shape
        C = int(action_dim)
        device = acts.device

        if agent_mask is not None and tuple(agent_mask.shape) != (B, A):
            raise ValueError(
                f"agent_mask shape {tuple(agent_mask.shape)} incompatible with acts shape {tuple(acts.shape)}"
            )

        selectable = acts != 0
        if bool(self.decoder.include_stay_up_embed):
            stay_index = C - 1
            selectable = selectable & (acts != stay_index)

        if agent_mask is not None:
            selectable = selectable & agent_mask

        batch_idx = torch.arange(B, device=device).unsqueeze(1)
        key = acts + batch_idx * C
        key_flat = key.reshape(-1)

        selectable_flat = selectable.reshape(-1)

        city_counts = torch.zeros(B * C, device=device, dtype=torch.int64).scatter_add_(
            0, key_flat, selectable_flat.to(torch.int64)
        )
        city_counts = city_counts.view(B, C)

        conflict_counts = torch.gather(city_counts, 1, acts)
        is_conflict = selectable & (conflict_counts > 1)

        rng = self._get_conflict_rng(device)
        rand_score = torch.rand((B, A), device=device, dtype=torch.float32, generator=rng)

        score_src = torch.where(
            selectable,
            rand_score,
            torch.tensor(float("-inf"), device=device, dtype=torch.float32),
        ).reshape(-1)

        city_max = torch.full((B * C,), float("-inf"), device=device, dtype=torch.float32)
        city_max.scatter_reduce_(0, key_flat, score_src, reduce="amax", include_self=True)
        city_max = city_max.view(B, C)

        city_max_for_agents = torch.gather(city_max, 1, acts)
        is_city_best = selectable & (rand_score == city_max_for_agents)

        agent_id = torch.arange(A, device=device).unsqueeze(0).expand(B, A)
        tie_src = torch.where(
            is_city_best,
            agent_id.to(torch.float32),
            torch.tensor(float(A), device=device, dtype=torch.float32),
        ).reshape(-1)

        winner_id_flat = torch.full((B * C,), float(A), device=device, dtype=torch.float32)
        winner_id_flat.scatter_reduce_(0, key_flat, tie_src, reduce="amin", include_self=True)
        winner_id = winner_id_flat.view(B, C).to(torch.long)

        winner_id_for_agents = torch.gather(winner_id, 1, acts)
        is_winner = is_city_best & (agent_id == winner_id_for_agents)

        loser_mask = is_conflict & (~is_winner)
        return loser_mask

    def _compute_conflict_scores(self, acts: torch.Tensor) -> torch.Tensor:
        """Compute compatibility scores between selected actions and agents."""
        action_layer = self.decoder.action
        glimpse_Q = action_layer._cached_q
        glimpse_K = action_layer._cached_k.transpose(-2, -1)
        return self.conflict_model(glimpse_Q, glimpse_K, acts)

    def _find_conflict_winners(self, act2agent_logits: torch.Tensor) -> torch.Tensor:
        """Determine which agent wins each conflicted city."""
        agent_mask = self.shared_context.get("agent_mask_step")
        if agent_mask is not None:
            act2agent_logits = act2agent_logits.masked_fill(
                ~agent_mask.unsqueeze(1), float("-inf")
            )

        winner_ids = act2agent_logits.argmax(dim=-1)

        if agent_mask is not None:
            winner_ids = winner_ids.masked_fill(~agent_mask, -1)

        return winner_ids

    def _identify_conflicts(self, winner_ids: torch.Tensor) -> torch.Tensor:
        """Identify which agents are involved in conflicts."""
        self_ids = torch.arange(winner_ids.size(1), device=winner_ids.device).unsqueeze(0)
        return winner_ids != self_ids

    def _apply_conflict_resolution(self, acts: torch.Tensor, has_conflict: torch.Tensor) -> torch.Tensor:
        """Apply stay action to agents that lost conflicts."""
        fallback_action = _conflict_fallback_action_for_decoder(self.decoder)
        return _apply_conflict_fallback_mask(
            acts=acts,
            conflict_mask=has_conflict,
            fallback_action=fallback_action,
        )

    def _apply_conflict_resolution_from_loser_mask(self, acts: torch.Tensor, loser_mask: torch.Tensor) -> torch.Tensor:
        """Apply stay action to agents marked as losers."""
        fallback_action = _conflict_fallback_action_for_decoder(self.decoder)
        return _apply_conflict_fallback_mask(
            acts=acts,
            conflict_mask=loser_mask,
            fallback_action=fallback_action,
        )

    def _restore_batch_results(self, batch_mask, actions_logits, acts, acts_no_conflict, extra, eval_flag):
        """Restore results to full batch size after partial batch processing.

        Args:
            batch_mask: Boolean mask of active samples in batch
            actions_logits: Action logits for active samples
            acts: Selected actions for active samples
            acts_no_conflict: Conflict-resolved actions for active samples
            extra: Dictionary of extra outputs for active samples
            eval_flag: Whether in evaluation mode (skip logits restoration)

        Returns:
            Tuple of (final_actions_logits, final_acts, final_acts_no_conflict, final_extra)
        """
        final_acts = self._restore_tensor_to_batch(batch_mask, acts)
        final_acts_no_conflict = self._restore_acts_no_conflict(batch_mask, acts_no_conflict)

        if eval_flag:
            return None, final_acts, final_acts_no_conflict, None

        final_actions_logits = self._restore_logits(batch_mask, actions_logits)
        final_extra = self._restore_extra_dict(batch_mask, extra)

        return final_actions_logits, final_acts, final_acts_no_conflict, final_extra

    def _restore_tensor_to_batch(self, batch_mask: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        """Restore a tensor from partial batch to full batch size."""
        # Keep action tensors unique per step so autograd can safely retain them.
        result = tensor.new_zeros((batch_mask.size(0), tensor.size(1)))
        result[batch_mask] = tensor
        return result

    def _restore_acts_no_conflict(self, batch_mask: torch.Tensor, acts_no_conflict: torch.Tensor) -> torch.Tensor | None:
        """Restore conflict-resolved actions to full batch size."""
        if acts_no_conflict is None:
            return None
        result = acts_no_conflict.new_zeros((batch_mask.size(0), acts_no_conflict.size(1)))
        result[batch_mask] = acts_no_conflict
        return result

    def _restore_logits(self, batch_mask: torch.Tensor, actions_logits: torch.Tensor) -> torch.Tensor:
        """Restore action logits to full batch size, masking inactive samples."""
        B, A, N = batch_mask.size(0), actions_logits.shape[1], actions_logits.shape[2]
        if torch.is_grad_enabled():
            # Autograd may retain per-step logits across the rollout.
            result = actions_logits.new_empty((B, A, N))
        else:
            key = ("logits", int(B), int(A), int(N), str(actions_logits.dtype), str(actions_logits.device))
            result = self._restore_buffer_cache.get(key)
            if result is None:
                result = actions_logits.new_empty((B, A, N))
                self._restore_buffer_cache[key] = result

        result[batch_mask] = actions_logits

        inverse_mask = ~batch_mask
        result[inverse_mask] = float("-inf")
        result[inverse_mask, :, 0] = 1.0
        return result

    def _restore_extra_dict(self, batch_mask: torch.Tensor, extra: dict) -> dict:
        """Restore all tensors in extra dict to full batch size."""
        result = {}
        for k, v in extra.items():
            if v is None:
                continue
            tensor = v.new_zeros((batch_mask.size(0), *tuple(v.shape[1:])))
            tensor[batch_mask] = v
            result[k] = tensor
        return result

    def _generate_actions(self, actions_logits: torch.Tensor, action_mode: str) -> tuple[torch.Tensor, None]:
        """Generate actions from logits using the specified mode.

        Args:
            actions_logits: Action logits [B, A, C]
            action_mode: 'greedy' for argmax, 'sample' for multinomial sampling

        Returns:
            Tuple of (actions, None) - this path does not emit a resample mask
        """
        if action_mode == "greedy":
            acts = actions_logits.argmax(dim=-1)
        elif action_mode == "sample":
            # Repair invalid rows before multinomial sampling.
            fallback_idx = actions_logits.size(-1) - 1 if self.include_stay_up_embed else 0

            flat_logits = actions_logits.reshape(-1, actions_logits.size(-1))
            probs = torch.softmax(flat_logits, dim=-1)

            row_sums = probs.sum(dim=-1, keepdim=True)
            bad_rows = ((row_sums <= 0) | (~torch.isfinite(row_sums))).squeeze(-1)
            bad_rows_2d = bad_rows.unsqueeze(-1)
            probs = probs.masked_fill(bad_rows_2d, 0.0)
            fallback_prob = probs[..., fallback_idx]
            probs[..., fallback_idx] = torch.where(
                bad_rows,
                torch.ones_like(fallback_prob),
                fallback_prob,
            )

            acts = torch.multinomial(probs, num_samples=1).reshape(actions_logits.shape[:-1])
        else:
            raise NotImplementedError(f"Unsupported action_mode: {action_mode}")

        return acts, None

    def forward(self, agent_state, agent_city_mask, info=None, eval=False):
        """Forward pass through the unified model.

        Args:
            agent_state: Agent state tensor [B, A, state_dim]
            mask: City availability mask [B, A, C]
            info: Optional dict with dones, mask, use_conflict_model, etc.
                  All runtime data is transferred to shared_context immediately.
            eval: Whether in evaluation mode

        Returns:
            Tuple of (actions_logits, acts, acts_no_conflict, extra_out)
        """
        self._prepare_forward_info(agent_state, agent_city_mask, info, eval)
        actions_logits, extra = self._compute_logits(
            agent_state = self.shared_context.require("agent_state_step"),
            graph_embed = self.shared_context.require("graph_embed_step"),
            identity_embed = self.shared_context.require("identity_embed_step"),
            action_embed = self.shared_context.require("action_embed_step"),
            cur_pos_embed = self.shared_context.require("cur_pos_embed_step"),
            agent_city_mask = self.shared_context.require("agent_city_mask_step"),
            agent_mask = self.shared_context.require("agent_mask_step"),
        )

        return self._forward_active_mode(
            actions_logits, extra, eval
        )

    def _prepare_forward_info(self, agent_state, agent_city_mask: dict | None, info: dict | None, eval_flag: bool) -> None:
        """Resolve and prepare info dict for forward pass.

        Transfers all runtime data from info to shared_context via step_update.
        After this call, all modules should use shared_context instead of info.
        """
        action_mode, info = resolve_action_mode(info, eval_flag=eval_flag)

        info['action_mode'] = action_mode

        dones = info.get("dones")
        batch_mask = ~dones if dones is not None else None
        # Skip masked indexing when every sample is still active.
        if batch_mask is not None and self._is_all_active_batch_mask(batch_mask):
            batch_mask = None
        info["batch_mask"] = batch_mask

        self.shared_context.step_update(agent_state, agent_city_mask, info)
        return

    def _is_all_active_batch_mask(self, batch_mask) -> bool:
        """Return True when batch_mask selects every sample."""
        if torch.is_tensor(batch_mask):
            return bool(batch_mask.all())

        if isinstance(batch_mask, (list, tuple)):
            return all(bool(x) for x in batch_mask)

        all_fn = getattr(batch_mask, "all", None)
        if callable(all_fn):
            return bool(all_fn())

        return bool(batch_mask)

    def _compute_logits(
        self,
        agent_state: torch.Tensor,
        graph_embed: torch.Tensor,
        identity_embed: torch.Tensor,
        action_embed: torch.Tensor,
        cur_pos_embed: torch.Tensor,
        agent_city_mask: torch.Tensor,
        agent_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute action logits through the actions model.

        Note: mode, action_mode, and all runtime data are retrieved from shared_context,
        which was populated by _prepare_forward_info().
        """
        # In depot-as-stay mode, keep the depot hidden from cross-attention even
        # though the decoder can still emit action 0 as the stay action.
        dynamic_attn_mask = agent_city_mask
        if not bool(self.shared_context.get("include_stay_up_embed", True)):
            if dynamic_attn_mask is not None and dynamic_attn_mask.size(-1) > 0:
                dynamic_attn_mask = dynamic_attn_mask.clone()
                dynamic_attn_mask[..., 0] = True

        agent_embed, action_embed = self.dynamic_encoder(
            agent_state,
            graph_embed,
            identity_embed,
            cur_pos_embed,
            action_embed,
            dynamic_attn_mask,
            agent_mask,
            batch_mask=self.shared_context.get("batch_mask"),
        )

        actions_logits, extra = self.decoder(agent_embed, action_embed, attn_mask = agent_city_mask)

        return actions_logits, extra

    def _forward_active_mode(
        self,
        actions_logits: torch.Tensor,
        extra: dict,
        eval_flag: bool,
    ) -> tuple:
        """Handle forward pass in training/eval mode with action generation."""
        use_conflict_model = self.shared_context.get("use_conflict_model", False)
        batch_mask = self.shared_context.get("batch_mask")
        action_mode = self.shared_context.get("action_mode", "sample")

        acts, _ = self._generate_actions(actions_logits, action_mode)
        acts_no_conflict = self._handle_conflict_model(acts, actions_logits, use_conflict_model)

        extra_out = extra
        self.step += 1

        if batch_mask is not None:
            return self._restore_batch_results(
                batch_mask, actions_logits, acts, acts_no_conflict, extra_out, eval_flag
            )

        return actions_logits, acts, acts_no_conflict, extra_out
