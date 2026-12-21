"""Batched GPU latent-space MPC planners (CEM and MPPI) for PushT JEPA."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pusht_jepa.models import PushTJEPA


class LatentPlanner:
    """Plans action sequences in normalized [-1, 1] PushT space using CEM or MPPI."""

    def __init__(self, model: PushTJEPA, cfg: dict, device: torch.device):
        self.model = model
        self.device = device
        pcfg = cfg.get("planner", {})
        self.method = str(pcfg.get("method", "cem"))
        self.horizon = int(pcfg.get("horizon", 6))
        self.num_samples = int(pcfg.get("num_samples", 256))
        self.num_elites = int(pcfg.get("num_elites", 32))
        self.num_iters = int(pcfg.get("num_iters", 6))
        self.init_std = float(pcfg.get("init_std", 0.6))
        self.temperature = float(pcfg.get("temperature", 0.5))
        self.action_mode = str(pcfg.get("action_mode", "delta"))
        self.delta_scale = float(pcfg.get("delta_scale", 0.35))
        self.action_dim = int(cfg.get("model", {}).get("action_dim", 2))

    def _to_absolute_actions(
        self, raw_samples: torch.Tensor, cur_agent_norm: torch.Tensor
    ) -> torch.Tensor:
        """Convert sampled deltas (or absolute positions) into valid [-1, 1] target positions."""
        if self.action_mode == "absolute":
            return raw_samples.clamp(-1.0, 1.0)
        # Delta mode: cumulative relative displacements from current agent position
        deltas = raw_samples.clamp(-1.0, 1.0) * self.delta_scale
        abs_acts = cur_agent_norm.view(1, 1, -1) + torch.cumsum(deltas, dim=1)
        return abs_acts.clamp(-1.0, 1.0)

    @torch.no_grad()
    def plan(
        self,
        z_ctx: torch.Tensor,
        actions_ctx: torch.Tensor,
        z_goal: torch.Tensor,
        cur_agent_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Return planned normalized target actions (H, 2) and predicted final latent cost.

        Args:
            z_ctx:          (1, C, D) context latents ending at current observation
            actions_ctx:    (1, C-1, 2) past normalized actions
            z_goal:         (1, D) encoded goal image latent
            cur_agent_norm: (2,) current agent position in [-1, 1]
        """
        n = self.num_samples
        h = self.horizon
        a_dim = self.action_dim

        mean = torch.zeros(h, a_dim, device=self.device)
        std = torch.full((h, a_dim), self.init_std, device=self.device)

        z_ctx_rep = z_ctx.expand(n, -1, -1)
        a_ctx_rep = actions_ctx.expand(n, -1, -1) if actions_ctx.shape[1] > 0 else actions_ctx
        z_goal_rep = z_goal.view(1, 1, -1).expand(n, 1, -1)

        best_cost = float("inf")
        best_abs = torch.zeros(h, a_dim, device=self.device)

        for _ in range(self.num_iters):
            noise = torch.randn(n, h, a_dim, device=self.device)
            raw = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(-1.0, 1.0)
            abs_acts = self._to_absolute_actions(raw, cur_agent_norm)

            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.bfloat16):
                z_fut = self.model.rollout_with_context(z_ctx_rep, a_ctx_rep, abs_acts)

            # Final latent distance (strongly weights reaching the goal pose at horizon end)
            final_cost = (z_fut[:, -1:] - z_goal_rep).float().pow(2).mean(dim=-1).squeeze(-1)
            costs = final_cost

            min_idx = int(costs.argmin().item())
            if float(costs[min_idx].item()) < best_cost:
                best_cost = float(costs[min_idx].item())
                best_abs = abs_acts[min_idx].clone()

            if self.method == "cem":
                elite_idx = torch.topk(costs, k=min(self.num_elites, n), largest=False).indices
                elites = raw[elite_idx]
                mean = elites.mean(dim=0)
                std = elites.std(dim=0).clamp(min=0.05)
            elif self.method == "mppi":
                norm_c = costs - costs.min()
                weights = F.softmax(-norm_c / max(1e-4, self.temperature), dim=0)
                w = weights.view(n, 1, 1)
                mean = (w * raw).sum(dim=0)
                var = (w * (raw - mean.unsqueeze(0)).pow(2)).sum(dim=0)
                std = var.sqrt().clamp(min=0.05)
            else:
                raise ValueError(f"Unknown planner method: {self.method}")

        return best_abs, best_cost
