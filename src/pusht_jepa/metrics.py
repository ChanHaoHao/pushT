"""Diagnostics for PushT JEPA: collapse checks, open-loop rollout MSE, and state linear probe."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge


def compute_collapse_metrics(z: torch.Tensor) -> dict[str, float]:
    """Measure latent health: mean/min std per dim and SVD effective rank."""
    zf = z.detach().reshape(-1, z.shape[-1]).float()
    centered = zf - zf.mean(dim=0, keepdim=True)
    stds = centered.std(dim=0)

    # Effective rank via normalized singular values of centered embeddings
    svals = torch.linalg.svdvals(centered)
    p = (svals.pow(2)) / (svals.pow(2).sum() + 1e-12)
    entropy = -(p * (p + 1e-12).log()).sum()
    eff_rank = torch.exp(entropy)

    return {
        "z_mean_abs": float(zf.mean(dim=0).abs().mean().item()),
        "z_std_mean": float(stds.mean().item()),
        "z_std_min": float(stds.min().item()),
        "z_std_max": float(stds.max().item()),
        "z_eff_rank": float(eff_rank.item()),
        "z_norm": float(zf.norm(dim=-1).mean().item()),
    }


def evaluate_linear_probe(
    z_train: np.ndarray,
    s_train: np.ndarray,
    z_val: np.ndarray,
    s_val: np.ndarray,
    alpha: float = 10.0,
) -> dict[str, float]:
    """Fit Ridge regression from frozen latents z -> [agent_x, agent_y, block_x, block_y, cos_a, sin_a].

    Reports R^2 and pixel/degree errors on validation samples.
    """
    reg = Ridge(alpha=alpha)
    reg.fit(z_train, s_train)
    pred = reg.predict(z_val)

    # R^2 overall and for block pose specifically
    ss_res = np.sum((s_val - pred) ** 2, axis=0)
    ss_tot = np.sum((s_val - s_val.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    r2_per_dim = 1.0 - ss_res / ss_tot

    agent_err_px = float(np.linalg.norm(pred[:, 0:2] - s_val[:, 0:2], axis=-1).mean())
    block_err_px = float(np.linalg.norm(pred[:, 2:4] - s_val[:, 2:4], axis=-1).mean())

    true_ang = np.arctan2(s_val[:, 5], s_val[:, 4])
    pred_ang = np.arctan2(pred[:, 5], pred[:, 4])
    ang_diff = np.abs(np.arctan2(np.sin(pred_ang - true_ang), np.cos(pred_ang - true_ang)))
    block_ang_deg = float(np.degrees(ang_diff).mean())

    return {
        "probe_r2_all": float(r2_per_dim.mean()),
        "probe_r2_agent": float(r2_per_dim[0:2].mean()),
        "probe_r2_block_xy": float(r2_per_dim[2:4].mean()),
        "probe_r2_block_ang": float(r2_per_dim[4:6].mean()),
        "probe_agent_err_px": agent_err_px,
        "probe_block_err_px": block_err_px,
        "probe_block_ang_deg": block_ang_deg,
    }


@torch.no_grad()
def evaluate_open_loop_rollout(
    model,
    z_seq: torch.Tensor,
    actions: torch.Tensor,
    ctx_len: int = 2,
) -> dict[str, float]:
    """Compare open-loop predicted latents against ground-truth latents and copy baseline."""
    t_total = z_seq.shape[1]
    horizon = t_total - ctx_len
    if horizon <= 0:
        return {}

    z_ctx = z_seq[:, :ctx_len]
    a_ctx = actions[:, : ctx_len - 1]
    a_plan = actions[:, ctx_len - 1 : ctx_len - 1 + horizon]
    z_target = z_seq[:, ctx_len : ctx_len + horizon]

    z_pred = model.rollout_with_context(z_ctx, a_ctx, a_plan)
    z_copy = z_seq[:, ctx_len - 1 : ctx_len].expand_as(z_target)

    out: dict[str, float] = {}
    for k in [1, 3, 5]:
        if k <= horizon:
            pred_mse = float(F.mse_loss(z_pred[:, k - 1], z_target[:, k - 1]).item())
            copy_mse = float(F.mse_loss(z_copy[:, k - 1], z_target[:, k - 1]).item())
            ratio = pred_mse / (copy_mse + 1e-8)
            out[f"roll_k{k}_mse"] = pred_mse
            out[f"roll_k{k}_vs_copy"] = ratio
    return out
