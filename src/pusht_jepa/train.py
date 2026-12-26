"""Training loop for the compact end-to-end PushT JEPA world model."""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from pusht_jepa.dataset import PushTSequenceDataset
from pusht_jepa.metrics import (
    compute_collapse_metrics,
    evaluate_linear_probe,
    evaluate_open_loop_rollout,
)
from pusht_jepa.models import PushTJEPA, count_parameters, sadl_bridge


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_dtype(name: str) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    return torch.float32


def build_lr_lambda(warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def compute_loss(
    model: PushTJEPA,
    obs: torch.Tensor,
    actions: torch.Tensor,
    sigreg_weight: float,
    rollout_steps: int = 1,
    rollout_weight: float = 0.5,
    sadl_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Compute teacher-forced next-latent MSE + optional multi-step rollout MSE + SIGReg (+ SADL)."""
    z, h = model.encode_sequence(obs, return_h=True)  # (B, T, D), (B, T, D_h)
    z_in = z[:, :-1]
    z_target = z[:, 1:]

    z_pred = model.predictor(z_in, actions)
    pred_loss = F.mse_loss(z_pred, z_target)

    roll_loss = z.new_tensor(0.0)
    if rollout_steps > 1 and z.shape[1] > rollout_steps + 1:
        ctx_len = 2
        k_steps = min(rollout_steps, z.shape[1] - ctx_len)
        z_roll = model.rollout_with_context(
            z[:, :ctx_len],
            actions[:, : ctx_len - 1],
            actions[:, ctx_len - 1 : ctx_len - 1 + k_steps],
        )
        roll_loss = F.mse_loss(z_roll, z[:, ctx_len : ctx_len + k_steps])

    sigreg_loss = model.sigreg(z)
    total = pred_loss + sigreg_weight * sigreg_loss + rollout_weight * roll_loss
    sadl_loss = sadl_bridge(h, z, sigreg_loss, model.sigreg) if sadl_weight > 0 else z.new_tensor(0.0)
    total = total + sadl_weight * sadl_loss

    stats = {
        "loss": float(total.detach().item()),
        "pred_loss": float(pred_loss.detach().item()),
        "sigreg_loss": float(sigreg_loss.detach().item()),
        "roll_loss": float(roll_loss.detach().item()),
        "sadl_loss": float(sadl_loss.detach().item()),
    }
    return total, stats, z.detach()


@torch.no_grad()
def collect_probe_features(
    model: PushTJEPA,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_samples: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, ss = [], []
    count = 0
    for batch in loader:
        obs = batch["obs"].to(device, non_blocking=True)
        states = batch["states"]
        # Use middle frame (or first frame) to reduce correlation between neighboring windows
        x = obs[:, 0]
        s = states[:, 0].numpy()
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            z = model.encoder(x)
        zs.append(z.float().cpu().numpy())
        ss.append(s)
        count += s.shape[0]
        if count >= max_samples:
            break
    return np.concatenate(zs, axis=0)[:max_samples], np.concatenate(ss, axis=0)[:max_samples]


@torch.no_grad()
def recalibrate_bn(
    model: PushTJEPA,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    num_batches: int = 20,
) -> None:
    """Recompute exact BatchNorm running stats over train batches before eval/checkpointing."""
    bn_layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    if not bn_layers:
        return
    saved_mom = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average
    model.train()
    for i, batch in enumerate(loader):
        if i >= num_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            model.encode_sequence(obs)
    for m, mom in zip(bn_layers, saved_mom):
        m.momentum = mom
    model.eval()


@torch.no_grad()
def evaluate(
    model: PushTJEPA,
    train_probe_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg: dict,
) -> dict[str, float]:
    tcfg = cfg["train"]
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    amp_dtype = get_amp_dtype(tcfg.get("amp_dtype", "bfloat16"))
    recalibrate_bn(model, train_probe_loader, device, use_amp, amp_dtype, num_batches=20)
    model.eval()
    sigreg_weight = float(tcfg.get("sigreg_weight", 0.05))
    max_samples = int(tcfg.get("probe_max_samples", 2048))

    totals: dict[str, float] = {}
    n_batches = 0
    all_z_sample = []
    roll_accum: dict[str, float] = {}

    for i, batch in enumerate(val_loader):
        obs = batch["obs"].to(device, non_blocking=True)
        actions = batch["actions"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            _, stats, z = compute_loss(
                model,
                obs,
                actions,
                sigreg_weight=sigreg_weight,
                rollout_steps=int(tcfg.get("rollout_steps", 1)),
                rollout_weight=float(tcfg.get("rollout_weight", 0.5)),
            )
            rm = evaluate_open_loop_rollout(model, z, actions, ctx_len=2)

        for k, v in stats.items():
            totals[k] = totals.get(k, 0.0) + v
        for k, v in rm.items():
            roll_accum[k] = roll_accum.get(k, 0.0) + v
        n_batches += 1
        if i < 4:
            all_z_sample.append(z.cpu())

    metrics = {f"val_{k}": v / max(1, n_batches) for k, v in totals.items()}
    metrics.update({f"val_{k}": v / max(1, n_batches) for k, v in roll_accum.items()})
    if all_z_sample:
        metrics.update(compute_collapse_metrics(torch.cat(all_z_sample, dim=0)))

    z_tr, s_tr = collect_probe_features(
        model, train_probe_loader, device, use_amp, amp_dtype, max_samples=max_samples
    )
    z_va, s_va = collect_probe_features(
        model, val_loader, device, use_amp, amp_dtype, max_samples=max_samples
    )
    metrics.update(evaluate_linear_probe(z_tr, s_tr, z_va, s_va))
    return metrics


def _plot_series(ax, history: list[dict[str, float]], key: str, label: str) -> None:
    pts = [(r["epoch"], r[key]) for r in history if key in r and not np.isnan(r[key])]
    if pts:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o" if len(xs) <= 20 else None, markersize=3, label=label)


def save_plots(history: list[dict[str, float]], out_dir: Path) -> None:
    if len(history) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    _plot_series(axes[0], history, "train_pred_loss", "train pred")
    _plot_series(axes[0], history, "val_pred_loss", "val pred")
    axes[0].set_title("Prediction MSE")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    _plot_series(axes[1], history, "train_sigreg_loss", "train sigreg")
    _plot_series(axes[1], history, "val_sigreg_loss", "val sigreg")
    axes[1].set_title("SIGReg Loss")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    _plot_series(axes[2], history, "probe_r2_block_xy", "block xy R²")
    _plot_series(axes[2], history, "probe_r2_agent", "agent xy R²")
    _plot_series(axes[2], history, "probe_r2_block_ang", "block ang R²")
    axes[2].set_title("Linear Probe R²")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylim(-0.2, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PushT JEPA world model.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--encoder-type", type=str, default=None, choices=["vit_tiny", "cnn"])
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--sigreg-weight", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--sadl-weight", type=float, default=None)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--train-path", type=str, default=None)
    parser.add_argument("--val-path", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None,
                        help="checkpoint (latest.pt) to continue: uses its cfg, weights and LR schedule position")
    args = parser.parse_args()

    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume is not None:
        cfg = resume["cfg"]
    else:
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.save_dir is not None:
        cfg["train"]["save_dir"] = args.save_dir
    if args.encoder_type is not None:
        cfg["model"]["encoder_type"] = args.encoder_type
    if args.stride is not None:
        cfg["data"]["train_stride"] = args.stride
    if args.rollout_steps is not None:
        cfg["train"]["rollout_steps"] = args.rollout_steps
    if args.sigreg_weight is not None:
        cfg["train"]["sigreg_weight"] = args.sigreg_weight
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.sadl_weight is not None:
        cfg["train"]["sadl_weight"] = args.sadl_weight
    if args.train_path is not None:
        cfg["data"]["train_path"] = args.train_path
    if args.val_path is not None:
        cfg["data"]["val_path"] = args.val_path

    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    dcfg = cfg["data"]
    tcfg = cfg["train"]
    save_dir = Path(tcfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    train_stride = int(dcfg.get("train_stride", 1))
    train_ds = PushTSequenceDataset(dcfg["train_path"], seq_len=int(dcfg["seq_len"]), stride=train_stride)
    val_ds = PushTSequenceDataset(dcfg["val_path"], seq_len=int(dcfg["seq_len"]), stride=2)
    if train_ds.img_size != val_ds.img_size:
        raise ValueError(f"train/val resolution mismatch: {train_ds.img_size} vs {val_ds.img_size}")
    # The dataset's resolution wins, so the model and the evaluator (via the checkpoint cfg) match it.
    cfg["model"]["img_size"] = cfg["env"]["img_size"] = train_ds.img_size
    with open(save_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)
    print(f"Dataset: train={len(train_ds)} windows (stride={train_stride}), val={len(val_ds)} windows | device={device}")

    num_workers = int(dcfg.get("num_workers", 4))
    batch_size = int(dcfg.get("batch_size", 64))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    train_probe_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
    )
    # Shuffle val indices with a fixed seed so SIGReg sees uncorrelated batches across episodes
    val_gen = torch.Generator().manual_seed(int(cfg.get("seed", 42)) + 999)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=val_gen,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
    )

    model = PushTJEPA(cfg).to(device)
    if resume is not None:
        model.load_state_dict(resume["model"])
    total_params, trainable_params = count_parameters(model)
    print(
        f"Model ({cfg['model']['encoder_type']}): "
        f"{total_params/1e6:.2f}M params ({trainable_params/1e6:.2f}M trainable)"
    )

    if bool(tcfg.get("compile", False)) and device.type == "cuda":
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 1e-2)),
        betas=(0.9, 0.95),
    )

    epochs = int(tcfg["epochs"])
    steps_per_epoch = len(train_loader)
    if args.max_steps_per_epoch is not None:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(float(tcfg.get("warmup_epochs", 2)) * steps_per_epoch)
    start_epoch = resume["epoch"] + 1 if resume is not None else 1
    lr_fn = build_lr_lambda(warmup_steps, total_steps)
    start_step = (start_epoch - 1) * steps_per_epoch
    # shortcut: optimizer moments are not checkpointed, so AdamW restarts them on resume; save them if resumes become common.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_fn(s + start_step))

    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    amp_dtype = get_amp_dtype(tcfg.get("amp_dtype", "bfloat16"))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    sigreg_weight = float(tcfg.get("sigreg_weight", 0.05))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    eval_every = int(tcfg.get("eval_every", 2))
    rollout_steps = int(tcfg.get("rollout_steps", 1))
    rollout_weight = float(tcfg.get("rollout_weight", 0.5))
    sadl_weight = float(tcfg.get("sadl_weight", 0.0))

    csv_path = save_dir / "metrics.csv"
    history: list[dict[str, float]] = []
    if resume is not None and csv_path.exists():
        with open(csv_path, newline="") as f:
            history = [{k: float(v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]
        history = [r for r in history if r["epoch"] < start_epoch]
    best_score = min(
        (r.get("val_roll_k3_vs_copy", r.get("val_pred_loss", float("inf"))) for r in history if "val_pred_loss" in r),
        default=float("inf"),
    )

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0 = time.time()
        accum = {"loss": 0.0, "pred_loss": 0.0, "sigreg_loss": 0.0, "roll_loss": 0.0, "sadl_loss": 0.0}
        n_steps = 0

        pbar = tqdm(train_loader, total=steps_per_epoch, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for step_idx, batch in enumerate(pbar):
            if args.max_steps_per_epoch is not None and step_idx >= args.max_steps_per_epoch:
                break
            obs = batch["obs"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss, stats, _ = compute_loss(
                    model,
                    obs,
                    actions,
                    sigreg_weight=sigreg_weight,
                    rollout_steps=rollout_steps,
                    rollout_weight=rollout_weight,
                    sadl_weight=sadl_weight,
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            scheduler.step()
            for k in accum:
                accum[k] += stats[k]
            n_steps += 1
            if step_idx % 20 == 0:
                pbar.set_postfix(
                    loss=f"{stats['loss']:.3f}",
                    pred=f"{stats['pred_loss']:.3f}",
                    sig=f"{stats['sigreg_loss']:.2f}",
                )

        elapsed = time.time() - t0
        row: dict[str, float] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_sec": elapsed,
        }
        for k, v in accum.items():
            row[f"train_{k}"] = v / max(1, n_steps)

        should_eval = (epoch == 1) or (epoch % eval_every == 0) or (epoch == epochs)
        if should_eval:
            val_metrics = evaluate(model, train_probe_loader, val_loader, device, cfg)
            row.update(val_metrics)
            score = val_metrics.get("val_roll_k3_vs_copy", val_metrics["val_pred_loss"])
            if score < best_score:
                best_score = score
                torch.save(
                    {"epoch": epoch, "model": model.state_dict(), "cfg": cfg, "metrics": row},
                    save_dir / "best.pt",
                )
            msg = (
                f"[ep {epoch:03d}] {elapsed:.1f}s | "
                f"train pred={row['train_pred_loss']:.4f} sig={row['train_sigreg_loss']:.2f} | "
                f"val pred={row['val_pred_loss']:.4f} k3/copy={row.get('val_roll_k3_vs_copy', float('nan')):.3f} | "
                f"std={row.get('z_std_mean', float('nan')):.3f} rank={row.get('z_eff_rank', float('nan')):.1f} | "
                f"probe block={row.get('probe_block_err_px', float('nan')):.1f}px "
                f"R2={row.get('probe_r2_block_xy', float('nan')):.3f} ang={row.get('probe_block_ang_deg', float('nan')):.1f}°"
            )
            print(msg)
        else:
            print(
                f"[ep {epoch:03d}] {elapsed:.1f}s | "
                f"train loss={row['train_loss']:.4f} pred={row['train_pred_loss']:.4f} sig={row['train_sigreg_loss']:.2f}"
            )

        # Rotate latest checkpoint only (keeps disk usage small)
        torch.save(
            {"epoch": epoch, "model": model.state_dict(), "cfg": cfg, "metrics": row},
            save_dir / "latest.pt",
        )

        history.append(row)
        # Rewrite CSV with union of keys so header always matches
        all_keys = list(dict.fromkeys(k for r in history for k in r.keys()))
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(history)
        save_plots(history, save_dir)

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"Peak CUDA memory allocated: {peak_mb:.1f} MiB")
    print(f"Done. Artifacts saved to {save_dir}")


if __name__ == "__main__":
    main()
