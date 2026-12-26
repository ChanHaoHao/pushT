"""Train LeWM with le-wm's recipe (config/train/lewm.yaml + train.py) on our LeWM-format HDF5 data.

Same as le-wm: model, loss (teacher-forced next embedding over 3 frames of history + SIGReg 0.09,
1024 projections), AdamW lr 5e-5 wd 1e-3, 1% linear warmup then cosine to 0 stepped per batch,
batch 128, bf16 autocast, grad-norm clip 1.0, z-scored actions.
Differs: steps are capped by --max-steps (le-wm: 100 epochs over 2.3M frames), validation is our
separate val file, and windows start on our stored 5-env-step grid.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pusht_jepa.dataset import PushTSequenceDataset, preprocess_obs_tensor
from pusht_jepa.lewm import SIGReg, build_lewm, lewm_loss
from pusht_jepa.metrics import compute_collapse_metrics, evaluate_linear_probe, evaluate_open_loop_rollout
from pusht_jepa.train import build_lr_lambda, set_seed


def action_stats(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension mean/std over every env-step action in the file (le-wm get_column_normalizer)."""
    with h5py.File(path, "r") as f:
        assert f.attrs.get("action_format") == "lewm_relative", f"{path} was not collected with --lewm-actions"
        a = np.concatenate([f[k]["actions"][:] for k in f]).reshape(-1, 2)
    return torch.tensor(a.mean(0), dtype=torch.float32), torch.tensor(a.std(0, ddof=1), dtype=torch.float32)


def norm_actions(a: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """(B, T, 2k) -> z-scored per env-step dimension, same layout."""
    b, t, d = a.shape
    return ((a.view(b, t, d // 2, 2) - mean) / std).view(b, t, d)


@torch.no_grad()
def recalibrate_bn(model, sigreg, loader, mean, std, dev, args, num_batches: int = 20) -> None:
    """Recompute BatchNorm running stats with the current weights (train-mode forward, as in training).

    The projector's input has a large common offset that BN makes free to drift ~0.01 per step, about
    one batch std, so the EMA running mean lags far behind and eval-mode outputs blow up without this.
    """
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average over the batches below
    model.train()
    w = args.history + 1
    for _, batch in zip(range(num_batches), loader):
        obs = preprocess_obs_tensor(batch["obs"][:, :w].to(dev, non_blocking=True))
        act = norm_actions(batch["actions"][:, : w - 1].to(dev), mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lewm_loss(model, sigreg, obs, act, args.history, 1, args.sigreg_weight)
    for bn in bns:
        bn.momentum = 0.1


@torch.no_grad()
def evaluate(model, sigreg, val_loader, probe_train_loader, mean, std, dev, args) -> dict[str, float]:
    recalibrate_bn(model, sigreg, probe_train_loader, mean, std, dev, args)
    model.eval()
    sums: dict[str, float] = {}
    n, zs = 0, []
    for i, batch in enumerate(val_loader):
        obs = preprocess_obs_tensor(batch["obs"].to(dev, non_blocking=True))
        act = norm_actions(batch["actions"].to(dev), mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            w = args.history + 1  # le-wm loss window: history + num_preds frames
            _, pred, sig, _ = lewm_loss(model, sigreg, obs[:, :w], act[:, : w - 1], args.history, 1, args.sigreg_weight)
            z = model.encode_sequence(obs).float()
            roll = evaluate_open_loop_rollout(model, z, act, ctx_len=args.history)
        for k, v in {"val_pred_loss": pred.item(), "val_sigreg_loss": sig.item(),
                     **{f"val_{k}": v for k, v in roll.items()}}.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
        if i < 4:
            zs.append(z.cpu())
    m = {k: v / n for k, v in sums.items()}
    m.update(compute_collapse_metrics(torch.cat(zs)))

    def feats(loader):
        out_z, out_s, count = [], [], 0
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_z.append(model.encode_sequence(preprocess_obs_tensor(batch["obs"][:, :1].to(dev)))[:, 0].float().cpu().numpy())
            out_s.append(batch["states"][:, 0].numpy())
            count += len(out_s[-1])
            if count >= 2048:
                break
        return np.concatenate(out_z)[:2048], np.concatenate(out_s)[:2048]

    m.update(evaluate_linear_probe(*feats(probe_train_loader), *feats(val_loader)))
    model.train()
    return m


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-path", default="data/pusht_train.h5")
    p.add_argument("--val-path", default="data/pusht_val.h5")
    p.add_argument("--save-dir", default="runs/lewm_exact")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--sigreg-weight", type=float, default=0.09)
    p.add_argument("--history", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=3072)
    p.add_argument("--grad-checkpoint", action="store_true", help="recompute encoder activations (memory only)")
    args = p.parse_args()

    set_seed(args.seed)
    dev = torch.device("cuda")
    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)

    # uint8 from workers: float32 224-px batches in shared memory ran the host out of RAM
    train_ds = PushTSequenceDataset(args.train_path, seq_len=args.history + 1, stride=1, raw_uint8=True)
    val_ds = PushTSequenceDataset(args.val_path, seq_len=8, stride=2, raw_uint8=True)  # 8 frames: room for 5-step rollouts
    mean, std = action_stats(args.train_path)
    with h5py.File(args.train_path, "r") as f:
        img_size, frame_skip = int(f.attrs["img_size"]), int(f.attrs["frame_skip"])
    cfg = {"model": "lewm", "img_size": img_size, "action_dim": 2 * frame_skip, "history": args.history,
           "action_mean": mean.tolist(), "action_std": std.tolist(), "args": vars(args)}
    print(f"train {len(train_ds)} windows | val {len(val_ds)} windows | img {img_size} | action mean "
          f"{mean.numpy().round(3)} std {std.numpy().round(3)}")

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=g,
                              num_workers=args.num_workers, pin_memory=True, persistent_workers=True,
                              prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=True, num_workers=2,
                            generator=torch.Generator().manual_seed(args.seed + 1))
    probe_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2,
                              generator=torch.Generator().manual_seed(args.seed + 2))

    model = build_lewm(action_dim=2 * frame_skip, img_size=img_size, history_size=args.history).to(dev)
    if args.grad_checkpoint:
        model.encoder.activation_checkpointing_enable() if hasattr(model.encoder, "activation_checkpointing_enable") else model.encoder.gradient_checkpointing_enable()
    sigreg = SIGReg(knots=17, num_proj=1024).to(dev)
    mean, std = mean.to(dev), std.to(dev)
    print(f"params {sum(q.numel() for q in model.parameters()) / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(max(1, args.max_steps // 100), args.max_steps))

    log_path = save / "metrics.csv"
    writer, step, t0 = None, 0, time.time()
    run_pred, run_sig, run_n = 0.0, 0.0, 0
    pbar = tqdm(total=args.max_steps, desc="train")
    model.train()
    while step < args.max_steps:
        for batch in train_loader:
            obs = preprocess_obs_tensor(batch["obs"].to(dev, non_blocking=True))
            act = norm_actions(batch["actions"].to(dev, non_blocking=True), mean, std)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, pred, sig, _ = lewm_loss(model, sigreg, obs, act, args.history, 1, args.sigreg_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_pred, run_sig, run_n = run_pred + pred.item(), run_sig + sig.item(), run_n + 1
            pbar.update(1)
            pbar.set_postfix(pred=f"{pred.item():.4f}", sig=f"{sig.item():.2f}")

            if step % args.eval_every == 0 or step == args.max_steps:
                m = evaluate(model, sigreg, val_loader, probe_loader, mean, std, dev, args)
                row = {"step": step, "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t0,
                       "train_pred_loss": run_pred / run_n, "train_sigreg_loss": run_sig / run_n, **m}
                run_pred, run_sig, run_n = 0.0, 0.0, 0
                if writer is None:
                    fh = open(log_path, "w", newline="")
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fh.flush()
                ck = {"step": step, "model": model.state_dict(), "cfg": cfg, "metrics": row}
                torch.save(ck, save / f"ckpt_step{step:06d}.pt")
                torch.save(ck, save / "latest.pt")
                tqdm.write(
                    f"[step {step}] train pred={row['train_pred_loss']:.4f} sig={row['train_sigreg_loss']:.2f} | "
                    f"val pred={m['val_pred_loss']:.4f} k1/copy={m.get('val_roll_k1_vs_copy', float('nan')):.3f} "
                    f"k3/copy={m.get('val_roll_k3_vs_copy', float('nan')):.3f} | rank={m['z_eff_rank']:.1f} | "
                    f"probe block={m['probe_block_err_px']:.1f}px R2={m['probe_r2_block_xy']:.3f} "
                    f"ang={m['probe_block_ang_deg']:.1f}deg R2={m['probe_r2_block_ang']:.3f} agent={m['probe_agent_err_px']:.1f}px"
                )
            if step >= args.max_steps:
                break
    pbar.close()
    print(f"Peak CUDA memory allocated: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB | saved to {save}")


if __name__ == "__main__":
    main()
