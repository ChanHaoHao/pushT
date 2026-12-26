"""Distil the official LeWM PushT model (teacher, frozen) into a small LeWM-architecture student.

The student is the same LeWM class at our original small size (6-layer ViT on 96 px, 4-layer predictor),
so le-wm's eval harness can load it. Losses, all MSE against teacher outputs:
  enc:  student(96 px frame)                              -> teacher(224 px frame) embedding
  pred: student predictor(teacher history, actions)       -> teacher predictor output, with the
        dataset's actions and with random N(0,1) action chunks (what CEM samples at planning time)
Targets are fixed teacher outputs, so no SIGReg is needed. LayerNorm replaces BatchNorm in the student's
MLPs to avoid BN running-stat drift. Actions are z-scored with the teacher's expert-data statistics,
because the teacher's action encoder was trained on that scale.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from pusht_jepa.dataset import PushTSequenceDataset, preprocess_obs_tensor
from pusht_jepa.lewm import build_lewm, harness_config
from pusht_jepa.metrics import compute_collapse_metrics, evaluate_linear_probe, evaluate_open_loop_rollout
from pusht_jepa.train import build_lr_lambda, set_seed
from pusht_jepa.train_lewm import norm_actions

TEACHER = Path.home() / ".stable_worldmodel/checkpoints/lewm-pusht-tf5/weights.pt"
# per-dim mean/std of the expert dataset's env-step actions, as le-wm's eval fits them (StandardScaler)
EXPERT_ACTION_MEAN = [-0.00781276, 0.00686056]
EXPERT_ACTION_STD = [0.20824118, 0.20649128]
STUDENT = dict(img_size=96, patch_size=8, enc_depth=6, pred_depth=4, pred_heads=6, pred_dim_head=32,
               pred_mlp=768, proj_hidden=512, norm="layer", dropout=0.0)


def to_size(x: torch.Tensor, size: int) -> torch.Tensor:
    """(B, T, 3, H, W) normalised pixels -> (B, T, 3, size, size), same op as le-wm eval's Resize."""
    b = x.size(0)
    x = F.interpolate(x.flatten(0, 1), size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x.unflatten(0, (b, -1))


def distill_losses(student, teacher, pix224, act, history: int, img_size: int):
    """pix224 (B, history+1, 3, 224, 224); act (B, history, A) z-scored. Returns enc, pred_data, pred_rand."""
    with torch.no_grad():
        z_t = teacher.encode_sequence(pix224)
        rand = torch.randn_like(act)
        p_t = teacher.predict(z_t[:, :history], teacher.action_encoder(act))
        p_t_rand = teacher.predict(z_t[:, :history], teacher.action_encoder(rand))
    z_s = student.encode_sequence(to_size(pix224, img_size))
    p_s = student.predict(z_t[:, :history], student.action_encoder(act))
    p_s_rand = student.predict(z_t[:, :history], student.action_encoder(rand))
    return F.mse_loss(z_s, z_t), F.mse_loss(p_s, p_t), F.mse_loss(p_s_rand, p_t_rand)


def load_teacher(dev) -> torch.nn.Module:
    teacher = build_lewm()
    teacher.load_state_dict(torch.load(TEACHER, map_location="cpu", weights_only=True))
    return teacher.to(dev).eval().requires_grad_(False)


@torch.no_grad()
def evaluate(student, teacher, val_loader, probe_loader, mean, std, dev, args) -> dict[str, float]:
    student.eval()
    sums: dict[str, float] = {}
    n, zs = 0, []
    w = args.history + 1
    for i, batch in enumerate(val_loader):
        pix = preprocess_obs_tensor(batch["obs"].to(dev, non_blocking=True))
        act = norm_actions(batch["actions"].to(dev), mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc, pd, pr = distill_losses(student, teacher, pix[:, :w], act[:, : w - 1], args.history, args.img_size)
            z_t_var = teacher.encode_sequence(pix[:, :w]).float().var(dim=(0, 1)).mean()
            z_s = student.encode_sequence(to_size(pix, args.img_size)).float()
            roll = evaluate_open_loop_rollout(student, z_s, act, ctx_len=args.history)
        row = {"val_enc_mse": enc.item(), "val_pred_mse": pd.item(), "val_pred_rand_mse": pr.item(),
               "val_enc_rel": (enc / z_t_var).item(), **{f"val_{k}": v for k, v in roll.items()}}
        for k, v in row.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
        if i < 4:
            zs.append(z_s.cpu())
    m = {k: v / n for k, v in sums.items()}
    m.update(compute_collapse_metrics(torch.cat(zs)))

    def feats(loader):
        out_z, out_s, count = [], [], 0
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pix = preprocess_obs_tensor(batch["obs"][:, :1].to(dev))
                out_z.append(student.encode_sequence(to_size(pix, args.img_size))[:, 0].float().cpu().numpy())
            out_s.append(batch["states"][:, 0].numpy())
            count += len(out_s[-1])
            if count >= 2048:
                break
        return np.concatenate(out_z)[:2048], np.concatenate(out_s)[:2048]

    m.update(evaluate_linear_probe(*feats(probe_loader), *feats(val_loader)))
    student.train()
    return m


def save_for_harness(student, save: Path, history: int) -> None:
    """save/harness/{weights.pt,config.json}: le-wm's checkpoint layout, which allows one .pt per folder.

    Symlink save/harness into ~/.stable_worldmodel/checkpoints/<name> to evaluate it.
    """
    d = save / "harness"
    d.mkdir(exist_ok=True)
    torch.save(student.state_dict(), d / "weights.pt")
    (d / "config.json").write_text(json.dumps(harness_config(history_size=history, **STUDENT), indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-path", default="data/pusht_train.h5")
    p.add_argument("--val-path", default="data/pusht_val.h5")
    p.add_argument("--save-dir", default="runs/distill_small")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--history", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=3072)
    args = p.parse_args()
    args.img_size = STUDENT["img_size"]

    set_seed(args.seed)
    dev = torch.device("cuda")
    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)

    train_ds = PushTSequenceDataset(args.train_path, seq_len=args.history + 1, stride=1, raw_uint8=True)
    val_ds = PushTSequenceDataset(args.val_path, seq_len=8, stride=2, raw_uint8=True)
    assert train_ds[0]["obs"].shape[1] == 224, "teacher needs 224 px frames"
    mean = torch.tensor(EXPERT_ACTION_MEAN, device=dev)
    std = torch.tensor(EXPERT_ACTION_STD, device=dev)

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=g,
                              num_workers=args.num_workers, pin_memory=True, persistent_workers=True,
                              prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=True, num_workers=2,
                            generator=torch.Generator().manual_seed(args.seed + 1))
    probe_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2,
                              generator=torch.Generator().manual_seed(args.seed + 2))

    teacher = load_teacher(dev)
    student = build_lewm(history_size=args.history, **STUDENT).to(dev)
    print(f"train {len(train_ds)} windows | val {len(val_ds)} | teacher "
          f"{sum(q.numel() for q in teacher.parameters()) / 1e6:.2f}M | student "
          f"{sum(q.numel() for q in student.parameters()) / 1e6:.2f}M")

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(max(1, args.max_steps // 100), args.max_steps))
    cfg = {"model": "lewm_student", **STUDENT, "history": args.history, "action_mean": EXPERT_ACTION_MEAN,
           "action_std": EXPERT_ACTION_STD, "args": vars(args)}

    writer, step, t0 = None, 0, time.time()
    run = np.zeros(3)
    run_n = 0
    pbar = tqdm(total=args.max_steps, desc="distill")
    student.train()
    while step < args.max_steps:
        for batch in train_loader:
            pix = preprocess_obs_tensor(batch["obs"].to(dev, non_blocking=True))
            act = norm_actions(batch["actions"].to(dev, non_blocking=True), mean, std)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                enc, pd, pr = distill_losses(student, teacher, pix, act, args.history, args.img_size)
                loss = enc + pd + pr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run += [enc.item(), pd.item(), pr.item()]
            run_n += 1
            pbar.update(1)
            pbar.set_postfix(enc=f"{enc.item():.4f}", pred=f"{pd.item():.4f}", rand=f"{pr.item():.4f}")

            if step % args.eval_every == 0 or step == args.max_steps:
                m = evaluate(student, teacher, val_loader, probe_loader, mean, std, dev, args)
                tr = run / run_n
                row = {"step": step, "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t0,
                       "train_enc_mse": tr[0], "train_pred_mse": tr[1], "train_pred_rand_mse": tr[2], **m}
                run[:], run_n = 0, 0
                if writer is None:
                    fh = open(save / "metrics.csv", "w", newline="")
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fh.flush()
                ck = {"step": step, "model": student.state_dict(), "cfg": cfg, "metrics": row}
                torch.save(ck, save / f"ckpt_step{step:06d}.pt")
                save_for_harness(student, save, args.history)
                tqdm.write(
                    f"[step {step}] enc={m['val_enc_mse']:.4f} (rel {m['val_enc_rel']:.3f}) "
                    f"pred={m['val_pred_mse']:.4f} rand={m['val_pred_rand_mse']:.4f} | "
                    f"k1/copy={m.get('val_roll_k1_vs_copy', float('nan')):.3f} "
                    f"k3/copy={m.get('val_roll_k3_vs_copy', float('nan')):.3f} | rank={m['z_eff_rank']:.1f} | "
                    f"probe block R2={m['probe_r2_block_xy']:.3f} ang R2={m['probe_r2_block_ang']:.3f} "
                    f"agent={m['probe_agent_err_px']:.1f}px"
                )
            if step >= args.max_steps:
                break
    pbar.close()
    print(f"Peak CUDA memory allocated: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB | saved to {save}")


if __name__ == "__main__":
    main()
