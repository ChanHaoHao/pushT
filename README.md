# PushT JEPA (LeWorldModel-style)

Compact end-to-end pixel-to-latent Joint-Embedding Predictive Architecture (JEPA) for PushT, tuned for a **6 GB VRAM laptop GPU (RTX 4050 Max-Q)**, **15 GB RAM**, and tight disk space.

## Current best: a small model distilled from LeWM (74% planning success)

The official LeWM PushT model (18M parameters) plans at 92%. Training a world model from scratch on this
laptop never got close, even with LeWM's exact architecture and recipe. Distillation does: a **5.95M-parameter
student on 96 px frames** trained to copy the frozen LeWM teacher plans at **74%**, and it is the first model
here whose latent encodes the block angle.

### Results

All rows use le-wm's own PushT eval: the same 50 start/goal pairs (seed 42) from the expert dataset, goal 25
steps ahead, 50-step budget, CEM (300 samples, 30 iterations), horizon 5 with 5-step action blocks.
Probe columns are frozen linear probes on our val set.

| Model | Params | Input | Planning success | Block xy R² | Angle R² |
|---|---|---|---|---|---|
| Official LeWM (teacher) | 18.0M | 224 px | **92%** (46/50) | – | – |
| **Distilled student** (`runs/distill_small`) | **5.95M** | **96 px** | **74%** (37/50) | 0.97 | **0.72** |
| LeWM-exact, trained from scratch on our data | 18.0M | 224 px | 6% (3/50) | 0.94 | ≈ 0 |

The student also plans 4–9× faster (13–29 s per CEM call for 50 envs, against 117 s for the 18M model).
One eval of 50 episodes has roughly ±6 points of noise.

### Findings

- **The code was not the problem.** Our copy of LeWM (`src/pusht_jepa/lewm.py`) loads the official
  checkpoint with `strict=True` and matches le-wm's outputs to ~1e-6; the official weights reach 92% in
  le-wm's harness. Frames rendered by our gym_pusht env are pixel-identical to le-wm's `swm/PushT-v1`.
- **Training from scratch on our data fails to plan.** The LeWM-exact model (same architecture, loss, SIGReg,
  optimiser and action format, 17k steps on 150k scripted windows) trained smoothly but planned at 6%.
  LeWM itself trained ~1.6M steps on 2.3M expert frames.
- **The angle problem was the training signal, not model size or resolution.** Every self-supervised run
  (6- and 12-layer, 96/128/224 px, absolute or LeWM-style actions, random or rotation-heavy data) gave angle
  R² ≈ 0. The distilled 96 px student reaches 0.64 after 1k steps and 0.72 at the end.
- **Actions:** LeWM's action is 5 *relative* env-step moves per model step (10 dims, target = agent + 100·a),
  not one absolute target held for 5 steps. Both predict one latent step spanning 5 env steps.
- **Operational gotchas** (all handled in the code): projector BatchNorm running means lag badly when training
  with SIGReg, so `train_lewm.py` recalibrates BN before every eval (the student uses LayerNorm instead);
  float32 224 px batches in DataLoader shared memory ran the host out of RAM, so workers send uint8.

Remaining gap to the teacher, ideas in order: train the student predictor on the student's own embeddings
(it currently sees the teacher's, but plans with its own), add a multi-step rollout loss (the planner chains
5 predictions), and try 128 px input.

### How it is done

Distillation (`src/pusht_jepa/distill.py`): the student is the same `LeWM` class at our original small
size (6-layer ViT-Tiny, patch 8 on 96 px; 4-layer AdaLN predictor, 6×32 heads, MLP 768; LayerNorm MLP heads).
Three MSE losses against the frozen teacher, summed:

1. **Encoder:** student(96 px frame) → teacher(224 px frame) embedding.
2. **Predictor, dataset actions:** student predictor(teacher history, actions) → teacher predictor output.
3. **Predictor, random actions:** the same with N(0, 1) action chunks, which is what CEM samples when planning.

The targets are fixed, so no SIGReg is needed. Actions are z-scored with the expert dataset's statistics,
the scale the teacher was trained on. 20k steps at batch 128 (AdamW 3e-4, 1% warmup, cosine) take about
3.7 h and 4 GB of VRAM on an RTX 4050 laptop GPU.

```bash
# 0. Teacher: official LeWM PushT weights (huggingface.co/quentinll/lewm-pusht). The checkpoint uses
#    transformers-4 ViT key names; we keep a copy with transformers-5 names at
#    ~/.stable_worldmodel/checkpoints/lewm-pusht-tf5/{weights.pt,config.json}.

# 1. Data: 224 px frames with LeWM-format actions (targeted pushes, clips bucketed by block motion).
uv run python -m pusht_jepa.collect_data --targeted --lewm-actions --img-size 224 --val-episodes 200

# 2. Distil (writes metrics.csv, checkpoints and harness/{weights.pt,config.json} to runs/distill_small)
uv run python -m pusht_jepa.distill

# 3. Plan with it in le-wm's harness (a le-wm checkout with its own venv, next to this repo)
ln -sfn "$PWD/runs/distill_small/harness" ~/.stable_worldmodel/checkpoints/distill-small
cd ../le-wm && .venv/bin/python ../pushT/scripts/eval_lewm_harness.py \
    --config-path="$PWD/config/eval" --config-name=pusht.yaml policy=distill-small eval.img_size=96
```

`python -m pusht_jepa.train_lewm` trains LeWM from scratch with le-wm's recipe (the 6% baseline above).
The rest of this README describes the original self-supervised pipeline.

## Architecture
- **Encoder (`ViT-Tiny` or `CNN`)**: Encodes `96×96` RGB frames directly into a `192`-dim latent vector `z_t`.
- **Predictor (`CausalActionPredictor`)**: Causal Transformer with **AdaLN-Zero** action conditioning, predicting `z_{t+1}` from latent history and normalized actions.
- **Anti-Collapse (`SIGReg`)**: Epps-Pulley Sliced Isotropic Gaussian Regularizer pushing embeddings toward `N(0, I)` in float32 — no EMA target encoder or stop-gradient tricks needed.
- **Planner (`LatentPlanner`)**: Batched GPU **CEM / MPPI** receding-horizon MPC minimizing latent distance to a goal image embedding.

## Quickstart

```bash
# 1. Collect compact diverse PushT dataset (lzf-compressed HDF5, uint8 RGB)
#    --img-size sets the render resolution (default 96); training follows the dataset's size.
#    Keep img_size divisible by model.patch_size for the ViT encoder.
uv run python -m pusht_jepa.collect_data --train-episodes 600 --val-episodes 80
uv run python -m pusht_jepa.collect_data --img-size 128 \
    --train-path data/pusht_train_128.h5 --val-path data/pusht_val_128.h5

# 2. Train end-to-end JEPA world model (BF16 AMP on RTX 4050)
uv run python -m pusht_jepa.train --config configs/default.yaml

# 3. Evaluate goal-conditioned MPC planning (writes eval_summary.json + GIFs)
uv run python -m pusht_jepa.evaluate --ckpt runs/lewm_pusht/best.pt --num-episodes 20
```

## Diagnostics to Watch
- `z_std_mean`, `z_eff_rank`: should stay healthy (no collapse toward 0 or rank 1).
- `val_roll_k3_vs_copy`: open-loop 3-step rollout MSE divided by copy baseline (`< 1.0` means dynamics are beating persistence).
- `probe_block_err_px`, `probe_r2_block_xy`: frozen linear probe predicting T-block pose from `z_t`. High R² means the encoder preserves the spatial state needed for planning.
