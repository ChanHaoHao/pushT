# PushT JEPA (LeWorldModel-style)

Compact end-to-end pixel-to-latent Joint-Embedding Predictive Architecture (JEPA) for PushT, tuned for a **6 GB VRAM laptop GPU (RTX 4050 Max-Q)**, **15 GB RAM**, and tight disk space.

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
