# PushT JEPA: training findings

The model trained here is a ViT-Tiny JEPA (192-dim latent, SIGReg) on 96 px frames. It was trained for 30 epochs at batch size 64 and evaluated with CEM goal-reaching MPC over 20 validation episodes.
Run outputs live in `runs/`, which is gitignored and stays local.

## TL;DR

- **The latent did not collapse, but the encoder did.** The rank and std of the projected latent `z` look healthy. That is because the projector's final BatchNorm rescales tiny differences in the encoder readout `h`. In the baseline, `h` is 99.994% the same for every input.
- **The block angle is poorly represented.** A linear probe misses the angle by about 75°; 90° is chance level. Position is fine (block xy R² ≈ 0.89).
- **Fixes for collapse do not fix the angle.** SADL repairs the encoder collapse and improves the dynamics about 6×, but the latent ends up holding *less* angle information. Policy success is the same as the baseline (20%).
- **An evaluation bug was found and fixed.** The MPC start state was not actually being restored (commit `6316699`).

## 1. Setup notes

- `configs/default.yaml` sets `batch_size: 128`. With `vit_tiny` this runs out of memory on the first step on a 6 GB GPU. Every run here used `--batch-size 64`, which peaks at 3.3 GB. The config default has not been changed yet.
- One epoch takes about 230 s on an RTX 4050 laptop GPU, so 30 epochs take about 2 h.

## 2. Baseline run (`runs/lewm_pusht`)

| epoch | val pred | k3/copy | z eff. rank | block xy R² | block err | angle err (linear) |
|---|---|---|---|---|---|---|
| 2 | 0.332 | 0.669 | 30.2 | 0.863 | 51.6 px | 69.6° |
| 6 | 0.125 | 0.272 | 28.6 | 0.902 | 45.7 px | 70.1° |
| 16 | 0.093 | 0.175 | 26.8 | 0.906 | 45.9 px | 77.3° |
| 30 | 0.154 | 0.262 | 28.0 | 0.877 | 50.9 px | 75.2° |

- Prediction loss reached its minimum around epoch 16 and drifted upward after that. `best.pt` is selected by k3/copy, so it comes from epoch 16.
- Effective rank measures how many independent directions the latent actually uses. A value of 1 means collapse and 192 means fully isotropic. The true state has about 5 degrees of freedom, so 27–40 is healthy. The caveat is that this rank is measured *after* BatchNorm (see §4).

## 3. Evaluation bug: the start state was not restored (fixed)

`set_env_state_from_vec` wrote directly into the pymunk bodies and then called `space.step(0.0)`. That has two problems:

1. A zero-length step does not refresh pymunk's cached shape geometry. As a result, `env.render()` kept drawing the random reset scene, and the planner's first observation showed the wrong scene.
2. gym_pusht sets the block's position before its angle, and pymunk rotates about the centre of mass at local (0, 45). So the block also ended up 44–72 px away from the requested position.

The fix uses `env.reset(options={"reset_to_state": ...})` and pre-shifts the position by `R(θ)c − c`. After the fix, the restored state matches to within 1e-7 and the frame matches the stored dataset frame exactly (pixel difference 0.0) across 60 states.

| baseline `best.pt`, 20 episodes | before fix | after fix |
|---|---|---|
| success | 20% | 20% |
| final block distance | 97 px | 84 px |
| best block distance | 82 px | 63 px |
| final angle error | 58.5° | 55.9° |

## 4. The angle problem: diagnosis

These checks ruled things out:

- **Labels are correct.** Restoring a stored state reproduces the stored frame pixel for pixel.
- **The data has plenty of rotation.** 40% of transitions rotate the block by more than 2°, and 26% by more than 10°.
- **The T is clearly visible at 96 px**, and its orientation can be read by eye.
- **The probe needs enough data.** An MLP on raw pixels with about 2.5k samples scores R² 0. With about 41k samples, an MLP on the frozen baseline latent recovers angle to **35°**. So the angle is present, but weakly and nonlinearly.

This check found the hidden encoder collapse, in the pre-projector readout `h` (the CLS token concatenated with the patch mean, 384-d):

| | eff. rank | mean pairwise cosine | share of energy that varies by input |
|---|---|---|---|
| `h` (baseline) | 35.6 | 0.99994 | 0.006% |
| `z` (after BatchNorm) | 26.6 | — | normal |

The input-dependent part of `h` is about 0.008 per dimension, which is close to the bfloat16 rounding step at that magnitude. A float16 control run made no difference, though, so precision is not what's limiting the model.

## 5. Interventions tried

Short ablations ran 6 epochs × 200 steps. They were scored by the linear probe at epoch 6, where the baseline has angle R² 0.13, 64.7° error, and block R² 0.88.

| change | result | kept? |
|---|---|---|
| SIGReg weight 0.5 / 2.0 | rank rose (to 97–103) but block R² fell to about 0, and agent R² to about 0 too. The 5-D state gets folded to fill 192 isotropic dims, which defeats linear decoding. | no |
| SIGReg per time step across the batch (as in LeWM), instead of pooling B·T correlated frames | at an equivalent strength (λ 0.5), angle and block were the same as baseline; at λ 0.1 rank collapsed to 10 | no (reverted) |
| stop-gradient on prediction targets | angle the same (R² 0.12); block R² fell to 0.22 | no (reverted) |
| float16 instead of bfloat16 AMP | no change | no |
| **SADL** supply regularizer, weight 0.01 | encoder varying-energy share rose from 0.02% to 35%; angle and block about the same | **yes, as an option** (`a88f0ea`) |

### Full 30-epoch SADL run (`runs/lewm_pusht_sadl`, `--sadl-weight 0.01`)

| | baseline | SADL |
|---|---|---|
| encoder varying-energy share | 0.006% | **86%** |
| `h` eff. rank | 45.9 | 61.2 |
| k3/copy (lower is better) | 0.175 | **0.028** |
| angle err, MLP probe (~41k frames) | **35°** | 65° |
| angle err, linear probe | 77° | 78° |
| MPC success (20 episodes) | 20% | 20% |
| final block distance | 84 px | 83 px |
| final angle error | 56° | 49° |

SADL fixes the collapse it was designed for, and the dynamics become far more predictable. However, from epoch 6 onward the angle probe got steadily worse while k3/copy kept improving. The latent became easier to predict partly by dropping the hard-to-predict quantity, contact-driven rotation. With n = 20, a 20% success rate has a standard error of about ±9 points, so the policy difference is not significant.

The SADL port matches the upstream `CanonicalCapacityMatching` implementation (mode `reference_excitation_free_energy`, α = 0.5, ridge 1e-3, SNR 9) to six decimal places on both test inputs.

## 6. Conclusions and next steps

- The angle problem is **not collapse**. It comes from the input and the objective. At 96 px with 8 px patches, the T covers only about 2×2 patches, and nothing in the JEPA loss rewards keeping orientation precisely.
- Candidates, in suggested order:
  1. Higher input resolution or smaller patches. This needs data re-collected at a higher resolution, or `patch_size` 4–6, plus a full run.
  2. A planner goal cost that registers angle better than plain latent MSE does. Even the baseline latent holds angle nonlinearly (35° with an MLP).
  3. Select checkpoints with a probe-aware score, not k3/copy alone. In the SADL run, k3/copy favoured late epochs that held less angle information.
- Housekeeping: set `batch_size: 64` in `configs/default.yaml`.
