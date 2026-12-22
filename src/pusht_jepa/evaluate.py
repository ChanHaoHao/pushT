"""Evaluate a trained PushT JEPA world model with goal-conditioned latent MPC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from pusht_jepa.dataset import preprocess_obs_np
from pusht_jepa.env_utils import (
    denormalize_action,
    extract_state_vector,
    get_agent_pos,
    get_frame,
    make_pusht_env,
    normalize_action,
    step_with_frame_skip,
)
from pusht_jepa.models import PushTJEPA
from pusht_jepa.planner import LatentPlanner


def make_comparison_frame(cur_rgb: np.ndarray, goal_rgb: np.ndarray, text: str) -> np.ndarray:
    """Side-by-side (current | goal) panel with caption bar."""
    h, w, _ = cur_rgb.shape
    canvas = np.zeros((h + 22, w * 2 + 4, 3), dtype=np.uint8)
    canvas[22:, :w] = cur_rgb
    canvas[22:, w + 4 :] = goal_rgb
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.text((4, 4), text, fill=(255, 255, 255))
    return np.asarray(img)


def load_val_goal_episodes(val_path: str, num_episodes: int, delta_steps: int = 12):
    """Extract (start_obs, start_state, goal_obs, goal_state) pairs from validation HDF5.

    Also tests true fixed-distance goal reaching on the exact same physics simulator.
    """
    goals = []
    with h5py.File(val_path, "r") as hf:
        ep_names = sorted(k for k in hf.keys() if k.startswith("ep_"))
        for name in ep_names:
            grp = hf[name]
            frames = grp["frames"]
            states = grp["states"]
            t_len = frames.shape[0]
            if t_len <= delta_steps:
                continue
            # Pick a transition where the block actually moved meaningfully so goal isn't trivial
            start_idx = 0
            goal_idx = min(t_len - 1, start_idx + delta_steps)
            block_disp = float(np.linalg.norm(states[goal_idx, 2:4] - states[start_idx, 2:4]))
            if block_disp < 10.0:
                continue
            goals.append(
                {
                    "ep_name": name,
                    "start_state": np.asarray(states[start_idx], dtype=np.float32),
                    "goal_state": np.asarray(states[goal_idx], dtype=np.float32),
                    "goal_frame": np.asarray(frames[goal_idx], dtype=np.uint8),
                    "init_block_disp": block_disp,
                }
            )
            if len(goals) >= num_episodes:
                break
    return goals


def set_env_state_from_vec(env, state: np.ndarray, seed: int | None = None):
    """Reset gym_pusht to an exact agent/block pose; returns the reset observation.

    Uses the env's own reset_to_state path: poking pymunk bodies + space.step(0) leaves the
    rendered shapes stale (frames kept showing the random reset scene).
    """
    angle = float(np.arctan2(state[5], state[4]))
    # gym_pusht sets position then angle, and pymunk rotates about the CoM (off the body
    # origin), so pre-shift the position by R(angle)c - c to land on the requested pose.
    if not hasattr(env.unwrapped, "block"):
        env.reset(seed=seed)  # block body only exists after the first reset
    c = np.asarray(env.unwrapped.block.center_of_gravity, dtype=np.float64)
    rot_c = np.array([c[0] * np.cos(angle) - c[1] * np.sin(angle), c[0] * np.sin(angle) + c[1] * np.cos(angle)])
    block_pos = np.asarray(state[2:4], dtype=np.float64) + rot_c - c
    obs, _ = env.reset(seed=seed, options={"reset_to_state": [float(state[0]), float(state[1]), *block_pos, angle]})
    return obs


@torch.no_grad()
def evaluate_planner(
    ckpt_path: str,
    val_path: str,
    out_dir: Path,
    num_episodes: int = 10,
    max_macro_steps: int = 25,
    delta_steps: int = 12,
    save_gifs: int = 3,
    success_px: float = 25.0,
    success_deg: float = 20.0,
    method: str | None = None,
) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    if method is not None:
        cfg.setdefault("planner", {})["method"] = method

    model = PushTJEPA(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    planner = LatentPlanner(model, cfg, device)

    ecfg = cfg["env"]
    img_size = int(ecfg.get("img_size", 96))
    frame_skip = int(ecfg.get("frame_skip", 5))
    action_low = float(ecfg.get("action_low", 0.0))
    action_high = float(ecfg.get("action_high", 512.0))
    action_exec = int(cfg.get("planner", {}).get("action_exec", 2))
    ctx_len = 2

    goals = load_val_goal_episodes(val_path, num_episodes=num_episodes, delta_steps=delta_steps)
    if not goals:
        raise RuntimeError(f"Could not find non-trivial goal pairs in {val_path}")

    env = make_pusht_env(
        env_id=ecfg.get("env_id", "gym_pusht/PushT-v0"),
        obs_type="pixels_agent_pos",
        max_episode_steps=max_macro_steps * frame_skip + 10,
        img_size=img_size,
    )

    results = []
    try:
        for i, g in enumerate(tqdm(goals, desc="Evaluating MPC")):
            obs = set_env_state_from_vec(env, g["start_state"], seed=10_000 + i)
            cur_frame = get_frame(env, obs, img_size=img_size)
            cur_state = extract_state_vector(env, None)
            goal_frame = g["goal_frame"]
            goal_state = g["goal_state"]

            z_goal = model.encoder(preprocess_obs_np(goal_frame).unsqueeze(0).to(device))
            z_hist = [model.encoder(preprocess_obs_np(cur_frame).unsqueeze(0).to(device))]
            a_hist: list[torch.Tensor] = []

            gif_frames = []
            if i < save_gifs:
                gif_frames.append(make_comparison_frame(cur_frame, goal_frame, f"ep {i} step 0 | goal"))

            best_dist = float(np.linalg.norm(cur_state[2:4] - goal_state[2:4]))
            best_ang = 180.0
            final_dist = best_dist
            final_ang = 180.0

            steps_taken = 0
            while steps_taken < max_macro_steps:
                z_ctx = torch.stack(z_hist[-ctx_len:], dim=1)  # (1, C, D)
                n_act = z_ctx.shape[1] - 1
                if n_act > 0:
                    a_ctx = torch.stack(a_hist[-n_act:], dim=1)
                else:
                    a_ctx = torch.empty(1, 0, 2, device=device)

                agent_norm = torch.from_numpy(
                    normalize_action(get_agent_pos(env), low=action_low, high=action_high)
                ).to(device)

                plan_norm, pred_cost = planner.plan(z_ctx, a_ctx, z_goal, agent_norm)

                for j in range(min(action_exec, max_macro_steps - steps_taken)):
                    act_norm_np = plan_norm[j].cpu().numpy()
                    act_px = denormalize_action(act_norm_np, low=action_low, high=action_high)
                    cur_frame, cur_state, _, _, terminated, truncated, _ = step_with_frame_skip(
                        env, act_px, frame_skip=frame_skip, img_size=img_size
                    )
                    steps_taken += 1

                    z_cur = model.encoder(preprocess_obs_np(cur_frame).unsqueeze(0).to(device))
                    z_hist.append(z_cur)
                    a_hist.append(plan_norm[j : j + 1])

                    final_dist = float(np.linalg.norm(cur_state[2:4] - goal_state[2:4]))
                    true_ang = np.arctan2(goal_state[5], goal_state[4])
                    cur_ang = np.arctan2(cur_state[5], cur_state[4])
                    final_ang = float(
                        np.degrees(abs(np.arctan2(np.sin(cur_ang - true_ang), np.cos(cur_ang - true_ang))))
                    )
                    best_dist = min(best_dist, final_dist)
                    best_ang = min(best_ang, final_ang)

                    if i < save_gifs:
                        gif_frames.append(
                            make_comparison_frame(
                                cur_frame,
                                goal_frame,
                                f"s{steps_taken} d={final_dist:.0f}px a={final_ang:.0f} c={pred_cost:.2f}",
                            )
                        )
                    if terminated or truncated:
                        break

            success = (best_dist <= success_px) and (final_ang <= success_deg)
            results.append(
                {
                    "ep": i,
                    "init_disp_px": float(g["init_block_disp"]),
                    "final_dist_px": final_dist,
                    "best_dist_px": best_dist,
                    "final_ang_deg": final_ang,
                    "dist_reduction_ratio": 1.0 - (final_dist / (g["init_block_disp"] + 1e-6)),
                    "success": bool(success),
                }
            )
            if i < save_gifs and gif_frames:
                imageio.mimsave(out_dir / f"eval_ep{i:02d}.gif", gif_frames, fps=4, loop=0)
    finally:
        env.close()

    summary = {
        "num_episodes": len(results),
        "success_rate": float(np.mean([r["success"] for r in results])),
        "mean_init_disp_px": float(np.mean([r["init_disp_px"] for r in results])),
        "mean_final_dist_px": float(np.mean([r["final_dist_px"] for r in results])),
        "mean_best_dist_px": float(np.mean([r["best_dist_px"] for r in results])),
        "mean_final_ang_deg": float(np.mean([r["final_ang_deg"] for r in results])),
        "mean_dist_reduction": float(np.mean([r["dist_reduction_ratio"] for r in results])),
        "episodes": results,
    }
    with open(out_dir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Eval ({planner.method}, n={len(results)}): "
        f"success={summary['success_rate']*100:.1f}% | "
        f"dist {summary['mean_init_disp_px']:.1f}px -> {summary['mean_final_dist_px']:.1f}px "
        f"(best {summary['mean_best_dist_px']:.1f}px, reduction {summary['mean_dist_reduction']*100:.1f}%) | "
        f"ang={summary['mean_final_ang_deg']:.1f}°"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PushT JEPA MPC planner.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--val-path", type=str, default="data/pusht_val.h5")
    parser.add_argument("--out-dir", type=str, default="runs/lewm_pusht/eval")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--max-macro-steps", type=int, default=25)
    parser.add_argument("--delta-steps", type=int, default=12)
    parser.add_argument("--save-gifs", type=int, default=3)
    parser.add_argument("--method", type=str, default=None, choices=["cem", "mppi"])
    args = parser.parse_args()

    evaluate_planner(
        ckpt_path=args.ckpt,
        val_path=args.val_path,
        out_dir=Path(args.out_dir),
        num_episodes=args.num_episodes,
        max_macro_steps=args.max_macro_steps,
        delta_steps=args.delta_steps,
        save_gifs=args.save_gifs,
        method=args.method,
    )


if __name__ == "__main__":
    main()
