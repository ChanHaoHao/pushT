"""Multiprocessing PushT data collector producing compact chunked HDF5 datasets.

Generates diverse off-policy trajectories suitable for JEPA world-model learning:
  - Smooth random walks (global workspace exploration)
  - Contact-rich pushes aimed near/through the T-block (teaches rigid-body physics)
  - Occasional larger jumps (teaches agent movement across empty space)
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from tqdm import tqdm

from pusht_jepa.env_utils import (
    configure_headless,
    extract_state_vector,
    get_agent_pos,
    get_block_pose,
    get_frame,
    make_pusht_env,
    normalize_action,
    step_with_frame_skip,
)


def _sample_action(
    rng: np.random.Generator,
    mode: str,
    agent_pos: np.ndarray,
    block_xy: np.ndarray,
    prev_dir: np.ndarray,
    low: float = 0.0,
    high: float = 512.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a single macro-step target position in [low, high]."""
    if mode == "contact":
        # Push toward / past the T-block with jitter so we collect rich sliding & rotation.
        vec = block_xy - agent_pos
        dist = float(np.linalg.norm(vec))
        if dist > 60.0:
            direction = vec / (dist + 1e-6)
            # Small angular noise
            angle = np.arctan2(direction[1], direction[0]) + rng.normal(0.0, 0.35)
            step = rng.uniform(35.0, 100.0)
        else:
            # Close to the block: pick a sweeping push direction through it
            if rng.random() < 0.65 and np.linalg.norm(prev_dir) > 1e-3:
                angle = np.arctan2(prev_dir[1], prev_dir[0]) + rng.normal(0.0, 0.4)
            else:
                angle = np.arctan2(vec[1], vec[0]) + rng.normal(0.0, 0.9)
            step = rng.uniform(30.0, 95.0)
        direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
        target = agent_pos + direction * step
    elif mode == "smooth_random":
        # Correlated random walk across the workspace
        if np.linalg.norm(prev_dir) < 1e-3 or rng.random() < 0.25:
            angle = rng.uniform(-np.pi, np.pi)
        else:
            angle = np.arctan2(prev_dir[1], prev_dir[0]) + rng.normal(0.0, 0.7)
        direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
        step = rng.uniform(25.0, 120.0)
        target = agent_pos + direction * step
    else:  # "teleport_mix": occasional long-range point-to-point motion
        target = rng.uniform(low + 25.0, high - 25.0, size=2).astype(np.float32)
        vec = target - agent_pos
        direction = vec / (np.linalg.norm(vec) + 1e-6)

    target = np.clip(target, low + 10.0, high - 10.0).astype(np.float32)
    return target, direction


def _collect_episode(args: tuple[Any, ...]) -> dict[str, np.ndarray]:
    (
        ep_seed,
        env_id,
        img_size,
        frame_skip,
        max_macro_steps,
        action_low,
        action_high,
        contact_prob,
    ) = args

    configure_headless()
    rng = np.random.default_rng(ep_seed)
    env = make_pusht_env(
        env_id=env_id,
        obs_type="pixels_agent_pos",
        max_episode_steps=max_macro_steps * frame_skip,
        seed=int(ep_seed),
        img_size=img_size,
    )

    try:
        obs, _ = env.reset(seed=int(ep_seed))
        # Choose an episode exploration regime for trajectory diversity
        r = rng.random()
        if r < contact_prob:
            base_mode = "contact"
        elif r < contact_prob + 0.30:
            base_mode = "smooth_random"
        else:
            base_mode = "mixed"

        frames = [get_frame(env, obs, img_size=img_size)]
        states = [extract_state_vector(env, obs)]
        actions = []
        coverages = []

        prev_dir = np.zeros(2, dtype=np.float32)
        for _ in range(max_macro_steps):
            agent_pos = get_agent_pos(env)
            bx, by, _ = get_block_pose(env)
            block_xy = np.array([bx, by], dtype=np.float32)

            if base_mode == "mixed":
                p = rng.random()
                mode = "contact" if p < 0.55 else ("smooth_random" if p < 0.85 else "jump")
            else:
                mode = "jump" if rng.random() < 0.08 else base_mode

            act, prev_dir = _sample_action(
                rng, mode, agent_pos, block_xy, prev_dir, low=action_low, high=action_high
            )
            frame, state, _, cov, terminated, truncated, _ = step_with_frame_skip(
                env, act, frame_skip=frame_skip, img_size=img_size
            )
            frames.append(frame)
            states.append(state)
            actions.append(normalize_action(act, low=action_low, high=action_high))
            coverages.append(cov)
            if terminated or truncated:
                break

        return {
            "frames": np.stack(frames, axis=0),                        # (T+1, H, W, 3) uint8
            "states": np.stack(states, axis=0),                        # (T+1, 6) float32
            "actions": np.stack(actions, axis=0).astype(np.float32),   # (T, 2) float32 in [-1, 1]
            "coverages": np.asarray(coverages, dtype=np.float32),      # (T,) float32
        }
    finally:
        env.close()


def collect_split(
    out_path: Path,
    num_episodes: int,
    seed_offset: int,
    env_id: str,
    img_size: int,
    frame_skip: int,
    max_macro_steps: int,
    action_low: float,
    action_high: float,
    contact_prob: float,
    workers: int,
    compression: str | None = "lzf",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            seed_offset + i,
            env_id,
            img_size,
            frame_skip,
            max_macro_steps,
            action_low,
            action_high,
            contact_prob,
        )
        for i in range(num_episodes)
    ]

    total_frames = 0
    total_block_motion = 0.0
    moved_transitions = 0
    total_transitions = 0

    with h5py.File(out_path, "w") as hf:
        hf.attrs["env_id"] = env_id
        hf.attrs["img_size"] = img_size
        hf.attrs["frame_skip"] = frame_skip
        hf.attrs["action_low"] = action_low
        hf.attrs["action_high"] = action_high
        hf.attrs["num_episodes"] = num_episodes

        def _write_ep(idx: int, ep: dict[str, np.ndarray]) -> None:
            nonlocal total_frames, total_block_motion, moved_transitions, total_transitions
            grp = hf.create_group(f"ep_{idx:05d}")
            # Chunk per 8 frames along time axis for fast random window reads
            chunk_t = min(8, ep["frames"].shape[0])
            grp.create_dataset(
                "frames",
                data=ep["frames"],
                dtype=np.uint8,
                chunks=(chunk_t, img_size, img_size, 3),
                compression=compression,
            )
            grp.create_dataset("states", data=ep["states"], dtype=np.float32)
            grp.create_dataset("actions", data=ep["actions"], dtype=np.float32)
            grp.create_dataset("coverages", data=ep["coverages"], dtype=np.float32)

            total_frames += ep["frames"].shape[0]
            block_deltas = np.linalg.norm(
                ep["states"][1:, 2:4] - ep["states"][:-1, 2:4], axis=-1
            )
            total_block_motion += float(block_deltas.sum())
            moved_transitions += int((block_deltas > 1.0).sum())
            total_transitions += int(block_deltas.shape[0])

        if workers <= 1:
            for idx, t in enumerate(tqdm(tasks, desc=f"Collecting {out_path.name}")):
                _write_ep(idx, _collect_episode(t))
        else:
            with Pool(processes=workers) as pool:
                for idx, ep in enumerate(
                    tqdm(
                        pool.imap_unordered(_collect_episode, tasks, chunksize=4),
                        total=num_episodes,
                        desc=f"Collecting {out_path.name}",
                    )
                ):
                    _write_ep(idx, ep)

        hf.attrs["total_frames"] = total_frames

    size_mb = out_path.stat().st_size / (1024 * 1024)
    move_pct = 100.0 * moved_transitions / max(1, total_transitions)
    mean_motion = total_block_motion / max(1, total_transitions)
    print(
        f"Saved {out_path}: {num_episodes} eps, {total_frames} frames, "
        f"{size_mb:.1f} MB | block moved >1px on {move_pct:.1f}% steps (mean {mean_motion:.2f} px/step)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect compact PushT HDF5 datasets.")
    parser.add_argument("--train-episodes", type=int, default=600)
    parser.add_argument("--val-episodes", type=int, default=80)
    parser.add_argument("--train-path", type=str, default="data/pusht_train.h5")
    parser.add_argument("--val-path", type=str, default="data/pusht_val.h5")
    parser.add_argument("--env-id", type=str, default="gym_pusht/PushT-v0")
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument("--frame-skip", type=int, default=5)
    parser.add_argument("--max-macro-steps", type=int, default=40)
    parser.add_argument("--contact-prob", type=float, default=0.55)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compression", type=str, default="lzf", choices=["lzf", "gzip", "none"])
    args = parser.parse_args()

    comp = None if args.compression == "none" else args.compression
    collect_split(
        out_path=Path(args.train_path),
        num_episodes=args.train_episodes,
        seed_offset=args.seed * 100_000,
        env_id=args.env_id,
        img_size=args.img_size,
        frame_skip=args.frame_skip,
        max_macro_steps=args.max_macro_steps,
        action_low=0.0,
        action_high=512.0,
        contact_prob=args.contact_prob,
        workers=args.workers,
        compression=comp,
    )
    collect_split(
        out_path=Path(args.val_path),
        num_episodes=args.val_episodes,
        seed_offset=args.seed * 100_000 + 50_000,
        env_id=args.env_id,
        img_size=args.img_size,
        frame_skip=args.frame_skip,
        max_macro_steps=args.max_macro_steps,
        action_low=0.0,
        action_high=512.0,
        contact_prob=args.contact_prob,
        workers=args.workers,
        compression=comp,
    )


if __name__ == "__main__":
    main()
