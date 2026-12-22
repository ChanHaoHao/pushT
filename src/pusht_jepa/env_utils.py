"""Environment utilities for headless PushT with frame skipping and image resizing."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image


def configure_headless() -> None:
    """Ensure pygame/SDL renders offscreen without requiring a display."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def make_pusht_env(
    env_id: str = "gym_pusht/PushT-v0",
    obs_type: str = "pixels_agent_pos",
    max_episode_steps: int = 300,
    seed: int | None = None,
    img_size: int = 96,
):
    """Create a headless PushT gymnasium environment rendering pixel observations at img_size."""
    configure_headless()
    import gymnasium as gym
    import gym_pusht  # noqa: F401  (registers PushT environments)

    env = gym.make(
        env_id,
        obs_type=obs_type,
        render_mode="rgb_array",
        max_episode_steps=max_episode_steps,
        # Render natively at img_size; gym_pusht defaults to 96 and resizing after would upsample.
        observation_width=img_size,
        observation_height=img_size,
    )
    if seed is not None:
        env.reset(seed=seed)
    return env


def resize_frame(frame: np.ndarray, img_size: int = 96) -> np.ndarray:
    """Resize RGB uint8 HxWx3 frame to (img_size, img_size, 3) uint8."""
    if frame.shape[0] == img_size and frame.shape[1] == img_size:
        return frame.astype(np.uint8, copy=False)
    pil = Image.fromarray(frame)
    pil = pil.resize((img_size, img_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def extract_state_vector(env: Any, obs: Any) -> np.ndarray:
    """Extract low-dim ground-truth state [agent_x, agent_y, block_x, block_y, cos_a, sin_a].

    Used strictly for evaluation and linear-probe diagnostics (never fed to the JEPA encoder).
    """
    unwrapped = env.unwrapped
    agent_pos = np.asarray(unwrapped.agent.position, dtype=np.float32)
    block_pos = np.asarray(unwrapped.block.position, dtype=np.float32)
    angle = float(unwrapped.block.angle)
    return np.array(
        [
            agent_pos[0],
            agent_pos[1],
            block_pos[0],
            block_pos[1],
            np.cos(angle),
            np.sin(angle),
        ],
        dtype=np.float32,
    )


def get_block_pose(env: Any) -> tuple[float, float, float]:
    unwrapped = env.unwrapped
    return (
        float(unwrapped.block.position[0]),
        float(unwrapped.block.position[1]),
        float(unwrapped.block.angle),
    )


def get_agent_pos(env: Any) -> np.ndarray:
    return np.asarray(env.unwrapped.agent.position, dtype=np.float32).copy()


def normalize_action(action: np.ndarray, low: float = 0.0, high: float = 512.0) -> np.ndarray:
    """Map PushT pixel-coordinate action [low, high] -> [-1, 1]."""
    return (2.0 * (action - low) / (high - low) - 1.0).astype(np.float32)


def denormalize_action(action_norm: np.ndarray, low: float = 0.0, high: float = 512.0) -> np.ndarray:
    """Map normalized action [-1, 1] -> PushT pixel-coordinate action [low, high]."""
    clipped = np.clip(action_norm, -1.0, 1.0)
    return (0.5 * (clipped + 1.0) * (high - low) + low).astype(np.float32)


def get_frame(env: Any, obs: Any, img_size: int = 96) -> np.ndarray:
    """Get resized uint8 RGB observation from env/obs."""
    if isinstance(obs, dict) and "pixels" in obs:
        raw = obs["pixels"]
    elif isinstance(obs, np.ndarray) and obs.ndim == 3:
        raw = obs
    else:
        raw = env.render()
    return resize_frame(raw, img_size=img_size)


def step_with_frame_skip(
    env: Any,
    action: np.ndarray,
    frame_skip: int = 5,
    img_size: int = 96,
):
    """Execute one macro-step by repeating an action `frame_skip` times."""
    total_reward = 0.0
    max_coverage = 0.0
    terminated = False
    truncated = False
    obs = None
    info: dict[str, Any] = {}
    for _ in range(frame_skip):
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if "coverage" in info:
            max_coverage = max(max_coverage, float(info["coverage"]))
        else:
            max_coverage = max(max_coverage, float(reward))
        if terminated or truncated:
            break
    frame = get_frame(env, obs, img_size=img_size)
    state = extract_state_vector(env, obs)
    return frame, state, total_reward, max_coverage, terminated, truncated, info
