"""Multiprocessing PushT data collector producing compact chunked HDF5 datasets.

Generates diverse off-policy trajectories suitable for JEPA world-model learning:
  - Smooth random walks (global workspace exploration)
  - Contact-rich pushes aimed near/through the T-block (teaches rigid-body physics)
  - Occasional larger jumps (teaches agent movement across empty space)

With --targeted, episodes are instead built from pushes through random points on the T's
outline (plus some sloppy/missed pushes), and the train split is cut into clips that are
bucketed by T motion (static / translation / rotation / both) and kept to a target mix.

With --lewm-actions, actions are stored in LeWM's format: per env step, a relative move
a in [-1, 1]^2 with target = agent_pos + 100 * a (swm/PushT-v1, relative=True), and each
stored step holds the frame_skip moves that lead to the next frame, flattened to 2*frame_skip.
The policy's waypoint for a step is reached through frame_skip evenly spaced sub-targets.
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


AGENT_RADIUS = 15.0  # gym_pusht agent circle radius
WANDER_EP_PROB = 0.05  # targeted mode: share of plain random-walk episodes, the main source of no-contact clips
LEWM_ACTION_SCALE = 100.0  # swm PushT: target = agent.position + action * action_scale


def _sample_edge_point(env: Any, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Uniform random point on the T's outer outline (world px) and its outward unit normal."""
    body = env.unwrapped.block
    shapes = env.unwrapped._block_shapes
    edges = []
    for sh in shapes:
        vs = [np.array(body.local_to_world(v), dtype=np.float64) for v in sh.get_vertices()]
        c = np.mean(vs, axis=0)
        edges += [(a, b, c) for a, b in zip(vs, vs[1:] + vs[:1])]
    lengths = np.array([np.linalg.norm(b - a) for a, b, _ in edges])
    for _ in range(100):
        a, b, c = edges[rng.choice(len(edges), p=lengths / lengths.sum())]
        p = a + rng.uniform() * (b - a)
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])
        if np.dot(n, p - c) < 0:
            n = -n
        # Reject points on the bar/stem junction: just outside them lies inside the other box
        if all(sh.point_query(tuple(p + 2.0 * n)).distance > 0 for sh in shapes):
            return p.astype(np.float32), n.astype(np.float32)
    raise RuntimeError("could not sample a point on the T outline")


def _plan_push(
    env: Any, rng: np.random.Generator, agent_pos: np.ndarray, sloppy_prob: float,
    low: float, high: float,
) -> list[np.ndarray]:
    """Macro-step targets for one push: approach a standoff point, then drive through the T."""
    p, n = _sample_edge_point(env, rng)
    tangent = np.array([-n[1], n[0]], dtype=np.float32)
    if rng.random() < sloppy_prob:
        if rng.random() < 0.5:
            # Deliberately wrong: aim beside the T so the push grazes or misses it
            p = p + n * rng.uniform(20.0, 45.0) + tangent * rng.uniform(-40.0, 40.0)
        else:
            # Sloppy wander: a few random-walk targets instead of a push
            targets, prev_dir, pos = [], np.zeros(2, dtype=np.float32), agent_pos
            for _ in range(int(rng.integers(2, 5))):
                pos, prev_dir = _sample_action(rng, "smooth_random", pos, p, prev_dir, low, high)
                targets.append(pos)
            return targets
    p = p + tangent * rng.normal(0.0, 4.0)
    ang = rng.normal(0.0, 0.3)  # push direction jitter around the inward normal
    c, s_ = np.cos(ang), np.sin(ang)
    push_dir = -np.array([c * n[0] - s_ * n[1], s_ * n[0] + c * n[1]], dtype=np.float32)
    standoff = p - push_dir * (AGENT_RADIUS + rng.uniform(25.0, 50.0))

    targets = []
    dist = float(np.linalg.norm(standoff - agent_pos))
    n_approach = min(6, int(np.ceil(dist / 70.0)))
    for k in range(1, n_approach + 1):
        targets.append(agent_pos + (standoff - agent_pos) * k / n_approach)
    depth = rng.uniform(30.0, 90.0)
    n_push = int(rng.integers(2, 4))
    for k in range(1, n_push + 1):
        targets.append(p + push_dir * depth * k / n_push)
    return [np.clip(t, low + 10.0, high - 10.0).astype(np.float32) for t in targets]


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
        targeted,
        sloppy_prob,
        lewm_actions,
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
        plan: list[np.ndarray] = []
        prev_wp = get_agent_pos(env).astype(np.float32)
        wander = targeted and rng.random() < WANDER_EP_PROB
        for _ in range(max_macro_steps):
            agent_pos = get_agent_pos(env)
            bx, by, _ = get_block_pose(env)
            block_xy = np.array([bx, by], dtype=np.float32)

            if wander:
                act, prev_dir = _sample_action(
                    rng, "smooth_random", agent_pos, block_xy, prev_dir, low=action_low, high=action_high
                )
            elif targeted:
                if not plan:
                    plan = _plan_push(env, rng, agent_pos, sloppy_prob, action_low, action_high)
                act = plan.pop(0)
            else:
                if base_mode == "mixed":
                    p = rng.random()
                    mode = "contact" if p < 0.55 else ("smooth_random" if p < 0.85 else "jump")
                else:
                    mode = "jump" if rng.random() < 0.08 else base_mode

                act, prev_dir = _sample_action(
                    rng, mode, agent_pos, block_xy, prev_dir, low=action_low, high=action_high
                )
            if lewm_actions:
                rel, cov, terminated, truncated = [], 0.0, False, False
                for j in range(frame_skip):
                    pos = get_agent_pos(env)
                    sub = prev_wp + (j + 1) / frame_skip * (act - prev_wp)
                    a = np.clip((sub - pos) / LEWM_ACTION_SCALE, -1.0, 1.0)
                    obs, _, terminated, truncated, info = env.step(pos + a * LEWM_ACTION_SCALE)
                    rel.append(a)
                    cov = max(cov, float(info.get("coverage", 0.0)))
                    if terminated or truncated:
                        break
                if len(rel) < frame_skip:  # episode ended mid-step: drop the partial step
                    break
                prev_wp = np.asarray(act, dtype=np.float32)
                frame, state = get_frame(env, obs, img_size=img_size), extract_state_vector(env, obs)
                stored = np.concatenate(rel)
            else:
                frame, state, _, cov, terminated, truncated, _ = step_with_frame_skip(
                    env, act, frame_skip=frame_skip, img_size=img_size
                )
                stored = normalize_action(act, low=action_low, high=action_high)
            frames.append(frame)
            states.append(state)
            actions.append(stored)
            coverages.append(cov)
            if terminated or truncated:
                break

        return {
            "frames": np.stack(frames, axis=0),                        # (T+1, H, W, 3) uint8
            "states": np.stack(states, axis=0),                        # (T+1, 6) float32
            "actions": np.stack(actions, axis=0).astype(np.float32),   # (T, 2) or (T, 2*frame_skip) in [-1, 1]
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
    targeted: bool = False,
    sloppy_prob: float = 0.15,
    lewm_actions: bool = False,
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
            targeted,
            sloppy_prob,
            lewm_actions,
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
        hf.attrs["action_format"] = "lewm_relative" if lewm_actions else "absolute"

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


BUCKETS = ("static", "translation", "rotation", "both")


def clip_motion(states: np.ndarray) -> tuple[float, float]:
    """Total T translation (env px) and rotation (deg) summed over a clip's transitions."""
    trans = float(np.linalg.norm(np.diff(states[:, 2:4], axis=0), axis=-1).sum())
    ang = np.arctan2(states[:, 5], states[:, 4])
    dang = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
    return trans, float(np.degrees(np.abs(dang)).sum())


def assign_bucket(trans: float, rot: float, t_small: float, r_small: float) -> int:
    """Bucket index into BUCKETS, or -1 for a 'minor' clip (moved, but both below the small thresholds)."""
    if trans < 2.0 and rot < 1.0:  # the T did not move: physical, not percentile-based
        return 0
    small_t, small_r = trans < t_small, rot < r_small
    if small_t and small_r:
        return -1
    if small_r:
        return 1
    if small_t:
        return 2
    return 3


def _split_clips(ep: dict[str, np.ndarray], clip_len: int) -> list[dict[str, np.ndarray]]:
    """Non-overlapping-transition clips of clip_len frames (consecutive clips share one boundary frame)."""
    n_frames = ep["frames"].shape[0]
    out = []
    for s in range(0, n_frames - clip_len + 1, clip_len - 1):
        e = s + clip_len
        out.append({
            "frames": ep["frames"][s:e], "states": ep["states"][s:e],
            "actions": ep["actions"][s : e - 1], "coverages": ep["coverages"][s : e - 1],
        })
    return out


def collect_bucketed_clips(
    out_path: Path,
    num_clips: int,
    mix: tuple[float, ...],
    clip_len: int,
    pilot_episodes: int,
    max_episodes: int,
    seed_offset: int,
    env_id: str,
    img_size: int,
    frame_skip: int,
    max_macro_steps: int,
    sloppy_prob: float,
    workers: int,
    compression: str | None = "lzf",
    percentile: float = 33.3,
    lewm_actions: bool = False,
) -> None:
    """Collect targeted episodes, cut them into clips, and keep clips until each motion bucket hits its quota.

    Small-motion thresholds come from percentiles of a pilot batch and are then frozen.
    """
    assert len(mix) == len(BUCKETS) and abs(sum(mix) - 1.0) < 1e-6, "mix needs one share per bucket, summing to 1"
    quota = [int(round(m * num_clips)) for m in mix]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def tasks(start: int, stop: int):
        return [
            (seed_offset + i, env_id, img_size, frame_skip, max_macro_steps, 0.0, 512.0, 0.0, True, sloppy_prob, lewm_actions)
            for i in range(start, stop)
        ]

    def run(task_list):
        if workers <= 1:
            yield from map(_collect_episode, task_list)
        else:
            with Pool(processes=workers) as pool:
                yield from pool.imap_unordered(_collect_episode, task_list, chunksize=4)

    # Pilot: fix the percentile thresholds on clips that moved
    pilot = [c for ep in tqdm(run(tasks(0, pilot_episodes)), total=pilot_episodes, desc="Pilot")
             for c in _split_clips(ep, clip_len)]
    motion = np.array([clip_motion(c["states"]) for c in pilot])
    moving = motion[~((motion[:, 0] < 2.0) & (motion[:, 1] < 1.0))]
    t_small, r_small = np.percentile(moving[:, 0], percentile), np.percentile(moving[:, 1], percentile)
    pilot_buckets = np.array([assign_bucket(t, r, t_small, r_small) for t, r in motion])
    rates = [float((pilot_buckets == b).mean()) for b in range(len(BUCKETS))]
    print(f"thresholds: small translation < {t_small:.1f} px, small rotation < {r_small:.1f} deg per {clip_len}-frame clip")
    print("pilot clip rates: " + ", ".join(f"{n} {r:.1%}" for n, r in zip(BUCKETS, rates))
          + f", minor {float((pilot_buckets == -1).mean()):.1%}")
    clips_per_ep = len(pilot) / pilot_episodes
    seen = [(q, r) for q, r in zip(quota, rates) if r > 0]  # a bucket unseen in the pilot can't be estimated
    need = max(q / (r * clips_per_ep) for q, r in seen) if seen else float("nan")
    print(f"estimated episodes needed: {need:.0f} (cap {max_episodes})"
          + ("" if len(seen) == len(rates) else "; some buckets unseen in pilot, estimate is a lower bound"))

    counts = [0] * len(BUCKETS)
    n_minor = 0
    with h5py.File(out_path, "w") as hf:
        hf.attrs.update({
            "env_id": env_id, "img_size": img_size, "frame_skip": frame_skip, "action_low": 0.0,
            "action_high": 512.0, "clip_len": clip_len, "targeted": True, "sloppy_prob": sloppy_prob,
            "buckets": ",".join(BUCKETS), "mix": np.asarray(mix), "t_small_px": t_small, "r_small_deg": r_small,
            "action_format": "lewm_relative" if lewm_actions else "absolute",
        })

        def offer(clip) -> None:
            nonlocal n_minor
            t, r = clip_motion(clip["states"])
            b = assign_bucket(t, r, t_small, r_small)
            if b < 0:
                n_minor += 1
                return
            if counts[b] >= quota[b]:
                return
            grp = hf.create_group(f"ep_{sum(counts):06d}")
            grp.create_dataset("frames", data=clip["frames"], dtype=np.uint8,
                               chunks=(clip_len, img_size, img_size, 3), compression=compression)
            grp.create_dataset("states", data=clip["states"], dtype=np.float32)
            grp.create_dataset("actions", data=clip["actions"], dtype=np.float32)
            grp.create_dataset("coverages", data=clip["coverages"], dtype=np.float32)
            grp.attrs.update({"bucket": BUCKETS[b], "block_trans_px": t, "block_rot_deg": r})
            counts[b] += 1

        for c in pilot:
            offer(c)
        del pilot
        used = pilot_episodes
        with tqdm(total=num_clips, initial=sum(counts), desc=f"Clips {out_path.name}") as bar:
            while counts != quota and used < max_episodes:
                batch = min(500, max_episodes - used)
                for ep in run(tasks(used, used + batch)):
                    before = sum(counts)
                    for c in _split_clips(ep, clip_len):
                        offer(c)
                    bar.update(sum(counts) - before)
                used += batch
                bar.set_postfix({n: f"{c}/{q}" for n, c, q in zip(BUCKETS, counts, quota)})

        hf.attrs.update({"num_episodes": sum(counts), "source_episodes": used,
                         "bucket_counts": np.asarray(counts), "total_frames": sum(counts) * clip_len})

    size_mb = out_path.stat().st_size / (1024 * 1024)
    total = max(1, sum(counts))
    print(f"Saved {out_path}: {sum(counts)} clips from {used} episodes, {size_mb:.1f} MB | mix "
          + ", ".join(f"{n} {c / total:.1%} ({c})" for n, c in zip(BUCKETS, counts)) + f" | minor dropped {n_minor}")
    if counts != quota:
        print("WARNING: episode cap reached before every bucket filled; mix above is the achieved one. "
              "Raise --max-train-episodes or lower --train-clips.")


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
    parser.add_argument("--targeted", action="store_true",
                        help="pushes through random T-edge points; train split becomes motion-bucketed clips")
    parser.add_argument("--sloppy-prob", type=float, default=0.15, help="share of pushes that miss/graze or wander")
    parser.add_argument("--train-clips", type=int, default=30000)
    parser.add_argument("--clip-len", type=int, default=8, help="frames per clip; must be >= data.seq_len")
    parser.add_argument("--mix", type=str, default="0.1,0.3,0.3,0.3", help="static,translation,rotation,both")
    parser.add_argument("--pilot-episodes", type=int, default=300)
    parser.add_argument("--max-train-episodes", type=int, default=40000)
    parser.add_argument("--lewm-actions", action="store_true",
                        help="store LeWM-format actions: frame_skip relative moves per step (2*frame_skip dims)")
    args = parser.parse_args()

    comp = None if args.compression == "none" else args.compression
    if args.targeted:
        collect_bucketed_clips(
            out_path=Path(args.train_path),
            num_clips=args.train_clips,
            mix=tuple(float(x) for x in args.mix.split(",")),
            clip_len=args.clip_len,
            pilot_episodes=args.pilot_episodes,
            max_episodes=args.max_train_episodes,
            seed_offset=args.seed * 100_000,
            env_id=args.env_id,
            img_size=args.img_size,
            frame_skip=args.frame_skip,
            max_macro_steps=args.max_macro_steps,
            sloppy_prob=args.sloppy_prob,
            workers=args.workers,
            compression=comp,
            lewm_actions=args.lewm_actions,
        )
    else:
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
            lewm_actions=args.lewm_actions,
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
        targeted=args.targeted,
        sloppy_prob=args.sloppy_prob,
        lewm_actions=args.lewm_actions,
    )


if __name__ == "__main__":
    main()
