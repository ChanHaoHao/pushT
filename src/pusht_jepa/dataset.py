"""Memory-efficient lazy HDF5 sequence dataset for PushT JEPA training."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

# Standard ImageNet stats work well even when training ViT-Tiny from scratch
IMG_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def preprocess_obs_tensor(frames_uint8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 tensor (..., H, W, 3) -> normalized float32 (..., 3, H, W)."""
    x = frames_uint8.permute(*range(frames_uint8.ndim - 3), -1, -3, -2).to(torch.float32) / 255.0
    return (x - IMG_MEAN.to(x.device)) / IMG_STD.to(x.device)


def preprocess_obs_np(frame_uint8: np.ndarray) -> torch.Tensor:
    """Convert single uint8 (H, W, 3) frame -> normalized float32 (3, H, W)."""
    x = torch.from_numpy(np.array(frame_uint8, copy=True)).permute(2, 0, 1).to(torch.float32) / 255.0
    return (x - IMG_MEAN) / IMG_STD


class PushTSequenceDataset(Dataset):
    """Lazily reads fixed-length `(seq_len)` observation/action windows from HDF5.

    Opens one HDF5 handle per worker process so RAM usage stays tiny even on large datasets.
    """

    def __init__(self, h5_path: str | Path, seq_len: int = 8, stride: int = 1, raw_uint8: bool = False):
        super().__init__()
        self.raw_uint8 = raw_uint8  # return frames as uint8 (T, H, W, 3); caller normalises on GPU
        self.h5_path = str(h5_path)
        self.seq_len = int(seq_len)
        self.stride = int(stride)
        self._hf: h5py.File | None = None

        self.indices: list[tuple[str, int]] = []
        self.img_size = 96
        self.frame_skip = 5
        with h5py.File(self.h5_path, "r") as hf:
            self.img_size = int(hf.attrs.get("img_size", 96))
            self.frame_skip = int(hf.attrs.get("frame_skip", 5))
            ep_names = sorted(k for k in hf.keys() if k.startswith("ep_"))
            for ep_name in ep_names:
                num_frames = hf[ep_name]["frames"].shape[0]
                max_start = num_frames - self.seq_len
                for s in range(0, max_start + 1, self.stride):
                    self.indices.append((ep_name, s))

        if not self.indices:
            raise ValueError(f"No valid windows of length {seq_len} found in {h5_path}")

    def _get_hf(self) -> h5py.File:
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r", swmr=True)
        return self._hf

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_name, start = self.indices[idx]
        end = start + self.seq_len
        hf = self._get_hf()
        grp = hf[ep_name]

        # frames: (seq_len, H, W, 3) uint8
        frames = np.asarray(grp["frames"][start:end], dtype=np.uint8)
        # actions: (seq_len - 1, 2) float32 taking frame[t] -> frame[t+1]
        actions = np.asarray(grp["actions"][start : end - 1], dtype=np.float32)
        # states: (seq_len, 6) float32 [agent_x, agent_y, block_x, block_y, cos, sin]
        states = np.asarray(grp["states"][start:end], dtype=np.float32)

        obs = torch.from_numpy(frames) if self.raw_uint8 else preprocess_obs_tensor(torch.from_numpy(frames))
        return {
            "obs": obs,
            "actions": torch.from_numpy(actions),
            "states": torch.from_numpy(states),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_hf"] = None
        return state

    def __del__(self):
        if getattr(self, "_hf", None) is not None:
            try:
                self._hf.close()
            except Exception:
                pass
