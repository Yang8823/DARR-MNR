"""Shared normalization, GPU parsing, and deterministic seeding utilities."""

import random
from typing import List

import numpy as np
import torch


def normalize_image(images: torch.Tensor) -> torch.Tensor:
    """Normalize [0, 255] uint8/float panel intensities to roughly [-1, 1]."""
    return images.to(dtype=torch.float32, copy=True).mul_(2.0 / 255.0).sub_(1.0)


def parse_gpus(gpu_str: str) -> List[int]:
    if not gpu_str:
        return []
    return [int(idx.strip()) for idx in gpu_str.split(",") if idx.strip()]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
