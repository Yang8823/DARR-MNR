"""Machine Number Reasoning panels from NPZ archives or packed uint8 arrays."""

import json
import os
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from data.panels import resize_panels

SPLITS = ("train", "val", "test")
DEFAULT_WORKERS = 4 if sys.platform.startswith("linux") else 0


def parse_mnr_config_key(filename: str) -> str:
    """Remove the prob_<id>_ prefix and extension, keeping the full configuration."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split("_", 2)
    return parts[2] if len(parts) == 3 and parts[0] == "prob" else stem


def _load_cache(prefix: Path, mode: str):
    with open(str(prefix) + "_files.json", encoding="utf-8") as fp:
        names = json.load(fp)
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"{prefix}_files.json must contain a list of filenames")
    # A private mapping permits torch.from_numpy without exposing the cache to writes.
    mmap_mode = "c" if mode == "mmap" else None
    images = np.load(str(prefix) + "_images.npy", mmap_mode=mmap_mode)
    targets = np.load(str(prefix) + "_targets.npy", mmap_mode=mmap_mode)
    if images.dtype != np.uint8 or images.shape != (len(names), 11, 80, 80):
        raise ValueError(f"{prefix}_images.npy must be uint8 [{len(names)}, 11, 80, 80]")
    if (
        targets.shape != (len(names),)
        or targets.dtype.kind not in "iu"
        or np.any(targets >= 8)
        or np.any(targets < 0)
    ):
        raise ValueError(f"{prefix}_targets.npy must contain {len(names)} integer labels in [0, 7]")
    return names, images, targets


def _read_npz(path: Path):
    with np.load(path) as data:
        context = data["context_images"].reshape(3, 80, 80)
        answers = data["answer_set_images"].reshape(8, 80, 80)
        target = int(data["correct_answer_image_index"].item())
    image = np.concatenate((context, answers))
    if image.dtype != np.uint8:
        if not np.array_equal(image, image.astype(np.uint8)):
            raise ValueError(f"Non-uint8 pixel values in {path}")
        image = image.astype(np.uint8)
    if not 0 <= target < 8:
        raise ValueError(f"Invalid answer index in {path}")
    return image, target


class MNR(Dataset):
    """Return uint8 [11,H,W] panels, answer index and relative filename.

    Protocol I uses the requested physical split. Protocol II repartitions the
    union by configuration, keeping the original split and row for each sample.
    """

    def __init__(
        self,
        dataset_dir: Optional[str] = None,
        data_split: str = "train",
        image_size: int = 80,
        transform=None,
        protocol: int = 1,
        train_fraction: float = 1.0,
        split_seed: int = 42,
        cache_dir: Optional[str] = None,
        cache_mode: str = "mmap",
    ) -> None:
        if data_split not in SPLITS or protocol not in (1, 2):
            raise ValueError("Expected train/val/test and MNR protocol 1 or 2")
        if cache_mode not in ("mmap", "ram") or not 0 < train_fraction <= 1:
            raise ValueError("Expected cache_mode mmap/ram and train_fraction in (0, 1]")
        self.dataset_dir = Path(dataset_dir) if dataset_dir else None
        self.data_split = data_split
        self.image_size = image_size
        self.transform = transform
        self.protocol = protocol
        self.train_fraction = train_fraction
        self.arrays = {}
        self._mmap_prefixes = {}
        records = []
        for split in SPLITS if protocol == 2 else (data_split,):
            subdir = split + "_set"
            prefix = Path(cache_dir) / subdir if cache_dir else None
            if prefix and any(
                Path(str(prefix) + suffix).exists()
                for suffix in ("_files.json", "_images.npy", "_targets.npy")
            ):
                names, images, targets = _load_cache(prefix, cache_mode)
                self.arrays[split] = (images, targets)
                if cache_mode == "mmap":
                    self._mmap_prefixes[split] = prefix
            elif self.dataset_dir and (self.dataset_dir / subdir).is_dir():
                names = sorted(n for n in os.listdir(self.dataset_dir / subdir) if n.endswith(".npz"))
            else:
                raise FileNotFoundError(f"Missing MNR {subdir} in cache={cache_dir}, data={dataset_dir}")
            if not names:
                raise ValueError(f"Empty MNR split: {subdir}")
            # Keep row IDs attached when sorting an externally packed manifest.
            rows = [
                (os.path.join(subdir, os.path.basename(name)), split, i) for i, name in enumerate(names)
            ]
            if len({row[0] for row in rows}) != len(rows):
                raise ValueError(f"Duplicate filenames in {subdir}")
            records.extend(sorted(rows))

        if protocol == 2:
            keys = [parse_mnr_config_key(row[0]) for row in records]
            configs = sorted(set(keys))
            random.Random(split_seed).shuffle(configs)
            a = round(len(configs) * 0.6)
            b = a + round(len(configs) * 0.2)
            selected = set({"train": configs[:a], "val": configs[a:b], "test": configs[b:]}[data_split])
            records = [row for row, key in zip(records, keys) if key in selected]

        if not records:
            raise ValueError(f"No samples for MNR protocol {protocol}, split {data_split}")
        if data_split == "train" and train_fraction < 1.0:
            indices = list(range(len(records)))
            random.Random(split_seed).shuffle(indices)
            keep = max(1, round(len(records) * train_fraction))
            records = [records[i] for i in sorted(indices[:keep])]

        self.file_names = [r[0] for r in records]
        self._rows = [(r[1], r[2]) for r in records]

    def __getstate__(self):
        # Spawn/forkserver otherwise pickle the entire multi-GB file mapping.
        state = self.__dict__.copy()
        state["arrays"] = {k: v for k, v in self.arrays.items() if k not in self._mmap_prefixes}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        for split, prefix in self._mmap_prefixes.items():
            _, images, targets = _load_cache(prefix, "mmap")
            self.arrays[split] = (images, targets)

    def __len__(self) -> int:
        return len(self.file_names)

    def __getitem__(self, idx: int):
        rel_path = self.file_names[idx]
        split, row = self._rows[idx]
        if split in self.arrays:
            images, targets = self.arrays[split]
            image, target = images[row], int(targets[row])
        else:
            image, target = _read_npz(self.dataset_dir / rel_path)
        panels = resize_panels(torch.from_numpy(image), self.image_size)
        if self.transform is not None:
            panels = self.transform(panels)
        return panels, torch.tensor(target, dtype=torch.long), rel_path
