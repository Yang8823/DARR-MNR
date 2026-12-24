"""RAVEN / I-RAVEN / RAVEN-FAIR PyTorch Dataset (supports .npz and packed .npy)."""

import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from data.panels import resize_panels

RAVEN_SUBSETS: Dict[str, str] = {
    "0": "center_single",
    "1": "in_center_single_out_center_single",
    "2": "up_center_single_down_center_single",
    "3": "left_center_single_right_center_single",
    "4": "distribute_four",
    "5": "distribute_nine",
    "6": "in_distribute_four_out_center_single",
}


class RAVEN(Dataset):
    """Dataset loader for RAVEN, I-RAVEN, and RAVEN-FAIR (8 context + 8 candidates)."""

    def __init__(
        self,
        dataset_dir: str,
        data_split: str = "train",
        image_size: int = 80,
        transform=None,
        subset: Optional[str] = None,
        cache_mode: str = "mmap",
    ) -> None:
        super().__init__()
        self.dataset_dir = dataset_dir
        self.data_split = data_split
        self.image_size = image_size
        self.transform = transform
        self.packed = False
        self._arrays: List[Tuple[np.ndarray, np.ndarray]] = []
        self._rows: List[Tuple[int, int]] = []
        self.file_names: List[str] = []

        if subset is None or subset == "None":
            subsets = sorted(
                d
                for d in os.listdir(dataset_dir)
                if os.path.isdir(os.path.join(dataset_dir, d)) and not d.startswith((".", "_"))
            )
        else:
            subsets = [RAVEN_SUBSETS.get(str(subset), str(subset))]

        # Check packed .npy layout first ({subset}/{split}_images.npy & {split}_targets.npy)
        packed_subs = [
            sub
            for sub in subsets
            if os.path.exists(os.path.join(dataset_dir, sub, f"{data_split}_images.npy"))
            and os.path.exists(os.path.join(dataset_dir, sub, f"{data_split}_targets.npy"))
        ]
        if packed_subs:
            self.packed = True
            mmap_mode = "c" if cache_mode == "mmap" else None
            for arr_idx, sub in enumerate(packed_subs):
                imgs = np.load(
                    os.path.join(dataset_dir, sub, f"{data_split}_images.npy"), mmap_mode=mmap_mode
                )
                tgts = np.load(
                    os.path.join(dataset_dir, sub, f"{data_split}_targets.npy"), mmap_mode=mmap_mode
                )
                self._arrays.append((imgs, tgts))
                n = len(tgts)
                for row in range(n):
                    self._rows.append((arr_idx, row))
                    self.file_names.append(os.path.join(sub, f"{row}_{data_split}.npy"))
            return

        # Standard per-problem .npz layout
        for sub in subsets:
            pattern = os.path.join(dataset_dir, sub, f"*_{data_split}.npz")
            files = sorted(os.path.basename(p) for p in glob.glob(pattern))
            self.file_names.extend(os.path.join(sub, f) for f in files)

        if not self.file_names:
            raise FileNotFoundError(
                f"No RAVEN '*_{data_split}.npz' or '{data_split}_images.npy' found under {dataset_dir}"
            )

    def __len__(self) -> int:
        return len(self.file_names)

    def __getitem__(self, idx: int):
        rel_path = self.file_names[idx]
        if self.packed:
            arr_idx, row = self._rows[idx]
            imgs, tgts = self._arrays[arr_idx]
            image = imgs[row]
            target = int(tgts[row])
        else:
            full_path = os.path.join(self.dataset_dir, rel_path)
            with np.load(full_path) as data:
                raw = data["image"]
                target = int(data["target"])
            if raw.ndim == 3:
                image = raw
            else:
                side = int(round((raw.size // 16) ** 0.5))
                image = raw.reshape(16, side, side)

        tensor = torch.from_numpy(np.array(image, copy=False))
        if tensor.shape[-2:] != (self.image_size, self.image_size):
            tensor = resize_panels(tensor.float(), self.image_size)
        else:
            tensor = tensor.float()
        if self.transform is not None:
            tensor = self.transform(tensor)
        return tensor, torch.tensor(target, dtype=torch.long), rel_path


class PackedRavenLoader:
    """Fast resident uint8 tensor batch loader for packed RAVEN datasets (GPU or pinned RAM)."""

    def __init__(
        self,
        dataset: RAVEN,
        batch_size: int,
        device: torch.device,
        shuffle: bool,
    ) -> None:
        if not dataset.packed:
            raise ValueError("PackedRavenLoader requires a packed RAVEN dataset")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        side = dataset.image_size
        self.images = torch.empty((len(dataset), 16, side, side), dtype=torch.uint8, device=device)
        self.targets = torch.empty(len(dataset), dtype=torch.long, device=device)
        offset = 0
        for imgs, tgts in dataset._arrays:
            n = len(tgts)
            for start in range(0, n, 1024):
                sl = slice(start, min(start + 1024, n))
                chunk = torch.from_numpy(np.array(imgs[sl], copy=False)).to(device, non_blocking=True)
                if chunk.shape[-2:] != (side, side):
                    chunk = (
                        torch.nn.functional.interpolate(
                            chunk.float(), size=(side, side), mode="bilinear", align_corners=False
                        )
                        .round()
                        .clamp_(0, 255)
                        .to(torch.uint8)
                    )
                end = offset + len(chunk)
                self.images[offset:end].copy_(chunk)
                self.targets[offset:end].copy_(
                    torch.from_numpy(np.asarray(tgts[sl], dtype=np.int64)).to(device, non_blocking=True)
                )
                offset = end

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        order = torch.randperm(n, device=self.images.device) if self.shuffle else None
        for start in range(0, n, self.batch_size):
            sl = slice(start, start + self.batch_size)
            if order is None:
                yield self.images[sl], self.targets[sl], self.dataset.file_names[sl]
            else:
                idx = order[sl]
                yield self.images.index_select(0, idx), self.targets.index_select(0, idx), None
