"""Visual Analogy PyTorch Dataset (5 context + 4 candidates)."""

import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from data.panels import resize_panels


class Analogy(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        data_split: str = "train",
        image_size: int = 80,
        transform=None,
    ) -> None:
        super().__init__()
        self.dataset_dir = dataset_dir
        self.data_split = data_split
        self.image_size = image_size
        self.transform = transform

        pattern = os.path.join(dataset_dir, f"*_{data_split}_lbc*.npz")
        self.file_names = sorted(os.path.basename(p) for p in glob.glob(pattern))
        if not self.file_names:
            raise FileNotFoundError(f"No Analogy files matching {pattern}")

    def __len__(self) -> int:
        return len(self.file_names)

    def __getitem__(self, idx: int):
        rel_path = self.file_names[idx]
        full_path = os.path.join(self.dataset_dir, rel_path)
        with np.load(full_path, allow_pickle=True) as data:
            image = data["image"].reshape(9, 160, 160)
            target = int(data["target"])

        tensor = resize_panels(torch.from_numpy(image).float(), self.image_size)
        if self.transform is not None:
            tensor = self.transform(tensor)

        return tensor, torch.tensor(target, dtype=torch.long), rel_path
