"""Batch packed MNR rows without invoking Dataset.__getitem__ or worker processes."""

from itertools import groupby

import numpy as np
import torch

from data.mnr import MNR


class TensorBatchLoader:
    """Keep only the selected rows resident, in logical dataset order."""

    def __init__(
        self,
        dataset: MNR,
        batch_size: int,
        device: torch.device,
        shuffle: bool,
        pin_memory: bool = False,
    ):
        if dataset.image_size != 80 or dataset.transform is not None:
            raise ValueError("TensorBatchLoader requires 80x80 MNR without custom dataset transforms")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if any(split not in dataset.arrays for split, _ in dataset._rows):
            raise ValueError("Tensor batches require packed arrays for every selected split")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pin_memory = pin_memory and device.type == "cpu"
        options = {"device": device, "pin_memory": self.pin_memory}
        self.images = torch.empty((len(dataset), 11, 80, 80), dtype=torch.uint8, **options)
        self.targets = torch.empty(len(dataset), dtype=torch.long, **options)

        # Protocol II and unsorted manifests need a gather. Bound the temporary
        # host allocation instead of copying the entire cache a second time.
        offset = 0
        for split, group in groupby(dataset._rows, key=lambda row: row[0]):
            rows = np.fromiter((i for _, i in group), dtype=np.int64)
            images, targets = dataset.arrays[split]
            targets = targets.astype(np.int64, copy=False)
            for start in range(0, len(rows), 1024):
                indices = rows[start : start + 1024]
                if np.all(np.diff(indices) == 1):
                    indices = slice(indices[0], indices[-1] + 1)
                batch = torch.from_numpy(images[indices])
                end = offset + len(batch)
                self.images[offset:end].copy_(batch)
                self.targets[offset:end].copy_(torch.from_numpy(targets[indices]))
                offset = end

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def _gather(self, source, indices):
        if not self.pin_memory:
            return source.index_select(0, indices)
        # index_select does not inherit pinning. Let the pinned allocator
        # track outstanding asynchronous transfers before reusing storage.
        out = torch.empty((len(indices), *source.shape[1:]), dtype=source.dtype, pin_memory=True)
        return torch.index_select(source, 0, indices, out=out)

    def __iter__(self):
        n = len(self.dataset)
        order = torch.randperm(n, device=self.images.device) if self.shuffle else None
        for start in range(0, n, self.batch_size):
            batch = slice(start, start + self.batch_size)
            if order is None:
                yield self.images[batch], self.targets[batch], self.dataset.file_names[batch]
            else:
                indices = order[batch]
                # Training never needs filenames or a per-batch GPU -> CPU synchronization.
                yield self._gather(self.images, indices), self._gather(self.targets, indices), None
