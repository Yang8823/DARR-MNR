"""Build a packed cache once with python -m data.pack_mnr."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from torch.utils.data import DataLoader

from data.mnr import DEFAULT_WORKERS, MNR, SPLITS


def pack_split(dataset_dir: str, cache_dir: Path, split: str, workers: int) -> None:
    dataset = MNR(dataset_dir, split)
    loader = DataLoader(dataset, batch_size=64, num_workers=workers)
    prefix = split + "_set"
    with TemporaryDirectory(dir=cache_dir) as temp:
        base = Path(temp) / prefix
        images = np.lib.format.open_memmap(
            str(base) + "_images.npy", mode="w+", dtype=np.uint8, shape=(len(dataset), 11, 80, 80)
        )
        targets = np.empty(len(dataset), dtype=np.int64)
        offset = 0
        for panels, labels, _ in loader:
            end = offset + len(labels)
            images[offset:end] = panels.numpy()
            targets[offset:end] = labels.numpy()
            offset = end
        images.flush()
        del images
        np.save(str(base) + "_targets.npy", targets)
        with open(str(base) + "_files.json", "w", encoding="utf-8") as fp:
            json.dump(dataset.file_names, fp)
        for suffix in ("_images.npy", "_targets.npy", "_files.json"):
            Path(str(base) + suffix).replace(cache_dir / (prefix + suffix))
    print(f"Packed {offset} samples for {prefix}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("-j", "--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        pack_split(args.dataset_dir, args.cache_dir, split, args.workers)


if __name__ == "__main__":
    main()
