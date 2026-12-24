"""Device-side totals and end-of-split reporting for DARR."""

import os
from collections import Counter, defaultdict

import torch

from data.mnr import parse_mnr_config_key

MNR_CATEGORIES = (
    "combination_holistic",
    "combination_analytical",
    "composition_holistic",
    "composition_analytical",
    "partition_holistic",
    "partition_analytical",
)


class Totals:
    """Synchronize only when reading metrics for a log or epoch boundary."""

    def __init__(self, device):
        self.loss = torch.zeros((), device=device, dtype=torch.float64)
        self.hits = torch.zeros((), device=device, dtype=torch.long)
        self.count = 0

    def update(self, loss, logits, targets):
        correct = logits.detach().argmax(1).eq(targets)
        self.loss.add_(loss.detach().double() * targets.numel())
        self.hits.add_(correct.sum())
        self.count += targets.numel()
        return correct

    def read(self):
        hits = int(self.hits.item())
        return self.loss.item() / self.count, 100.0 * hits / self.count, hits


def _category(config):
    parts = config.lower().split("_")
    if len(parts) < 3:
        return "unknown"
    interpretation = "analytical" if parts[-2] == "analytic" else parts[-2]
    return f"{parts[0]}_{interpretation}"


def check_mnr_split(dataset):
    """Validate full-split counts. Small smoke datasets still run with a warning."""
    counts = Counter(map(parse_mnr_config_key, dataset.file_names))
    split = dataset.data_split
    train = split == "train"
    if train and dataset.train_fraction != 1.0:
        print(f"MNR train subset: {len(counts)} configurations, {len(dataset)} samples")
        return
    if dataset.protocol == 1:
        expected, per_config = 145, 600 if train else 200
        categories = Counter(map(_category, counts))
        groups_ok = [categories[k] for k in MNR_CATEGORIES] == [15, 15, 25, 45, 20, 25]
    else:
        expected, per_config = (87 if train else 29), 1000
        groups_ok = True
    bad = sum(n != per_config for n in counts.values())
    ok = len(counts) == expected and bad == 0 and groups_ok
    print(
        f"MNR {split} configuration check {'PASS' if ok else 'WARNING'}: "
        f"{len(counts)}/{expected} configurations, {len(dataset)} samples, "
        f"{bad} counts differ from {per_config}"
        + ("" if groups_ok else ", unexpected category distribution")
    )


def report_breakdown(dataset_name, paths, correct, show_configs=False):
    """Process one CPU copy of the split's correctness vector in loader order."""
    mnr = dataset_name == "MNR"
    groups = defaultdict(lambda: [0, 0])
    configs = defaultdict(lambda: [0, 0])
    if mnr:
        for name in MNR_CATEGORIES:
            groups[name] = [0, 0]
    for path, hit in zip(paths, correct):
        if mnr:
            config = parse_mnr_config_key(path)
            configs[config][0] += hit
            configs[config][1] += 1
            group = _category(config)
        else:
            group = path.split(os.sep)[0]
        groups[group][0] += hit
        groups[group][1] += 1

    def show(rows):
        for key, (hits, total) in rows:
            score = f"{100.0 * hits / total:.4f}%" if total else "n/a"
            print(f"  {key:<42s} {score:>10s} ({hits}/{total})")

    show(groups.items())
    if configs:
        macro = sum(hits / total for hits, total in configs.values()) / len(configs)
        print(f"Configuration mean ({len(configs)} configs): {100 * macro:.6f}%")
        if show_configs:
            show(sorted(configs.items()))
