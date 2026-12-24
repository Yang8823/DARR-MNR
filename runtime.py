"""Shared model, dataset, and evaluation settings for train.py and evaluate.py."""

import argparse

import torch
from torch.utils.data import DataLoader

from checkpoint import read_checkpoint
from data import MNR, RAVEN, Analogy
from data.mnr import DEFAULT_WORKERS
from data.raven import PackedRavenLoader
from data.tensor_loader import TensorBatchLoader
from metrics import Totals, check_mnr_split, report_breakdown
from models import create_model
from utils import normalize_image, parse_gpus


def add_common_args(parser):
    data = parser.add_argument_group("dataset")
    data.add_argument(
        "--dataset-name",
        default="MNR",
        choices=["MNR", "RAVEN", "I-RAVEN", "RAVEN-FAIR", "Analogy"],
    )
    data.add_argument("--dataset-dir", help="Root containing the dataset splits")
    data.add_argument("--cache-dir", help="Packed MNR cache directory (can replace --dataset-dir)")
    data.add_argument("--cache-mode", choices=["mmap", "ram", "gpu", "ram-tensor"], default="mmap")
    data.add_argument("--protocol", type=int, default=1, choices=[1, 2])
    data.add_argument("--train-fraction", type=float, default=1.0)
    data.add_argument("--subset", default="None", help="RAVEN subset index or name")
    data.add_argument("--image-size", type=int, default=80)
    data.add_argument("-b", "--batch-size", type=int, default=96)
    data.add_argument("-j", "--workers", type=int, default=DEFAULT_WORKERS)

    model = parser.add_argument_group("architecture")
    model.add_argument(
        "-a", "--arch", default=None, choices=["darr_mnr", "darr_raven", "darr_analogy"]
    )
    model.add_argument(
        "--no-comparison",
        action="store_true",
        help="Disable relative candidate comparison",
    )
    model.add_argument("--num-filters", type=int, default=40)
    model.add_argument("--reasoning-planes", type=int, default=128)
    model.add_argument("--encoder-blocks", type=int, default=2)
    model.add_argument("--slot-depth", type=int, default=3)
    model.add_argument("--hidden-dim", type=int, default=256)
    model.add_argument("--block-drop", type=float, default=0.08)
    model.add_argument("--classifier-drop", type=float, default=0.15)
    model.add_argument("--in-channels", type=int, default=1)

    parser.add_argument("--amp-dtype", choices=["bf16", "fp16", "none"], default="bf16")
    parser.add_argument(
        "--gpu", default="0", help="Comma-separated GPU IDs, or an empty string for CPU"
    )
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--show-configs", action="store_true", help="Print each MNR configuration score"
    )


def _default_arch(dataset_name: str) -> str:
    if dataset_name == "MNR":
        return "darr_mnr"
    if "RAVEN" in dataset_name:
        return "darr_raven"
    return "darr_analogy"


def parse_args(parser: argparse.ArgumentParser, training=False):
    """Recover saved model and split settings, with explicit CLI options winning."""
    initial = parser.parse_args()
    path = initial.resume if training else initial.checkpoint
    checkpoint = read_checkpoint(path) if path else {}
    saved = checkpoint.get("args", {})
    runtime = {
        "gpu",
        "workers",
        "cache_mode",
        "resume",
        "checkpoint",
        "show_configs",
        "show_detail",
        "test_after_training",
    }
    if initial.dataset_dir or initial.cache_dir:
        runtime.update(("dataset_dir", "cache_dir"))

    dataset_name = saved.get("dataset_name", initial.dataset_name)
    arch = initial.arch or saved.get("arch") or _default_arch(dataset_name)
    parser.set_defaults(arch=arch)

    if dataset_name == "MNR":
        parser.set_defaults(
            image_size=80,
            batch_size=96,
            num_filters=40,
            reasoning_planes=128,
            encoder_blocks=2,
            slot_depth=3,
            hidden_dim=256,
            block_drop=0.08,
            classifier_drop=0.15,
            no_comparison=False,
        )
        if training:
            parser.set_defaults(
                epochs=15,
                lr=2e-3,
                wd=0.025,
                scheduler="onecycle",
                grad_clip=1.0,
                label_smoothing=0.03,
                ema_decay=0.992,
                mnr_shuffle=True,
                swap_positive=True,
                shift=2,
                ink_jitter=0.08,
                print_freq=0,
                ckpt_dir="./ckpts/darr_mnr",
            )
    else:
        parser.set_defaults(
            image_size=160 if "RAVEN" in dataset_name else 80,
            batch_size=64,
            num_filters=40,
            reasoning_planes=128,
            encoder_blocks=2,
            slot_depth=3,
            hidden_dim=256,
            block_drop=0.05,
            classifier_drop=0.1,
            no_comparison=True,
        )
        if training:
            parser.set_defaults(
                epochs=10,
                lr=1.5e-3,
                wd=0.01,
                scheduler="onecycle",
                grad_clip=1.0,
                label_smoothing=0.02,
                ema_decay=0.99,
                raven_aug=True,
                ink_jitter=0.0,
                print_freq=0,
                ckpt_dir=f"./ckpts/darr_{dataset_name.lower().replace('-', '_')}",
            )

    parser.set_defaults(
        **{k: v for k, v in saved.items() if hasattr(initial, k) and k not in runtime}
    )
    args = parser.parse_args()
    if args.arch is None:
        args.arch = arch
    if not args.dataset_dir and not (args.cache_dir and args.dataset_name == "MNR"):
        parser.error("provide --dataset-dir or a packed MNR --cache-dir")
    return args, checkpoint


def build_dataloader(args, split, device=None):
    if device is None:
        ids = parse_gpus(args.gpu) if torch.cuda.is_available() else []
        device = torch.device(f"cuda:{ids[0]}" if ids else "cpu")
    direct_tensor = args.cache_mode in ("gpu", "ram-tensor")
    if args.cache_mode == "gpu" and device.type != "cuda":
        raise ValueError("--cache-mode gpu requires CUDA. Use ram-tensor for CPU.")

    if args.dataset_name == "MNR":
        if direct_tensor and (not args.cache_dir or args.image_size != 80):
            raise ValueError("--cache-mode gpu/ram-tensor on MNR requires 80x80 packed --cache-dir")
        dataset = MNR(
            dataset_dir=args.dataset_dir,
            data_split=split,
            image_size=args.image_size,
            protocol=args.protocol,
            train_fraction=args.train_fraction,
            split_seed=args.seed,
            cache_dir=args.cache_dir,
            cache_mode="mmap" if direct_tensor else args.cache_mode,
        )
        check_mnr_split(dataset)
        if direct_tensor:
            storage = device if args.cache_mode == "gpu" else torch.device("cpu")
            loader = TensorBatchLoader(
                dataset,
                args.batch_size,
                storage,
                shuffle=split == "train",
                pin_memory=device.type == "cuda",
            )
            print(f"{split} tensor cache | {storage} | {loader.images.numel() / 2**30:.2f} GiB")
            return loader
    elif "RAVEN" in args.dataset_name:
        dataset = RAVEN(
            dataset_dir=args.dataset_dir,
            data_split=split,
            image_size=args.image_size,
            subset=args.subset,
            cache_mode="mmap" if direct_tensor else args.cache_mode,
        )
        if direct_tensor and dataset.packed:
            storage = device if args.cache_mode == "gpu" else torch.device("cpu")
            loader = PackedRavenLoader(
                dataset,
                args.batch_size,
                storage,
                shuffle=split == "train",
            )
            print(f"{split} tensor cache | {storage} | {loader.images.numel() / 2**30:.2f} GiB")
            return loader
    else:
        dataset = Analogy(
            dataset_dir=args.dataset_dir,
            data_split=split,
            image_size=args.image_size,
        )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=split == "train",
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available() and bool(args.gpu),
        drop_last=False,
        persistent_workers=args.workers > 0,
    )


def build_model(args):
    ids = parse_gpus(args.gpu) if torch.cuda.is_available() else []
    device = torch.device(f"cuda:{ids[0]}" if ids else "cpu")
    if ids:
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    model = create_model(
        args.arch,
        comparison=not args.no_comparison,
        num_filters=args.num_filters,
        reasoning_planes=args.reasoning_planes,
        encoder_blocks=args.encoder_blocks,
        slot_depth=args.slot_depth,
        hidden_dim=args.hidden_dim,
        block_drop=args.block_drop,
        classifier_drop=args.classifier_drop,
        in_channels=args.in_channels,
    ).to(device)
    if ids:
        model.to(memory_format=torch.channels_last)
    print(
        f"{args.arch} | {sum(p.numel() for p in model.parameters()):,} params | "
        f"{device} | image={args.image_size} | AMP: {args.amp_dtype if ids else 'none'}"
    )
    return model, device, ids


def wrap_model(model, ids):
    return torch.nn.DataParallel(model, device_ids=ids) if len(ids) > 1 else model


def autocast(device, amp_dtype):
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.amp.autocast(
        "cuda", dtype=dtype, enabled=device.type == "cuda" and amp_dtype != "none"
    )


@torch.inference_mode()
def evaluate_loader(loader, model, criterion, device, args):
    model.eval()
    totals = Totals(device)
    paths, matches = [], []
    detail = args.dataset_name == "MNR" or (args.show_detail and "RAVEN" in args.dataset_name)
    for images, targets, names in loader:
        images = normalize_image(images.to(device, non_blocking=True))
        targets = targets.to(device, non_blocking=True)
        with autocast(device, args.amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets)
        correct = totals.update(loss, logits, targets)
        if detail:
            paths.extend(names)
            matches.append(correct)

    mean_loss, acc, hits = totals.read()
    if detail:
        report_breakdown(args.dataset_name, paths, torch.cat(matches).tolist(), args.show_configs)
    print(
        f"{args.dataset_name} {loader.dataset.data_split} | Loss: {mean_loss:.5f} | "
        f"Overall: {acc:.6f}% ({hits}/{totals.count})",
        flush=True,
    )
    return mean_loss, acc
