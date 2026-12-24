"""Train DARR and select the best validation checkpoint."""

import argparse
import copy
import math
import os
import time
from statistics import median

import torch
import torch.nn as nn
from torch.optim.swa_utils import get_ema_multi_avg_fn

from checkpoint import read_checkpoint, restore_weights, save_checkpoint
from data.mnr_augment import training_batch
from metrics import Totals
from runtime import (
    add_common_args,
    autocast,
    build_dataloader,
    build_model,
    evaluate_loader,
    parse_args,
    wrap_model,
)
from utils import seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    aug = parser.add_argument_group("training augmentation (train only)")
    for name, help_text in (
        ("mnr-shuffle", "Shuffle contexts and candidates and remap labels on MNR"),
        ("swap-positive", "Randomly hold out one of the four valid MNR panels"),
        ("raven-aug", "Swap support rows and shuffle candidate order on RAVEN"),
    ):
        group = aug.add_mutually_exclusive_group()
        group.add_argument("--" + name, action="store_true", help=help_text)
        group.add_argument("--no-" + name, dest=name.replace("-", "_"), action="store_false")
    aug.add_argument("--shift", type=int, default=0, help="Maximum synchronized integer translation")
    aug.add_argument("--ink-jitter", type=float, default=0.0, help="Maximum fractional ink attenuation")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--wd", type=float, default=0.025)
    parser.add_argument("--scheduler", choices=["none", "cosine", "onecycle"], default="onecycle")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument(
        "--grad-clip", type=float, default=1.0, help="Maximum gradient norm (0 disables)"
    )
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument(
        "--ema-decay", type=float, default=0.992, help="Validate EMA weights (0 disables)"
    )
    parser.add_argument("--resume", help="Resume from checkpoint.pth.tar")
    parser.add_argument("--ckpt-dir", default="./ckpts/darr_mnr")
    parser.add_argument(
        "--print-freq", type=int, default=0, help="Log every N steps (0 for epoch only)"
    )
    parser.add_argument("--show-detail", action="store_true", help="Also print RAVEN subset results")
    parser.add_argument(
        "--test-after-training", action="store_true", help="Test the best validation checkpoint"
    )
    return parser


def epoch_lr(args, epoch):
    """Zero-based epoch schedule. Reconstruct from epoch on resume."""
    if args.scheduler == "onecycle":
        raise ValueError("OneCycleLR advances per optimizer update")
    if epoch < args.warmup_epochs:
        return args.lr * (epoch + 1) / args.warmup_epochs
    if args.scheduler == "none":
        return args.lr
    first = max(0, args.warmup_epochs - 1)
    progress = (epoch - first) / max(1, args.epochs - 1 - first)
    return args.min_lr + (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def build_onecycle(args, optimizer, steps_per_epoch):
    """Use --lr as the peak, with a 10% rise unless warmup is specified."""
    total = args.epochs * steps_per_epoch
    rise = args.warmup_epochs * steps_per_epoch or round(total * 0.1)
    if total < 3 or rise >= total:
        raise ValueError("OneCycleLR requires >= 3 steps and warmup shorter than training")
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total,
        pct_start=max(2, rise) / total,
        cycle_momentum=False,
        final_div_factor=args.lr / (25 * args.min_lr),
    )


def setup_ema(model, optimizer, decay, checkpoint):
    """Average parameters and floating BN buffers after each successful optimizer step."""
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    if "ema_state_dict" in checkpoint:
        restore_weights(ema, checkpoint, use_ema=True)
    average = get_ema_multi_avg_fn(decay)
    current = list(model.parameters()) + [b for b in model.buffers() if b.is_floating_point()]
    running = list(ema.parameters()) + [b for b in ema.buffers() if b.is_floating_point()]

    @torch.no_grad()
    def update(optimizer, args, kwargs):
        average(running, current, None)

    optimizer.register_step_post_hook(update)
    return ema


def train_one_epoch(loader, model, criterion, optimizer, scaler, device, epoch, args, schedule=None):
    model.train()
    totals = Totals(device)
    start = time.monotonic()
    for step, (images, targets, _) in enumerate(loader, 1):
        images, targets = training_batch(
            images.to(device, non_blocking=True), targets.to(device, non_blocking=True), args
        )
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, args.amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets) + 1e-4 * logits.float().mean(dim=-1).square().mean()
            base_model = model.module if hasattr(model, "module") else model
            aux = getattr(getattr(base_model, "verifier", None), "last_aux", None)
            if aux is not None:
                for aux_logits in aux:
                    loss = loss + 0.15 * (
                        criterion(aux_logits, targets)
                        + 1e-4 * aux_logits.float().mean(dim=-1).square().mean()
                    )
        scaler.scale(loss).backward()
        if args.grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scale = scaler.get_scale() if schedule is not None and scaler.is_enabled() else None
        current_lr = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer)
        scaler.update()
        if schedule is not None and (scale is None or scaler.get_scale() >= scale):
            schedule.step()
        totals.update(loss, logits, targets)

        if step == len(loader) or (args.print_freq and step % args.print_freq == 0):
            mean_loss, acc, hits = totals.read()
            speed = totals.count / (time.monotonic() - start)
            print(
                f"Epoch {epoch + 1}/{args.epochs} | Step {step}/{len(loader)} | "
                f"LR {current_lr:.6g} | Loss {mean_loss:.4f} | "
                f"Train {acc:.4f}% ({hits}/{totals.count}) | {speed:.1f} samples/s",
                flush=True,
            )


def main() -> None:
    parser = build_parser()
    args, checkpoint = parse_args(parser, training=True)
    if not 0 <= args.shift < args.image_size or not 0 <= args.ink_jitter < 1:
        parser.error("require 0 <= shift < image-size and 0 <= ink-jitter < 1")
    if not 0 <= args.ema_decay < 1 or not 0 <= args.label_smoothing <= 1 or args.grad_clip < 0:
        parser.error("require 0 <= EMA decay < 1, 0 <= label smoothing <= 1, and nonnegative clipping")
    if not 0 <= args.warmup_epochs <= args.epochs or args.epochs < 1:
        parser.error("require positive epochs and 0 <= warmup epochs <= epochs")
    if args.scheduler == "cosine" and not 0 <= args.min_lr <= args.lr:
        parser.error("cosine requires 0 <= min-lr <= lr")
    if args.scheduler == "onecycle" and not 0 < args.min_lr < args.lr:
        parser.error("onecycle requires 0 < min-lr < lr")

    seed_everything(args.seed)
    started = time.monotonic()
    model, device, ids = build_model(args)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)
    eval_criterion = nn.CrossEntropyLoss().to(device)
    print(
        f"adamw | lr={args.lr} | wd={args.wd} | {args.scheduler} | "
        f"batch={args.batch_size} | smoothing={args.label_smoothing} | EMA={args.ema_decay}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd, fused=device.type == "cuda"
    )
    train_loader = build_dataloader(args, "train", device)
    val_loader = build_dataloader(args, "val", device)
    schedule = (
        build_onecycle(args, optimizer, len(train_loader)) if args.scheduler == "onecycle" else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp_dtype == "fp16")

    start_epoch = checkpoint.get("epoch", 0)
    best_acc = checkpoint.get("best_acc", -1.0)
    if checkpoint:
        restore_weights(model, checkpoint, use_ema=False)
        if schedule is not None:
            saved = checkpoint.get("scheduler")
            if not saved or saved["total_steps"] != schedule.total_steps:
                parser.error("Resume OneCycleLR with the original schedule and step budget")
            schedule.load_state_dict(saved)
        if "optimizer" in checkpoint:
            for group in checkpoint["optimizer"]["param_groups"]:
                group["fused"] = device.type == "cuda"
            optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])
        print(f"Resumed epoch {start_epoch}, best validation {best_acc:.6f}%")

    ema = setup_ema(model, optimizer, args.ema_decay, checkpoint) if args.ema_decay else None
    del checkpoint
    train_model = wrap_model(model, ids)
    eval_model = wrap_model(ema, ids) if ema is not None else train_model

    timings = []
    for epoch in range(start_epoch, args.epochs):
        if schedule is None:
            for group in optimizer.param_groups:
                group["lr"] = epoch_lr(args, epoch)
        if ids:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.monotonic()
        train_one_epoch(
            train_loader, train_model, criterion, optimizer, scaler, device, epoch, args, schedule
        )
        trained = time.monotonic()
        _, val_acc = evaluate_loader(val_loader, eval_model, eval_criterion, device, args)
        validated = time.monotonic()
        is_best = val_acc > best_acc
        best_acc = max(best_acc, val_acc)
        print(
            f"Epoch {epoch + 1} | Best validation {'(EMA) ' if ema is not None else ''}{best_acc:.6f}%",
            flush=True,
        )
        state = {
            "epoch": epoch + 1,
            "arch": args.arch,
            "args": vars(args),
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_acc": best_acc,
        }
        if schedule is not None:
            state["scheduler"] = schedule.state_dict()
        if ema is not None:
            state["ema_state_dict"] = ema.state_dict()
        save_checkpoint(state, is_best, args.ckpt_dir)
        elapsed = time.monotonic() - begin
        peak = ""
        if ids:
            allocated = torch.cuda.max_memory_allocated(device) / 2**30
            reserved = torch.cuda.max_memory_reserved(device) / 2**30
            peak = f" | peak allocated {allocated:.2f} GiB | peak reserved {reserved:.2f} GiB"
            timings.append((trained - begin, elapsed, allocated, reserved))
        print(
            f"Epoch {epoch + 1} | train {trained - begin:.3f}s | val {validated - trained:.3f}s"
            f" | incl. save {elapsed:.3f}s{peak}",
            flush=True,
        )

    if len(timings) > 1:
        print(
            f"Median excluding first epoch of this run | train {median(t[0] for t in timings[1:]):.3f}s"
            f" | incl. val/save {median(t[1] for t in timings[1:]):.3f}s"
            f" | all-epoch max allocated {max(t[2] for t in timings):.2f} GiB"
            f" | max reserved {max(t[3] for t in timings):.2f} GiB"
        )

    if args.test_after_training:
        del train_loader, val_loader
        best = read_checkpoint(os.path.join(args.ckpt_dir, "model_best.pth.tar"))
        restore_weights(ema if ema is not None else model, best)
        print(f"Testing best validation checkpoint from epoch {best['epoch']}")
        evaluate_loader(
            build_dataloader(args, "test", device), eval_model, eval_criterion, device, args
        )
    print(f"Total elapsed including setup: {time.monotonic() - started:.3f}s", flush=True)


if __name__ == "__main__":
    main()
