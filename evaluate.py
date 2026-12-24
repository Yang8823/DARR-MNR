"""Evaluate a DARR checkpoint using its saved architecture and data split settings."""

import argparse

import torch.nn as nn

from checkpoint import restore_weights
from runtime import (
    add_common_args,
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
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--no-ema", action="store_true", help="Evaluate raw weights even if EMA is available"
    )
    parser.set_defaults(show_detail=True)
    return parser


def main() -> None:
    args, checkpoint = parse_args(build_parser())
    seed_everything(args.seed)
    model, device, ids = build_model(args)
    weights = restore_weights(model, checkpoint, use_ema=not args.no_ema)
    print(f"Loaded {weights} from {args.checkpoint}")
    del checkpoint
    model = wrap_model(model, ids)
    loader = build_dataloader(args, args.split, device)
    evaluate_loader(loader, model, nn.CrossEntropyLoss().to(device), device, args)


if __name__ == "__main__":
    main()
