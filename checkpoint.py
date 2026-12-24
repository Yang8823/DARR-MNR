"""Checkpoint save and restore helpers for DARR."""

import os
import shutil
from typing import Any, Dict

import torch


def save_checkpoint(state: Dict[str, Any], is_best: bool, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "checkpoint.pth.tar")
    torch.save(state, path)
    if is_best:
        shutil.copyfile(path, os.path.join(save_dir, "model_best.pth.tar"))


def read_checkpoint(path: str) -> Dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" not in checkpoint:
        checkpoint = {"state_dict": checkpoint}
    return checkpoint


def restore_weights(model, checkpoint, use_ema: bool = True) -> str:
    """Load EMA weights when available unless explicitly disabled."""
    key = "ema_state_dict" if use_ema and "ema_state_dict" in checkpoint else "state_dict"
    state = checkpoint[key]
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, "module.")
    model.load_state_dict(state, strict=True)
    return key
