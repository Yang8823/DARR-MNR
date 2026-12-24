"""Train-only, device-local transforms for uint8 MNR and RAVEN batches. White is zero ink."""

import torch
from torch.nn import functional as F

from utils import normalize_image


def permute_panels(images, targets, shuffle, swap_positive):
    """Sample a new prompt and answer order for MNR without modifying the packed cache."""
    batch = images.shape[0]
    device = images.device
    contexts = torch.arange(3, device=device).expand(batch, -1)
    answers = torch.arange(8, device=device).expand(batch, -1)
    if shuffle:
        answers = torch.rand(batch, 8, device=device).argsort(1)
    correct = answers == targets[:, None]
    order = answers + 3
    if swap_positive:
        positives = torch.cat((contexts, targets[:, None] + 3), 1)
        if shuffle:
            positives = positives.gather(1, torch.rand(batch, 4, device=device).argsort(1))
        else:
            held = torch.randint(4, (batch, 1), device=device)
            positives = positives.gather(1, (torch.arange(4, device=device) + held) % 4)
        contexts = positives[:, :3]
        order = torch.where(correct, positives[:, 3:], order)
    elif shuffle:
        contexts = torch.rand(batch, 3, device=device).argsort(1)
    indices = torch.cat((contexts, order), 1)
    images = images.gather(1, indices[:, :, None, None].expand_as(images))
    return images, correct.long().argmax(1)


def permute_raven(images, targets):
    """Rule-preserving RAVEN symmetries: swap support rows (1<->2) and shuffle candidate order."""
    batch = images.shape[0]
    device = images.device
    # Randomly swap context rows 0..2 and 3..5 (50% prob) — leaves every row rule invariant
    swap = torch.rand(batch, device=device) < 0.5
    base_ctx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=device).expand(batch, -1)
    swapped_ctx = torch.tensor([3, 4, 5, 0, 1, 2, 6, 7], device=device).expand(batch, -1)
    ctx_idx = torch.where(swap[:, None], swapped_ctx, base_ctx)
    # Shuffle 8 candidates and remap targets
    cand_perm = torch.rand(batch, 8, device=device).argsort(1)
    new_targets = (cand_perm == targets[:, None]).long().argmax(1)
    indices = torch.cat((ctx_idx, cand_perm + 8), dim=1)
    images = images.gather(1, indices[:, :, None, None].expand_as(images))
    return images, new_targets


def translate(images, offsets, radius):
    """Integer (dy, dx) per question, with white padding and no clipped strokes."""
    batch, panels, h, w = images.shape
    dy, dx = offsets.unbind(1)
    axes = (1, 2, 3)
    bad_y = ((dy > 0) & (images[:, :, -radius:].amin(axes) < 255)) | (
        (dy < 0) & (images[:, :, :radius].amin(axes) < 255)
    )
    bad_x = ((dx > 0) & (images[:, :, :, -radius:].amin(axes) < 255)) | (
        (dx < 0) & (images[:, :, :, :radius].amin(axes) < 255)
    )
    dy, dx = dy.masked_fill(bad_y, 0), dx.masked_fill(bad_x, 0)
    padded = F.pad(images, (radius,) * 4, value=255)
    rows = torch.arange(h, device=images.device) + radius
    cols = torch.arange(w, device=images.device) + radius
    starts = (rows[None, :] - dy[:, None]) * padded.size(-1) - dx[:, None]
    index = (starts[:, :, None] + cols).view(batch, 1, h * w)
    return padded.flatten(2).gather(2, index.expand(-1, panels, -1)).view_as(images)


def training_batch(images, targets, args):
    if args.dataset_name == "MNR":
        if args.mnr_shuffle or args.swap_positive:
            images, targets = permute_panels(images, targets, args.mnr_shuffle, args.swap_positive)
        if args.shift:
            offsets = torch.randint(-args.shift, args.shift + 1, (len(images), 2), device=images.device)
            images = translate(images, offsets, args.shift)
        images = normalize_image(images)
        if args.ink_jitter:
            gain = torch.empty(len(images), 1, 1, 1, device=images.device).uniform_(
                1 - args.ink_jitter, 1
            )
            images.sub_(1).mul_(gain).add_(1)
        return images, targets
    if "RAVEN" in args.dataset_name and args.raven_aug:
        images, targets = permute_raven(images, targets)
    images = normalize_image(images)
    if args.ink_jitter:
        gain = torch.empty(len(images), 1, 1, 1, device=images.device).uniform_(
            1 - args.ink_jitter, 1
        )
        images.sub_(1).mul_(gain).add_(1)
    return images, targets
