"""Panel operations shared by the grayscale datasets."""

import torch
import torch.nn.functional as F


def resize_panels(panels: torch.Tensor, size: int) -> torch.Tensor:
    """Resize all panels in one nearest-neighbor operation, preserving dtype."""
    if panels.shape[-2:] == (size, size):
        return panels
    return F.interpolate(panels.unsqueeze(0), size=(size, size), mode="nearest").squeeze(0)
