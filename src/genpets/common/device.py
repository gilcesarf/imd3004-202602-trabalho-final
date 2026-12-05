"""Seleção por padrão do dispositivo de computação."""

from __future__ import annotations

import torch


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """mps > cuda > cpu. Se `device` for informado, ele é respeitado."""
    if device is not None and device != "":
        return torch.device(device)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
