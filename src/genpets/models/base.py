"""Interfaz comun de generadores condicionales."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class ConditionalGenerator(nn.Module, ABC):
    """Todos los candidatos implementan generate(breed_idx, n, seed)."""

    num_breeds: int
    image_size: int

    @abstractmethod
    def generate(
        self,
        breed_idx: torch.Tensor | int,
        n: int,
        seed: int | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Devuelve tensores CHW en [-1, 1], shape (n, 3, H, W)."""
