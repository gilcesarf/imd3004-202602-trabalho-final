"""Stub de modelo baseado em energia (EBM).

A definição de energia, objetivo e amostragem será fixada após o material da
disciplina. Enquanto isso, só se reserva a interface generate().
"""

from __future__ import annotations

import torch
import torch.nn as nn

from genpets.models.base import ConditionalGenerator


class CondEBMStub(ConditionalGenerator):
    def __init__(self, num_breeds: int = 10, image_size: int = 128):
        super().__init__()
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.enabled = False
        # parâmetro dummy para o módulo ter state_dict
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def generate(
        self,
        breed_idx: torch.Tensor | int,
        n: int,
        seed: int | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "EBM pendente do material da disciplina; não incluído na matriz."
        )
