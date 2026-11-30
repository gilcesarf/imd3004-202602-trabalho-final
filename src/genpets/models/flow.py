"""RealNVP condicional simplificado sobre imagen 64x64.

Adaptado de labs IMD3004 lab_11 NFs (acoplamientos afines) con condicion de raza
e imagenes (dequantizacion uniforme).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from genpets.models.base import ConditionalGenerator


class Conditioner(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, breed_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + breed_dim, hidden, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(hidden, out_ch * 2, 3, 1, 1),
        )
        self.out_ch = out_ch

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor):
        h = self.net(torch.cat([x, breed_map], dim=1))
        log_s, t = h.chunk(2, dim=1)
        log_s = torch.tanh(log_s) * 2.0
        return log_s, t


class AffineCoupling(nn.Module):
    def __init__(self, channels: int, breed_dim: int, mask_even: bool):
        super().__init__()
        self.mask_even = mask_even
        c_a = (channels + 1) // 2 if mask_even else channels // 2
        c_b = channels - c_a
        # transformamos la segunda mitad condicionada por la primera
        self.cond = Conditioner(c_a, c_b, breed_dim)
        self.c_a = c_a

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor, reverse: bool = False):
        xa, xb = x[:, : self.c_a], x[:, self.c_a :]
        log_s, t = self.cond(xa, breed_map)
        if not reverse:
            yb = xb * torch.exp(log_s) + t
            logdet = log_s.flatten(1).sum(dim=1)
            return torch.cat([xa, yb], dim=1), logdet
        xb = (xb - t) * torch.exp(-log_s)
        logdet = -log_s.flatten(1).sum(dim=1)
        return torch.cat([xa, xb], dim=1), logdet


class CondRealNVP(ConditionalGenerator):
    def __init__(self, num_breeds: int = 10, image_size: int = 128, embed_dim: int = 8, n_layers: int = 6):
        super().__init__()
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.n_layers = int(n_layers)
        self.embed = nn.Embedding(num_breeds, embed_dim)
        self.layers = nn.ModuleList(
            [AffineCoupling(3, embed_dim, mask_even=(i % 2 == 0)) for i in range(self.n_layers)]
        )

    def _breed_map(self, breed_idx: torch.Tensor, h: int, w: int) -> torch.Tensor:
        e = self.embed(breed_idx)  # B x E
        return e.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor, reverse: bool = False):
        # x en [-1,1]; dequantizacion solo en forward train
        bmap = self._breed_map(breed_idx, x.size(2), x.size(3))
        logdet_total = torch.zeros(x.size(0), device=x.device)
        if not reverse:
            for layer in self.layers:
                x, ld = layer(x, bmap, reverse=False)
                logdet_total = logdet_total + ld
            return x, logdet_total
        for layer in reversed(self.layers):
            x, ld = layer(x, bmap, reverse=True)
            logdet_total = logdet_total + ld
        return x, logdet_total

    def nll(self, x: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        # dequantizacion uniforme en [0,1] mapeado desde [-1,1]
        x01 = (x + 1.0) * 0.5
        noise = torch.rand_like(x01) / 255.0
        x_deq = (x01 + noise).clamp(0, 1) * 2.0 - 1.0
        z, logdet = self.forward(x_deq, breed_idx, reverse=False)
        log_pz = -0.5 * (z.pow(2) + math_log_2pi(z)).flatten(1).sum(dim=1)
        # jacobiano dequant aproximado ignorado (constante)
        return -(log_pz + logdet).mean()

    def generate(
        self,
        breed_idx: torch.Tensor | int,
        n: int,
        seed: int | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        device = device or next(self.parameters()).device
        g = torch.Generator(device="cpu")
        if seed is not None:
            g.manual_seed(seed)
        if isinstance(breed_idx, int):
            b = torch.full((n,), breed_idx, dtype=torch.long, device=device)
        else:
            b = breed_idx.to(device)
            if b.numel() == 1:
                b = b.expand(n)
        z = torch.randn(n, 3, self.image_size, self.image_size, generator=g).to(device)
        self.eval()
        with torch.no_grad():
            x, _ = self.forward(z, b, reverse=True)
        return x.clamp(-1, 1)


def math_log_2pi(z: torch.Tensor) -> torch.Tensor:
    return z.new_tensor(2.0 * 3.141592653589793).log().expand_as(z)
