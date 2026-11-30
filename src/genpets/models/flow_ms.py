"""RealNVP multi-scale condicional (familia ``flow_ms``).

Melhorias vs ``flow`` legado:
- mascara checkerboard (espacial) alem de acoplamento por canais
- piramide multi-scale com squeeze / unsqueeze e factor-out
- conditioner mais largo (hidden configuravel, padrao 128)
- mais acoplamentos por escala
- embedding de classe maior (padrao 32)

Nao altera ``models/flow.py``.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn

from genpets.models.base import ConditionalGenerator


def squeeze2x2(x: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (B,4C,H/2,W/2); logdet = 0."""
    b, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError(f"squeeze exige H,W pares; got {h}x{w}")
    x = x.view(b, c, h // 2, 2, w // 2, 2)
    x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
    return x.view(b, c * 4, h // 2, w // 2)


def unsqueeze2x2(x: torch.Tensor) -> torch.Tensor:
    """Inverso de squeeze2x2."""
    b, c, h, w = x.shape
    if c % 4:
        raise ValueError(f"unsqueeze exige C multiplo de 4; got {c}")
    x = x.view(b, c // 4, 2, 2, h, w)
    x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
    return x.view(b, c // 4, h * 2, w * 2)


def math_log_2pi(z: torch.Tensor) -> torch.Tensor:
    return z.new_tensor(2.0 * math.pi).log().expand_as(z)


class Conditioner(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, breed_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + breed_dim, hidden, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(hidden, out_ch * 2, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([x, breed_map], dim=1))
        log_s, t = h.chunk(2, dim=1)
        log_s = torch.tanh(log_s) * 2.0
        return log_s, t


class ChannelCoupling(nn.Module):
    """Acoplamento afim partindo canais (metade fixa / metade transformada)."""

    def __init__(self, channels: int, breed_dim: int, hidden: int, mask_even: bool):
        super().__init__()
        self.mask_even = mask_even
        c_a = (channels + 1) // 2 if mask_even else channels // 2
        c_b = channels - c_a
        self.c_a = c_a
        self.cond = Conditioner(c_a, c_b, breed_dim, hidden=hidden)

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


class CheckerboardCoupling(nn.Module):
    """Acoplamento afim com mascara espacial tipo tabuleiro."""

    def __init__(self, channels: int, breed_dim: int, hidden: int, even_sum: bool):
        super().__init__()
        self.even_sum = even_sum
        self.cond = Conditioner(channels, channels, breed_dim, hidden=hidden)

    def _mask(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        yy, xx = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        mask = ((yy + xx) % 2 == 0).to(dtype=dtype)
        if not self.even_sum:
            mask = 1.0 - mask
        return mask.view(1, 1, h, w)

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor, reverse: bool = False):
        mask = self._mask(x.size(2), x.size(3), x.device, x.dtype)
        x_id = x * mask
        log_s, t = self.cond(x_id, breed_map)
        inv = 1.0 - mask
        if not reverse:
            y = x_id + inv * (x * torch.exp(log_s) + t)
            logdet = (log_s * inv).flatten(1).sum(dim=1)
            return y, logdet
        y = x_id + inv * ((x - t) * torch.exp(-log_s))
        logdet = -(log_s * inv).flatten(1).sum(dim=1)
        return y, logdet


class FlowStep(nn.Module):
    """Um passo: checkerboard + channel coupling (2 acoplamentos)."""

    def __init__(self, channels: int, breed_dim: int, hidden: int, step_idx: int):
        super().__init__()
        self.cb = CheckerboardCoupling(
            channels, breed_dim, hidden, even_sum=(step_idx % 2 == 0)
        )
        self.ch = ChannelCoupling(
            channels, breed_dim, hidden, mask_even=(step_idx % 2 == 0)
        )

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor, reverse: bool = False):
        logdet = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        if not reverse:
            x, ld = self.cb(x, breed_map, reverse=False)
            logdet = logdet + ld
            x, ld = self.ch(x, breed_map, reverse=False)
            logdet = logdet + ld
            return x, logdet
        x, ld = self.ch(x, breed_map, reverse=True)
        logdet = logdet + ld
        x, ld = self.cb(x, breed_map, reverse=True)
        logdet = logdet + ld
        return x, logdet


class ScaleBlock(nn.Module):
    """Blocos de FlowStep numa resolucao; opcionalmente squeeze no inicio."""

    def __init__(
        self,
        channels: int,
        breed_dim: int,
        hidden: int,
        n_steps: int,
        do_squeeze: bool,
    ):
        super().__init__()
        self.do_squeeze = do_squeeze
        in_ch = channels * 4 if do_squeeze else channels
        self.steps = nn.ModuleList(
            [FlowStep(in_ch, breed_dim, hidden, i) for i in range(n_steps)]
        )
        self.out_channels = in_ch

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor, reverse: bool = False):
        logdet = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        if not reverse:
            if self.do_squeeze:
                x = squeeze2x2(x)
                breed_map = squeeze2x2(breed_map)
            for step in self.steps:
                x, ld = step(x, breed_map, reverse=False)
                logdet = logdet + ld
            return x, breed_map, logdet
        for step in reversed(self.steps):
            x, ld = step(x, breed_map, reverse=True)
            logdet = logdet + ld
        if self.do_squeeze:
            x = unsqueeze2x2(x)
            breed_map = unsqueeze2x2(breed_map)
        return x, breed_map, logdet


class CondRealNVPMS(ConditionalGenerator):
    """RealNVP multi-scale condicional para imagens (padrao 32x32 Fashion)."""

    def __init__(
        self,
        num_breeds: int = 10,
        image_size: int = 32,
        embed_dim: int = 32,
        hidden: int = 128,
        n_scales: int = 3,
        couplings_per_scale: int = 4,
    ):
        super().__init__()
        if image_size % (2 ** (n_scales - 1)) != 0:
            raise ValueError(
                f"image_size={image_size} incompativel com n_scales={n_scales} (precisa divisivel por {2 ** (n_scales - 1)})"
            )
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.embed_dim = int(embed_dim)
        self.hidden = int(hidden)
        self.n_scales = int(n_scales)
        self.couplings_per_scale = int(couplings_per_scale)
        # couplings_per_scale = numero de FlowStep (cada um = checkerboard + channel)
        self.embed = nn.Embedding(num_breeds, self.embed_dim)
        self.scales = self._build_scales()
        self._z_channel_plan = self._compute_z_plan()

    def _build_scales(self) -> nn.ModuleList:
        """Escala 0..n-2: squeeze + steps + factor-out; ultima: so steps."""
        blocks: List[ScaleBlock] = []
        ch = 3
        breed_ch = self.embed_dim
        for s in range(self.n_scales):
            do_squeeze = s < self.n_scales - 1
            breed_dim_block = breed_ch * 4 if do_squeeze else breed_ch
            block = ScaleBlock(
                channels=ch,
                breed_dim=breed_dim_block,
                hidden=self.hidden,
                n_steps=self.couplings_per_scale,
                do_squeeze=do_squeeze,
            )
            blocks.append(block)
            if do_squeeze:
                breed_ch = breed_ch * 4
            ch = block.out_channels
            if s < self.n_scales - 1:
                if ch % 2 != 0:
                    raise ValueError(f"factor-out exige canais pares; got {ch} no scale {s}")
                ch = ch // 2
        return nn.ModuleList(blocks)

    def _compute_z_plan(self) -> List[Tuple[int, int, int]]:
        """Lista de (C,H,W) de cada fator z (factor-outs + latente final)."""
        plan: List[Tuple[int, int, int]] = []
        c, h, w = 3, self.image_size, self.image_size
        for s in range(self.n_scales):
            if s < self.n_scales - 1:
                c, h, w = c * 4, h // 2, w // 2
                plan.append((c // 2, h, w))
                c = c // 2
            else:
                plan.append((c, h, w))
        return plan

    def _breed_map(self, breed_idx: torch.Tensor, h: int, w: int) -> torch.Tensor:
        e = self.embed(breed_idx)
        return e.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor, reverse: bool = False):
        if not reverse:
            return self._forward(x, breed_idx)
        return self._reverse(x, breed_idx)

    def _forward(self, x: torch.Tensor, breed_idx: torch.Tensor):
        logdet = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        bmap = self._breed_map(breed_idx, x.size(2), x.size(3))
        zs: List[torch.Tensor] = []
        h = x
        for s, block in enumerate(self.scales):
            h, bmap, ld = block(h, bmap, reverse=False)
            logdet = logdet + ld
            if s < self.n_scales - 1:
                z_part, h = h.chunk(2, dim=1)
                zs.append(z_part)
        zs.append(h)
        z = self._pack_zs(zs)
        return z, logdet

    def _reverse(self, z: torch.Tensor, breed_idx: torch.Tensor):
        zs = self._unpack_zs(z)
        logdet = torch.zeros(z.size(0), device=z.device, dtype=z.dtype)
        h = zs[-1]
        bmap = self._breed_map(breed_idx, self.image_size, self.image_size)
        for _ in range(self.n_scales - 1):
            bmap = squeeze2x2(bmap)

        for s in reversed(range(self.n_scales)):
            block = self.scales[s]
            if s < self.n_scales - 1:
                h = torch.cat([zs[s], h], dim=1)
            h, bmap, ld = block(h, bmap, reverse=True)
            logdet = logdet + ld
        return h, logdet

    def _pack_zs(self, zs: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat([z.reshape(z.size(0), -1) for z in zs], dim=1)

    def _unpack_zs(self, z_flat: torch.Tensor) -> List[torch.Tensor]:
        b = z_flat.size(0)
        outs: List[torch.Tensor] = []
        offset = 0
        for c, h, w in self._z_channel_plan:
            n = c * h * w
            part = z_flat[:, offset : offset + n].view(b, c, h, w)
            outs.append(part)
            offset += n
        if offset != z_flat.size(1):
            raise ValueError(
                f"z flat size {z_flat.size(1)} != esperado {offset} (plan={self._z_channel_plan})"
            )
        return outs

    def latent_dim(self) -> int:
        return sum(c * h * w for c, h, w in self._z_channel_plan)

    def nll(self, x: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        x01 = (x + 1.0) * 0.5
        noise = torch.rand_like(x01) / 255.0
        x_deq = (x01 + noise).clamp(0, 1) * 2.0 - 1.0
        z, logdet = self._forward(x_deq, breed_idx)
        log_pz = -0.5 * (z.pow(2) + math_log_2pi(z)).sum(dim=1)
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
        z = torch.randn(n, self.latent_dim(), generator=g).to(device)
        self.eval()
        with torch.no_grad():
            x, _ = self._reverse(z, b)
        return x.clamp(-1, 1)
