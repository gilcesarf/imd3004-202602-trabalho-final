"""RealNVP multi-scale condicional (família ``flow_ms``) — recipe alinhado a imagem.

Correções vs versão anterior:
- espaço logit + dequantização (suporte aberto, como RealNVP/Glow)
- zero-init da última conv de s/t (acoplamento ~ identidade no início)
- acoplamentos checkerboard em resolução nativa ANTES do primeiro squeeze
- ActNorm por canal
- acoplamentos alternados (checkerboard OU canal), sem dobrar custo por passo
- máscaras espaciais em cache
- paridade de máscara por tipo (cb/ch): alterna metade do tabuleiro e metade dos
  canais; com C par, ``mask_even=False`` transforma a primeira metade

Não altera ``models/flow.py``.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from genpets.models.base import ConditionalGenerator

LOGIT_ALPHA = 0.05


def squeeze2x2(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError(f"squeeze exige H,W pares; got {h}x{w}")
    x = x.view(b, c, h // 2, 2, w // 2, 2)
    x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
    return x.view(b, c * 4, h // 2, w // 2)


def unsqueeze2x2(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    if c % 4:
        raise ValueError(f"unsqueeze exige C multiplo de 4; got {c}")
    x = x.view(b, c // 4, 2, 2, h, w)
    x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
    return x.view(b, c // 4, h * 2, w * 2)


def math_log_2pi(z: torch.Tensor) -> torch.Tensor:
    return z.new_tensor(2.0 * math.pi).log().expand_as(z)


def images_to_logit(
    x: torch.Tensor, alpha: float = LOGIT_ALPHA, dequantize: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """[-1,1] -> logit; devolve (z, logdet) com logdet da mudanca de variaveis."""
    x01 = (x + 1.0) * 0.5
    if dequantize:
        x01 = (x01 * 255.0 + torch.rand_like(x01)) / 256.0
    x01 = x01.clamp(1e-4, 1.0 - 1e-4)
    y = alpha + (1.0 - alpha) * x01
    log_y = torch.log(y)
    log_1my = torch.log1p(-y)
    z = log_y - log_1my
    # d logit(y)/dx01 = (1-alpha) / (y (1-y))
    logdet = (
        math.log(1.0 - alpha) - log_y - log_1my
    ).flatten(1).sum(dim=1)
    # cadeia dx01/dx = 1/2
    logdet = logdet + math.log(0.5) * x01[0].numel()
    return z, logdet


def logit_to_images(z: torch.Tensor, alpha: float = LOGIT_ALPHA) -> torch.Tensor:
    """Inverso de images_to_logit (sem ruido de dequant)."""
    y = torch.sigmoid(z)
    x01 = (y - alpha) / (1.0 - alpha)
    x01 = x01.clamp(0.0, 1.0)
    return x01 * 2.0 - 1.0


class ActNorm(nn.Module):
    """Normalizacao afim invertivel por canal (init dependente dos dados)."""

    def __init__(self, channels: int):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def _init(self, x: torch.Tensor) -> None:
        mean = x.mean(dim=[0, 2, 3], keepdim=True)
        std = x.std(dim=[0, 2, 3], keepdim=True).clamp_min(1e-6)
        self.bias.data.copy_(-mean)
        self.log_scale.data.copy_(-std.log())
        self.initialized.fill_(True)

    def forward(self, x: torch.Tensor, reverse: bool = False):
        if not reverse and (not self.initialized) and self.training:
            self._init(x)
        if not reverse:
            y = (x + self.bias) * torch.exp(self.log_scale)
            logdet = self.log_scale.sum() * (x.size(2) * x.size(3))
            logdet = logdet.expand(x.size(0))
            return y, logdet
        y = x * torch.exp(-self.log_scale) - self.bias
        logdet = -self.log_scale.sum() * (x.size(2) * x.size(3))
        logdet = logdet.expand(x.size(0))
        return y, logdet


class Conditioner(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, breed_dim: int, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + breed_dim, hidden, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, out_ch * 2, 3, 1, 1),
        )
        # Zero-init: acoplamento ~ identidade no inicio (estabilidade)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([x, breed_map], dim=1))
        log_s, t = h.chunk(2, dim=1)
        log_s = torch.tanh(log_s) * 2.0
        return log_s, t


class ChannelCoupling(nn.Module):
    def __init__(self, channels: int, breed_dim: int, hidden: int, mask_even: bool):
        super().__init__()
        self.mask_even = mask_even
        # Com C impar, cortes distintos ja alternam as metades.
        # Com C par, c_a==c_b; mask_even=False troca qual metade e transformada.
        c_a = (channels + 1) // 2 if mask_even else channels // 2
        c_b = channels - c_a
        self.c_a = c_a
        self.c_b = c_b
        self.actnorm = ActNorm(channels)
        self.cond = Conditioner(c_a, c_b, breed_dim, hidden=hidden)

    def _split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Devolve (xa identidade, xb a transformar)."""
        if self.mask_even or self.c_a != self.c_b:
            return x[:, : self.c_a], x[:, self.c_a :]
        # C par e mask_even=False: transformar a primeira metade
        return x[:, self.c_a :], x[:, : self.c_a]

    def _merge(self, xa: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        if self.mask_even or self.c_a != self.c_b:
            return torch.cat([xa, yb], dim=1)
        return torch.cat([yb, xa], dim=1)

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor, reverse: bool = False):
        logdet = x.new_zeros(x.size(0))
        if not reverse:
            x, ld = self.actnorm(x, reverse=False)
            logdet = logdet + ld
            xa, xb = self._split(x)
            log_s, t = self.cond(xa, breed_map)
            yb = xb * torch.exp(log_s) + t
            logdet = logdet + log_s.flatten(1).sum(dim=1)
            return self._merge(xa, yb), logdet
        xa, xb = self._split(x)
        log_s, t = self.cond(xa, breed_map)
        xb = (xb - t) * torch.exp(-log_s)
        logdet = logdet - log_s.flatten(1).sum(dim=1)
        x = self._merge(xa, xb)
        x, ld = self.actnorm(x, reverse=True)
        logdet = logdet + ld
        return x, logdet


class CheckerboardCoupling(nn.Module):
    def __init__(self, channels: int, breed_dim: int, hidden: int, even_sum: bool):
        super().__init__()
        self.even_sum = even_sum
        self.actnorm = ActNorm(channels)
        self.cond = Conditioner(channels, channels, breed_dim, hidden=hidden)
        self._mask_cache: dict[tuple, torch.Tensor] = {}

    def _mask(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, device, dtype, self.even_sum)
        m = self._mask_cache.get(key)
        if m is None or m.device != device:
            yy, xx = torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing="ij",
            )
            mask = ((yy + xx) % 2 == 0).to(dtype=dtype)
            if not self.even_sum:
                mask = 1.0 - mask
            m = mask.view(1, 1, h, w)
            self._mask_cache[key] = m
        return m

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor, reverse: bool = False):
        logdet = x.new_zeros(x.size(0))
        if not reverse:
            x, ld = self.actnorm(x, reverse=False)
            logdet = logdet + ld
        mask = self._mask(x.size(2), x.size(3), x.device, x.dtype)
        inv = 1.0 - mask
        if not reverse:
            x_id = x * mask
            log_s, t = self.cond(x_id, breed_map)
            y = x_id + inv * (x * torch.exp(log_s) + t)
            logdet = logdet + (log_s * inv).flatten(1).sum(dim=1)
            return y, logdet
        x_id = x * mask
        log_s, t = self.cond(x_id, breed_map)
        y = x_id + inv * ((x - t) * torch.exp(-log_s))
        logdet = logdet - (log_s * inv).flatten(1).sum(dim=1)
        y, ld = self.actnorm(y, reverse=True)
        logdet = logdet + ld
        return y, logdet


def _make_coupling(
    kind: str, channels: int, breed_dim: int, hidden: int, idx: int
) -> nn.Module:
    # idx // 2: paridade entre camadas do MESMO tipo (cb0/cb1, ch0/ch1).
    # idx % 2 falhava: todos os cb (ou ch) da pilha compartilhavam a mesma metade.
    parity_even = (idx // 2) % 2 == 0
    if kind == "cb":
        return CheckerboardCoupling(channels, breed_dim, hidden, even_sum=parity_even)
    return ChannelCoupling(channels, breed_dim, hidden, mask_even=parity_even)


class CouplingStack(nn.Module):
    """Sequencia de acoplamentos alternados (cb, ch, cb, ch, ...)."""

    def __init__(
        self,
        channels: int,
        breed_dim: int,
        hidden: int,
        n_couplings: int,
        start_with: str = "cb",
    ):
        super().__init__()
        kinds = []
        k0 = start_with
        k1 = "ch" if start_with == "cb" else "cb"
        for i in range(n_couplings):
            kinds.append(k0 if i % 2 == 0 else k1)
        self.kinds = kinds
        self.layers = nn.ModuleList(
            [_make_coupling(k, channels, breed_dim, hidden, i) for i, k in enumerate(kinds)]
        )

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor, reverse: bool = False):
        logdet = x.new_zeros(x.size(0))
        layers = self.layers if not reverse else reversed(self.layers)
        for layer in layers:
            x, ld = layer(x, breed_map, reverse=reverse)
            logdet = logdet + ld
        return x, logdet


class ScaleBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        breed_dim: int,
        hidden: int,
        n_couplings: int,
        do_squeeze: bool,
        start_with: str = "cb",
    ):
        super().__init__()
        self.do_squeeze = do_squeeze
        in_ch = channels * 4 if do_squeeze else channels
        self.stack = CouplingStack(in_ch, breed_dim, hidden, n_couplings, start_with=start_with)
        self.out_channels = in_ch

    def forward(self, x: torch.Tensor, breed_map: torch.Tensor, reverse: bool = False):
        logdet = x.new_zeros(x.size(0))
        if not reverse:
            if self.do_squeeze:
                x = squeeze2x2(x)
                breed_map = squeeze2x2(breed_map)
            x, ld = self.stack(x, breed_map, reverse=False)
            logdet = logdet + ld
            return x, breed_map, logdet
        x, ld = self.stack(x, breed_map, reverse=True)
        logdet = logdet + ld
        if self.do_squeeze:
            x = unsqueeze2x2(x)
            breed_map = unsqueeze2x2(breed_map)
        return x, breed_map, logdet


class CondRealNVPMS(ConditionalGenerator):
    """RealNVP multi-scale + full-res + logit (padrao Fashion 32x32)."""

    def __init__(
        self,
        num_breeds: int = 10,
        image_size: int = 32,
        embed_dim: int = 32,
        hidden: int = 96,
        n_scales: int = 3,
        couplings_per_scale: int = 4,
        n_fullres_couplings: int = 4,
        logit_alpha: float = LOGIT_ALPHA,
    ):
        super().__init__()
        if image_size % (2 ** (n_scales - 1)) != 0:
            raise ValueError(
                f"image_size={image_size} incompativel com n_scales={n_scales}"
            )
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.embed_dim = int(embed_dim)
        self.hidden = int(hidden)
        self.n_scales = int(n_scales)
        self.couplings_per_scale = int(couplings_per_scale)
        self.n_fullres_couplings = int(n_fullres_couplings)
        self.logit_alpha = float(logit_alpha)
        self.embed = nn.Embedding(num_breeds, self.embed_dim)

        # Estagio full-res (antes de qualquer squeeze)
        self.fullres = CouplingStack(
            channels=3,
            breed_dim=self.embed_dim,
            hidden=self.hidden,
            n_couplings=self.n_fullres_couplings,
            start_with="cb",
        )
        self.scales = self._build_scales()
        self._z_channel_plan = self._compute_z_plan()

    def _build_scales(self) -> nn.ModuleList:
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
                n_couplings=self.couplings_per_scale,
                do_squeeze=do_squeeze,
                start_with="ch" if do_squeeze else "cb",
            )
            blocks.append(block)
            if do_squeeze:
                breed_ch = breed_ch * 4
            ch = block.out_channels
            if s < self.n_scales - 1:
                if ch % 2 != 0:
                    raise ValueError(f"factor-out exige canais pares; got {ch}")
                ch = ch // 2
        return nn.ModuleList(blocks)

    def _compute_z_plan(self) -> List[Tuple[int, int, int]]:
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

    def _forward_flow(self, x: torch.Tensor, breed_idx: torch.Tensor):
        """x ja no espaco logit."""
        logdet = x.new_zeros(x.size(0))
        bmap = self._breed_map(breed_idx, x.size(2), x.size(3))
        x, ld = self.fullres(x, bmap, reverse=False)
        logdet = logdet + ld
        zs: List[torch.Tensor] = []
        h = x
        for s, block in enumerate(self.scales):
            h, bmap, ld = block(h, bmap, reverse=False)
            logdet = logdet + ld
            if s < self.n_scales - 1:
                z_part, h = h.chunk(2, dim=1)
                zs.append(z_part)
        zs.append(h)
        return self._pack_zs(zs), logdet

    def _reverse_flow(self, z: torch.Tensor, breed_idx: torch.Tensor):
        zs = self._unpack_zs(z)
        logdet = z.new_zeros(z.size(0))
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
        # bmap full-res apos unsqueezes
        bmap = self._breed_map(breed_idx, self.image_size, self.image_size)
        h, ld = self.fullres(h, bmap, reverse=True)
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
            outs.append(z_flat[:, offset : offset + n].view(b, c, h, w))
            offset += n
        if offset != z_flat.size(1):
            raise ValueError(f"z flat {z_flat.size(1)} != esperado {offset}")
        return outs

    def latent_dim(self) -> int:
        return sum(c * h * w for c, h, w in self._z_channel_plan)

    def nll(self, x: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        x_logit, logdet_pre = images_to_logit(x, alpha=self.logit_alpha, dequantize=True)
        z, logdet_flow = self._forward_flow(x_logit, breed_idx)
        log_pz = -0.5 * (z.pow(2) + math_log_2pi(z)).sum(dim=1)
        return -(log_pz + logdet_flow + logdet_pre).mean()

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
            x_logit, _ = self._reverse_flow(z, b)
            x = logit_to_images(x_logit, alpha=self.logit_alpha)
        return x.clamp(-1, 1)
