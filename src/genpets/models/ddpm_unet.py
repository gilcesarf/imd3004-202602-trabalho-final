"""DDPM condicional com U-Net nivel A (skips + FiLM + base maior).

Família de treino: ``ddpm_unet`` (separada de ``ddpm`` legado / CondUNetSmall).
Padrão: T=1000, base=64, skips por concatenação, condicionamento time+classe
em cada residual (FiLM). Não altera ``models/ddpm.py``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from genpets.models.base import ConditionalGenerator


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    """Residual 3x3 com FiLM (scale/shift) a partir do vetor de condicao."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8):
        super().__init__()
        g1 = min(groups, in_ch)
        while in_ch % g1 != 0 and g1 > 1:
            g1 -= 1
        g2 = min(groups, out_ch)
        while out_ch % g2 != 0 and g2 > 1:
            g2 -= 1
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.cond = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond(cond).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CondUNetSkip(nn.Module):
    """U-Net com skips, FiLM por bloco e canais base configuraveis (padrao 64)."""

    def __init__(
        self,
        num_breeds: int,
        base: int = 64,
        time_dim: int = 128,
        embed_dim: int = 64,
    ):
        super().__init__()
        self.base = base
        cond_dim = time_dim
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.breed_emb = nn.Embedding(num_breeds, embed_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(time_dim + embed_dim, cond_dim),
            nn.SiLU(),
        )

        # 32x32 -> 16 -> 8 (Fashion); tambem serve em 64/128 com mais resolucao espacial
        c1, c2, c3 = base, base * 2, base * 4
        self.in_conv = nn.Conv2d(3, c1, 3, padding=1)
        self.down_res1 = ResBlock(c1, c1, cond_dim)
        self.down1 = Downsample(c1)
        self.down_res2 = ResBlock(c1, c2, cond_dim)
        self.down2 = Downsample(c2)
        self.down_res3 = ResBlock(c2, c3, cond_dim)

        self.mid1 = ResBlock(c3, c3, cond_dim)
        self.mid2 = ResBlock(c3, c3, cond_dim)

        self.up_res3 = ResBlock(c3 + c3, c2, cond_dim)
        self.up2 = Upsample(c2)
        self.up_res2 = ResBlock(c2 + c2, c1, cond_dim)
        self.up1 = Upsample(c1)
        self.up_res1 = ResBlock(c1 + c1, c1, cond_dim)
        self.out_norm = nn.GroupNorm(min(8, c1), c1)
        self.out_conv = nn.Conv2d(c1, 3, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        cond = self.cond_proj(torch.cat([self.time_mlp(t), self.breed_emb(breed_idx)], dim=1))

        h0 = self.in_conv(x)
        h1 = self.down_res1(h0, cond)  # full
        h2 = self.down_res2(self.down1(h1), cond)  # /2
        h3 = self.down_res3(self.down2(h2), cond)  # /4

        m = self.mid2(self.mid1(h3, cond), cond)

        u3 = self.up_res3(torch.cat([m, h3], dim=1), cond)
        u2 = self.up_res2(torch.cat([self.up2(u3), h2], dim=1), cond)
        u1 = self.up_res1(torch.cat([self.up1(u2), h1], dim=1), cond)
        return self.out_conv(F.silu(self.out_norm(u1)))


class CondDDPMUnet(ConditionalGenerator):
    """DDPM + CondUNetSkip. Default T=1000 (referencia Ho et al.)."""

    def __init__(
        self,
        num_breeds: int = 10,
        image_size: int = 128,
        timesteps: int = 1000,
        base: int = 64,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.timesteps = int(timesteps)
        self.base = int(base)
        self.unet = CondUNetSkip(num_breeds, base=self.base)
        betas = torch.linspace(beta_start, beta_end, self.timesteps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar[t].view(-1, 1, 1, 1)
        return torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise

    def p_losses(self, x0: torch.Tensor, breed_idx: torch.Tensor, t: torch.Tensor | None = None):
        b = x0.size(0)
        if t is None:
            t = torch.randint(0, self.timesteps, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred = self.unet(xt, t, breed_idx)
        loss = nn.functional.mse_loss(pred, noise)
        return loss, t

    @torch.no_grad()
    def p_sample(
        self,
        xt: torch.Tensor,
        t: int,
        breed_idx: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        b = xt.size(0)
        t_tensor = torch.full((b,), t, device=xt.device, dtype=torch.long)
        pred_noise = self.unet(xt, t_tensor, breed_idx)
        beta = self.betas[t]
        alpha = self.alphas[t]
        ab = self.alpha_bar[t]
        mean = (1.0 / torch.sqrt(alpha)) * (xt - (beta / torch.sqrt(1.0 - ab)) * pred_noise)
        if t == 0:
            return mean
        if generator is None:
            noise = torch.randn_like(xt)
        else:
            noise = torch.randn(xt.shape, generator=generator).to(xt.device)
        return mean + torch.sqrt(beta) * noise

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
        x = torch.randn(n, 3, self.image_size, self.image_size, generator=g).to(device)
        self.eval()
        for t in tqdm(
            range(self.timesteps - 1, -1, -1),
            desc="ddpm_unet sample",
            leave=False,
            dynamic_ncols=True,
        ):
            x = self.p_sample(x, t, b, generator=g)
        return x.clamp(-1, 1)
