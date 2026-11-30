"""DDPM condicional simplificado (U-Net pequena + embedding de raza).

Inspirado en labs IMD3004 labs 9/10 (scheduler + proceso reverso).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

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


class CondUNetSmall(nn.Module):
    def __init__(self, num_breeds: int, base: int = 32, time_dim: int = 64, embed_dim: int = 32):
        super().__init__()
        self.time_mlp = nn.Sequential(SinusoidalTimeEmb(time_dim), nn.Linear(time_dim, time_dim), nn.SiLU())
        self.breed_emb = nn.Embedding(num_breeds, embed_dim)
        self.cond = nn.Linear(time_dim + embed_dim, base)
        self.down1 = nn.Sequential(nn.Conv2d(3, base, 3, 1, 1), nn.SiLU())
        self.down2 = nn.Sequential(nn.Conv2d(base, base * 2, 4, 2, 1), nn.SiLU())
        self.down3 = nn.Sequential(nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.SiLU())
        self.mid = nn.Sequential(nn.Conv2d(base * 4, base * 4, 3, 1, 1), nn.SiLU())
        self.up2 = nn.Sequential(nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1), nn.SiLU())
        self.up1 = nn.Sequential(nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.SiLU())
        self.out = nn.Conv2d(base, 3, 3, 1, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        te = self.time_mlp(t)
        be = self.breed_emb(breed_idx)
        cond = self.cond(torch.cat([te, be], dim=1)).unsqueeze(-1).unsqueeze(-1)
        h1 = self.down1(x) + cond
        h2 = self.down2(h1)
        h3 = self.down3(h2)
        h = self.mid(h3)
        h = self.up2(h)
        h = self.up1(h)
        return self.out(h)


class CondDDPM(ConditionalGenerator):
    def __init__(
        self,
        num_breeds: int = 10,
        image_size: int = 128,
        timesteps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.timesteps = timesteps
        self.unet = CondUNetSmall(num_breeds)
        betas = torch.linspace(beta_start, beta_end, timesteps)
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
    def p_sample(self, xt: torch.Tensor, t: int, breed_idx: torch.Tensor) -> torch.Tensor:
        b = xt.size(0)
        t_tensor = torch.full((b,), t, device=xt.device, dtype=torch.long)
        pred_noise = self.unet(xt, t_tensor, breed_idx)
        beta = self.betas[t]
        alpha = self.alphas[t]
        ab = self.alpha_bar[t]
        mean = (1.0 / torch.sqrt(alpha)) * (xt - (beta / torch.sqrt(1.0 - ab)) * pred_noise)
        if t == 0:
            return mean
        noise = torch.randn_like(xt)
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
        for t in reversed(range(self.timesteps)):
            x = self.p_sample(x, t, b)
        return x.clamp(-1, 1)
