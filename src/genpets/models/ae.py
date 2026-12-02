"""Autoencoder convolucional com decoder condicionado + prior empírico por raça.

Adaptado de labs IMD3004 lab_7 AEs (ConvAE) com condicionamento acrescentado.
Suporta image_size divisível por 16 (64 ou 128).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tqdm import tqdm

from genpets.models.base import ConditionalGenerator


class ConvEncoder(nn.Module):
    def __init__(self, latent_dim: int = 64, image_size: int = 128):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError("image_size deve ser divisível por 16")
        spatial = image_size // 16
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(True),
            nn.Flatten(),
            nn.Linear(256 * spatial * spatial, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CondConvDecoder(nn.Module):
    def __init__(self, num_breeds: int, latent_dim: int = 64, embed_dim: int = 32, image_size: int = 128):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError("image_size deve ser divisível por 16")
        self.spatial = image_size // 16
        self.embed = nn.Embedding(num_breeds, embed_dim)
        self.fc = nn.Linear(latent_dim + embed_dim, 256 * self.spatial * self.spatial)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        e = self.embed(breed_idx)
        h = self.fc(torch.cat([z, e], dim=1)).view(-1, 256, self.spatial, self.spatial)
        return self.net(h)


class ConditionalAE(ConditionalGenerator):
    def __init__(self, num_breeds: int = 10, latent_dim: int = 64, image_size: int = 128):
        super().__init__()
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.encoder = ConvEncoder(latent_dim, image_size=image_size)
        self.decoder = CondConvDecoder(num_breeds, latent_dim, image_size=image_size)
        self.register_buffer("prior_mean", torch.zeros(num_breeds, latent_dim))
        self.register_buffer("prior_std", torch.ones(num_breeds, latent_dim))
        self.prior_fitted = False

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z, breed_idx)
        return recon, z

    @torch.no_grad()
    def fit_empirical_prior(self, loader, device: torch.device) -> None:
        """Prior empírico por classe (média/std de z) no loader completo, vetorizado."""
        sums = torch.zeros(self.num_breeds, self.latent_dim, device=device)
        sq = torch.zeros_like(sums)
        counts = torch.zeros(self.num_breeds, device=device)
        self.eval()
        for batch in tqdm(loader, desc="ae fit_prior", leave=False, dynamic_ncols=True):
            x = batch["image"].to(device)
            b = batch["breed_idx"].to(device).long()
            z = self.encoder(x)
            # scatter_add: mesmo resultado do loop por amostra, sem Python por pixel
            idx = b.unsqueeze(1).expand_as(z)
            sums.scatter_add_(0, idx, z)
            sq.scatter_add_(0, idx, z * z)
            counts.scatter_add_(0, b, torch.ones_like(b, dtype=counts.dtype))
        c = counts.clamp_min(1.0).unsqueeze(1)
        mean = sums / c
        var = (sq / c) - mean * mean
        std = torch.sqrt(var.clamp_min(1e-4)) + 1e-3
        self.prior_mean.copy_(mean)
        self.prior_std.copy_(std)
        self.prior_fitted = True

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
        eps = torch.randn(n, self.latent_dim, generator=g).to(device)
        mean = self.prior_mean[b]
        std = self.prior_std[b]
        z = mean + std * eps
        self.eval()
        with torch.no_grad():
            return self.decoder(z, b)
