"""VAE condicional. Adaptado de labs IMD3004 lab_8 VAEs.

Suporta image_size divisível por 16 (64 ou 128).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from genpets.models.base import ConditionalGenerator


class CondVAE(ConditionalGenerator):
    def __init__(self, num_breeds: int = 10, latent_dim: int = 64, embed_dim: int = 32, image_size: int = 128):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError("image_size deve ser divisível por 16")
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.spatial = image_size // 16
        self.embed_enc = nn.Embedding(num_breeds, embed_dim)
        self.embed_dec = nn.Embedding(num_breeds, embed_dim)
        self.enc_conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(True),
            nn.Flatten(),
        )
        flat = 256 * self.spatial * self.spatial
        self.fc_mu = nn.Linear(flat + embed_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat + embed_dim, latent_dim)
        self.fc_dec = nn.Linear(latent_dim + embed_dim, flat)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor, breed_idx: torch.Tensor):
        h = self.enc_conv(x)
        e = self.embed_enc(breed_idx)
        h = torch.cat([h, e], dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        e = self.embed_dec(breed_idx)
        h = self.fc_dec(torch.cat([z, e], dim=1)).view(-1, 256, self.spatial, self.spatial)
        return self.dec_conv(h)

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor):
        mu, logvar = self.encode(x, breed_idx)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, breed_idx)
        return recon, mu, logvar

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
        z = torch.randn(n, self.latent_dim, generator=g).to(device)
        self.eval()
        with torch.no_grad():
            return self.decode(z, b)


def vae_loss(recon, x, mu, logvar, beta: float = 1.0):
    recon_loss = nn.functional.mse_loss(recon, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon_loss + beta * kl
    return total, recon_loss.detach(), kl.detach()
