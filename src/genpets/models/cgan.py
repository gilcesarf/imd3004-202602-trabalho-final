"""cGAN convolucional condicionada por embedding de raça.

Adaptado de labs IMD3004 lab_3A Conditional DCGAN (one-hot -> embedding).
Suporta image_size divisível por 16 (64 ou 128).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from genpets.models.base import ConditionalGenerator


class CGANGenerator(nn.Module):
    def __init__(self, num_breeds: int = 10, z_dim: int = 64, embed_dim: int = 32, img_size: int = 128):
        super().__init__()
        if img_size % 16 != 0:
            raise ValueError("img_size deve ser divisível por 16")
        self.z_dim = z_dim
        self.spatial = img_size // 16
        self.embed = nn.Embedding(num_breeds, embed_dim)
        in_ch = z_dim + embed_dim
        self.fc = nn.Sequential(
            nn.Linear(in_ch, 256 * self.spatial * self.spatial),
            nn.ReLU(True),
        )
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Tanh(),
        )
        self.img_size = img_size

    def forward(self, z: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        e = self.embed(breed_idx)
        x = torch.cat([z, e], dim=1)
        x = self.fc(x).view(-1, 256, self.spatial, self.spatial)
        return self.net(x)


class CGANDiscriminator(nn.Module):
    """Discriminador condicional com projection (Miyato & Koyama)."""

    def __init__(self, num_breeds: int = 10, embed_dim: int = 32, img_size: int = 128):
        super().__init__()
        if img_size % 16 != 0:
            raise ValueError("img_size deve ser divisível por 16")
        spatial = img_size // 16
        feat_dim = 256 * spatial * spatial
        self.embed_dim = embed_dim
        self.embed = nn.Embedding(num_breeds, embed_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, True),
           
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),
        )
        self.psi = nn.Linear(feat_dim, 1)
        self.phi = nn.Linear(feat_dim, embed_dim)

    def forward(self, img: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        h = self.conv(img)
        h = h.view(h.size(0), -1)
        e = self.embed(breed_idx)
        # logit = psi(h) + <phi(h), Embed(y)>
        # Saida é um logit pois loop.py aplica BCEWithLogitsLoss, que ja aplica Sigmoide
        return self.psi(h) + (self.phi(h) * e).sum(dim=1, keepdim=True)


class ConditionalCGAN(ConditionalGenerator):
    def __init__(self, num_breeds: int = 10, z_dim: int = 64, image_size: int = 128):
        super().__init__()
        self.num_breeds = num_breeds
        self.image_size = image_size
        self.z_dim = z_dim
        self.G = CGANGenerator(num_breeds=num_breeds, z_dim=z_dim, img_size=image_size)
        self.D = CGANDiscriminator(num_breeds=num_breeds, img_size=image_size)

    def generate(
        self,
        breed_idx: torch.Tensor | int,
        n: int,
        seed: int | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        device = device or next(self.G.parameters()).device
        g = torch.Generator(device="cpu")
        if seed is not None:
            g.manual_seed(seed)
        z = torch.randn(n, self.z_dim, generator=g).to(device)
        if isinstance(breed_idx, int):
            b = torch.full((n,), breed_idx, dtype=torch.long, device=device)
        else:
            b = breed_idx.to(device)
            if b.ndim == 0:
                b = b.expand(n)
            elif b.numel() == 1:
                b = b.expand(n)
        self.G.eval()
        with torch.no_grad():
            return self.G(z, b)
