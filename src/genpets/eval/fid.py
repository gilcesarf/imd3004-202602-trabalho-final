"""Distancia de Frechet interna con Inception-v3 (torchvision).

Si se usan pesos de clasificacion de torchvision, el resultado se reporta como
variante interna de la distancia de Frechet (no FID canonico de literatura).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import Inception_V3_Weights, inception_v3


@dataclass
class FrechetConfig:
    implementation: str = "genpets.eval.fid.InternalFrechetInceptionV3"
    extractor: str = "torchvision.inception_v3"
    weights: str = "Inception_V3_Weights.IMAGENET1K_V1"
    feature_layer: str = "avgpool_2048"
    preprocess: str = "Inception_V3_Weights.IMAGENET1K_V1.transforms()"
    label: str = "variante_interna_frechet"
    notes: str = (
        "Extraccion con Inception-v3 de clasificacion torchvision; "
        "no es el FID canonico basado en pesos FID oficiales."
    )


class InceptionFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        weights = Inception_V3_Weights.IMAGENET1K_V1
        self.weights_name = str(weights)
        self.model = inception_v3(weights=weights, transform_input=False)
        self.model.fc = nn.Identity()
        self.model.eval()
        self.preprocess = weights.transforms()
        self.cfg = FrechetConfig(weights=self.weights_name)

    @torch.inference_mode()
    def extract_from_uint8(self, images_nhwc: np.ndarray, device: torch.device, batch: int = 32) -> np.ndarray:
        """images_nhwc: uint8 RGB NHWC."""
        from PIL import Image

        feats = []
        self.model.to(device)
        for i in range(0, len(images_nhwc), batch):
            chunk = images_nhwc[i : i + batch]
            tensors = []
            for im in chunk:
                pil = Image.fromarray(im.astype(np.uint8), mode="RGB")
                tensors.append(self.preprocess(pil))
            x = torch.stack(tensors, dim=0).to(device)
            out = self.model(x)
            if isinstance(out, tuple):
                out = out[0]
            feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=0)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    from scipy import linalg

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def stats_from_features(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(feats, axis=0)
    sigma = np.cov(feats, rowvar=False)
    return mu, sigma


def frechet_from_features(real_f: np.ndarray, fake_f: np.ndarray) -> float:
    mu_r, sig_r = stats_from_features(real_f)
    mu_f, sig_f = stats_from_features(fake_f)
    return frechet_distance(mu_r, sig_r, mu_f, sig_f)


def compute_internal_frechet(
    real_uint8: np.ndarray,
    fake_uint8: np.ndarray,
    device: str | torch.device | None = None,
) -> dict:
    from genpets.common.device import resolve_device

    device = resolve_device(device)
    extractor = InceptionFeatureExtractor()
    real_f = extractor.extract_from_uint8(real_uint8, device)
    fake_f = extractor.extract_from_uint8(fake_uint8, device)
    value = frechet_from_features(real_f, fake_f)
    return {
        "frechet_internal": value,
        "n_real": int(len(real_uint8)),
        "n_fake": int(len(fake_uint8)),
        "feature_dim": int(real_f.shape[1]),
        "config": extractor.cfg.__dict__,
    }


def compute_frechet_from_uint8_extractor(
    real_uint8: np.ndarray,
    fake_uint8: np.ndarray,
    extractor,
    device: str | torch.device | None = None,
    metric_key: str = "frechet",
) -> dict:
    """Frechet generico sobre un extrator con extract_from_uint8."""
    from genpets.common.device import resolve_device

    device = resolve_device(device)
    real_f = extractor.extract_from_uint8(real_uint8, device)
    fake_f = extractor.extract_from_uint8(fake_uint8, device)
    value = frechet_from_features(real_f, fake_f)
    cfg = getattr(extractor, "cfg", {})
    if hasattr(cfg, "__dict__"):
        cfg = cfg.__dict__
    return {
        metric_key: value,
        "n_real": int(len(real_uint8)),
        "n_fake": int(len(fake_uint8)),
        "feature_dim": int(real_f.shape[1]),
        "real_features": real_f,
        "fake_features": fake_f,
        "config": dict(cfg),
    }
