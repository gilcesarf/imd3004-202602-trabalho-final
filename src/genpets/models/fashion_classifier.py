"""Classificador CNN leve para Fashion-MNIST (32x32 RGB).

Adaptado do extrator/classificador do lab_4 MPR (IMD3004): Conv 32->64->128
+ AdaptiveAvgPool + cabeça de 10 classes. Entrada alinhada ao protocolo pad+RGB.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm


class FashionCNN(nn.Module):
    """CNN 32x32x3 -> logits 10; features = vetor anterior à cabeça."""

    def __init__(self, num_classes: int = 10, feature_dim: int = 128):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.Linear(128, feature_dim),
            nn.ReLU(True),
        )
        self.head = nn.Linear(feature_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def uint8_to_tensor_batch(images_nhwc: np.ndarray) -> torch.Tensor:
    """NHWC uint8 RGB -> NCHW float [-1,1] (mesmo preprocessamento do dataset)."""
    x = torch.from_numpy(images_nhwc.astype(np.float32) / 255.0)
    x = x.permute(0, 3, 1, 2) * 2.0 - 1.0
    return x


class FashionFeatureExtractor(nn.Module):
    """Extrator congelável para Fréchet/PRDC (label frechet_fashion_clf)."""

    def __init__(self, model: FashionCNN):
        super().__init__()
        self.model = model
        self.feature_layer = "proj"
        self.label = "frechet_fashion_clf"
        self.cfg = {
            "implementation": "genpets.models.fashion_classifier.FashionFeatureExtractor",
            "extractor": "FashionCNN.forward_features",
            "feature_layer": self.feature_layer,
            "feature_dim": model.feature_dim,
            "label": self.label,
            "preprocess": "uint8_rgb_to_[-1,1]_nchw",
        }

    @torch.inference_mode()
    def extract_from_uint8(
        self, images_nhwc: np.ndarray, device: torch.device, batch: int = 64
    ) -> np.ndarray:
        self.model.eval().to(device)
        feats = []
        indices = range(0, len(images_nhwc), batch)
        # tqdm só quando há vários batches (setup val / evals grandes)
        if len(images_nhwc) > batch:
            indices = tqdm(
                indices,
                desc="fashion features",
                leave=False,
                dynamic_ncols=True,
                total=(len(images_nhwc) + batch - 1) // batch,
            )
        for i in indices:
            chunk = images_nhwc[i : i + batch]
            # redimensiona para 32 se necessário
            resized = []
            for im in chunk:
                if im.shape[0] != 32 or im.shape[1] != 32:
                    pil = Image.fromarray(im.astype(np.uint8), mode="RGB").resize(
                        (32, 32), Image.Resampling.BILINEAR
                    )
                    resized.append(np.asarray(pil, dtype=np.uint8))
                else:
                    resized.append(im.astype(np.uint8))
            x = uint8_to_tensor_batch(np.stack(resized)).to(device)
            feats.append(self.model.forward_features(x).cpu().numpy())
        return np.concatenate(feats, axis=0)


def save_fashion_classifier(
    path: Path,
    model: FashionCNN,
    meta: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "feature_dim": model.feature_dim,
        "feature_layer": "proj",
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_fashion_classifier(path: Path, map_location=None) -> tuple[FashionCNN, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location or "cpu", weights_only=False)
    model = FashionCNN(
        num_classes=int(payload.get("num_classes", 10)),
        feature_dim=int(payload.get("feature_dim", 128)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload.get("meta") or {})
