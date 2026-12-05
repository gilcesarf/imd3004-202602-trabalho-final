"""Vizinhos mais próximos no espaço de features (diagnóstico de memorização)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def nearest_neighbors(query_feats: np.ndarray, gallery_feats: np.ndarray, k: int = 5):
    # distâncias euclidianas
    # query: Q x D, gallery: G x D
    q2 = (query_feats**2).sum(axis=1, keepdims=True)
    g2 = (gallery_feats**2).sum(axis=1, keepdims=True).T
    dist = q2 + g2 - 2 * query_feats @ gallery_feats.T
    idx = np.argsort(dist, axis=1)[:, :k]
    vals = np.take_along_axis(dist, idx, axis=1)
    return idx, vals


def save_neighbor_panel(
    query_imgs: list[np.ndarray],
    neighbor_imgs: list[list[np.ndarray]],
    out_path: Path,
    titles: list[str] | None = None,
) -> None:
    n = len(query_imgs)
    k = len(neighbor_imgs[0]) if n else 0
    fig, axes = plt.subplots(n, k + 1, figsize=(2 * (k + 1), 2 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for i in range(n):
        axes[i, 0].imshow(query_imgs[i])
        axes[i, 0].set_title(titles[i] if titles else "query")
        axes[i, 0].axis("off")
        for j in range(k):
            axes[i, j + 1].imshow(neighbor_imgs[i][j])
            axes[i, j + 1].set_title(f"nn{j+1}")
            axes[i, j + 1].axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
