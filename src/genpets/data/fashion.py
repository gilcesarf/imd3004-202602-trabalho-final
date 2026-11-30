"""Preparacion reproducible de Fashion-MNIST (sin segmentacion).

Origen: torchvision.datasets.FashionMNIST (distribucion oficial).
Preprocess: pad 28->32, replicacion 1->3 canales, PNG uint8 RGB.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision import datasets

from genpets.common.config import save_yaml
from genpets.data.dataset import FASHION_CLASS_NAMES


def pad_gray_to_rgb32(arr28: np.ndarray) -> np.ndarray:
    """arr28: HxW uint8 -> 32x32x3 uint8 (pad 2 + replicate canales)."""
    if arr28.ndim != 2:
        raise ValueError(f"se espera HxW, got {arr28.shape}")
    pad = np.pad(arr28, ((2, 2), (2, 2)), mode="constant", constant_values=0)
    return np.stack([pad, pad, pad], axis=-1)


def build_fashion_prepared(
    raw_root: Path,
    out_dir: Path,
    *,
    val_fraction: float = 0.1,
    seed: int = 2026,
    download: bool = True,
) -> dict[str, Any]:
    """Descarga raw, separa val estratificada del train, escribe prepared."""
    raw_root = Path(raw_root)
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)

    train_full = datasets.FashionMNIST(root=str(raw_root), train=True, download=download)
    test_set = datasets.FashionMNIST(root=str(raw_root), train=False, download=download)

    n_train_full = len(train_full)
    labels = np.array([int(train_full.targets[i]) for i in range(n_train_full)])
    indices = np.arange(n_train_full)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(indices, labels))
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)

    split_indices = {
        "seed": seed,
        "val_fraction": val_fraction,
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_set)),
    }
    (out_dir / "split_indices.json").write_text(
        json.dumps(split_indices, indent=2), encoding="utf-8"
    )

    rows: list[dict[str, Any]] = []

    def write_sample(split: str, local_i: int, img_t, label: int, source_idx: int) -> None:
        arr = np.asarray(img_t, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr.squeeze()
        rgb = pad_gray_to_rgb32(arr)
        class_name = FASHION_CLASS_NAMES[label]
        stem = f"{split}_{source_idx:05d}_{class_name}"
        rel = f"images/{stem}.png"
        Image.fromarray(rgb, mode="RGB").save(out_dir / rel)
        rows.append(
            {
                "id": stem,
                "split": split,
                "breed": class_name,
                "class": class_name,
                "class_idx": int(label),
                "out_image": rel,
                "eligible": True,
                "source_index": int(source_idx),
            }
        )

    for i in train_idx:
        img, label = train_full[int(i)]
        # FashionMNIST sin transform -> PIL Image
        write_sample("train", int(i), img, int(label), int(i))
    for i in val_idx:
        img, label = train_full[int(i)]
        write_sample("val", int(i), img, int(label), int(i))
    for i in range(len(test_set)):
        img, label = test_set[i]
        write_sample("test", i, img, int(label), i)

    man = pd.DataFrame(rows)
    man.to_csv(out_dir / "manifest.csv", index=False)

    cfg = {
        "dataset_id": "fashion_mnist",
        "source": "torchvision.datasets.FashionMNIST",
        "raw_root": str(raw_root),
        "class_names": list(FASHION_CLASS_NAMES),
        "num_classes": len(FASHION_CLASS_NAMES),
        "resolution": 32,
        "native_resolution": 28,
        "pad_to": 32,
        "channels": 3,
        "channel_mode": "replicate_gray",
        "norm": [-1.0, 1.0],
        "segmentation": False,
        "val_fraction": val_fraction,
        "seed": seed,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_set)),
    }
    save_yaml(out_dir / "config.yaml", cfg)
    return cfg
