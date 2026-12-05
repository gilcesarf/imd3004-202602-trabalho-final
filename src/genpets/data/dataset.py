"""Dataset PyTorch para imagens preparadas (pets segmentados ou Fashion-MNIST)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from genpets.common.config import load_yaml

BREED_NAMES = [
    "Bengal",
    "Birman",
    "Egyptian_Mau",
    "Ragdoll",
    "Siamese",
    "american_bulldog",
    "basset_hound",
    "beagle",
    "boxer",
    "english_cocker_spaniel",
]
BREED_TO_IDX = {b: i for i, b in enumerate(BREED_NAMES)}
SPECIES_TO_IDX = {"cat": 0, "dog": 1}

FASHION_CLASS_NAMES = [
    "t_shirt_top",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle_boot",
]
FASHION_CLASS_TO_IDX = {c: i for i, c in enumerate(FASHION_CLASS_NAMES)}


def load_dataset_config(dataset_dir: str | Path) -> dict[str, Any]:
    """Carrega config.yaml do diretório preparado; {} se não existir."""
    path = Path(dataset_dir) / "config.yaml"
    if not path.exists():
        return {}
    return load_yaml(path)


def resolve_dataset_id(dataset_dir: str | Path) -> str:
    cfg = load_dataset_config(dataset_dir)
    if cfg.get("dataset_id"):
        return str(cfg["dataset_id"])
        # Heurística: pets segmentados não declaram dataset_id
    return "pets"


def resolve_class_names(dataset_dir: str | Path) -> list[str]:
    cfg = load_dataset_config(dataset_dir)
    names = cfg.get("class_names")
    if isinstance(names, list) and names:
        return [str(n) for n in names]
    ds_id = resolve_dataset_id(dataset_dir)
    if ds_id == "fashion_mnist":
        return list(FASHION_CLASS_NAMES)
    return list(BREED_NAMES)


def is_fashion_dataset(dataset_dir: str | Path) -> bool:
    return resolve_dataset_id(dataset_dir) == "fashion_mnist"


class SegmentedPetDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        eligible_only: bool = True,
        image_size: int | None = None,
    ):
        self.dataset_dir = Path(dataset_dir)
        man = pd.read_csv(self.dataset_dir / "manifest.csv")
        man = man[man["split"] == split].copy()
        if eligible_only:
            man = man[man["eligible"] == True]  # noqa: E712
        self.manifest = man.reset_index(drop=True)
        self.image_size = image_size
        self.class_names = list(BREED_NAMES)
        self.class_to_idx = dict(BREED_TO_IDX)

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        row = self.manifest.iloc[idx]
        path = self.dataset_dir / row["out_image"]
        img = Image.open(path).convert("RGB")
        if self.image_size is not None and img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # normalização para [-1, 1]
        tensor = torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0
        breed_idx = BREED_TO_IDX[row["breed"]]
        return {
            "image": tensor,
            "breed_idx": torch.tensor(breed_idx, dtype=torch.long),
            "class_idx": torch.tensor(breed_idx, dtype=torch.long),
            "species_idx": torch.tensor(SPECIES_TO_IDX[row["species"]], dtype=torch.long),
            "id": row["id"],
            "breed": row["breed"],
            "class_name": row["breed"],
        }


class FashionMNISTDataset(Dataset):
    """Imagens Fashion-MNIST preparadas (PNG RGB pad 32, norm [-1,1])."""

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        eligible_only: bool = True,
        image_size: int | None = None,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.cfg = load_dataset_config(self.dataset_dir)
        self.class_names = resolve_class_names(self.dataset_dir)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        man = pd.read_csv(self.dataset_dir / "manifest.csv")
        # Coluna de classe: "breed" (compat) ou "class"
        class_col = "breed" if "breed" in man.columns else "class"
        man = man[man["split"] == split].copy()
        if eligible_only and "eligible" in man.columns:
            man = man[man["eligible"] == True]  # noqa: E712
        self.manifest = man.reset_index(drop=True)
        self.class_col = class_col
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        row = self.manifest.iloc[idx]
        path = self.dataset_dir / row["out_image"]
        img = Image.open(path).convert("RGB")
        if self.image_size is not None and img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0
        name = str(row[self.class_col])
        class_idx = int(self.class_to_idx[name])
        return {
            "image": tensor,
            "breed_idx": torch.tensor(class_idx, dtype=torch.long),
            "class_idx": torch.tensor(class_idx, dtype=torch.long),
            "species_idx": torch.tensor(0, dtype=torch.long),
            "id": row["id"],
            "breed": name,
            "class_name": name,
        }


def build_dataset(
    dataset_dir: str | Path,
    split: str,
    eligible_only: bool = True,
    image_size: int | None = None,
) -> Dataset:
    if is_fashion_dataset(dataset_dir):
        return FashionMNISTDataset(dataset_dir, split, eligible_only=eligible_only, image_size=image_size)
    return SegmentedPetDataset(dataset_dir, split, eligible_only=eligible_only, image_size=image_size)


def tensor_to_rgb_uint8(
    t: torch.Tensor,
    *,
    value_range: str = "minus_one_one",
) -> np.ndarray:
    """Converte tensor CHW para HxWx3 uint8.

    value_range:
      - ``minus_one_one``: entrada em [-1,1] (protocolo Fashion / geradores).
      - ``zero_one``: entrada já em [0,1].
    Não inferir a escala com ``min()`` do tensor.
    """
    x = t.detach().cpu().float()
    if value_range == "minus_one_one":
        x = (x + 1.0) / 2.0
    elif value_range == "zero_one":
        pass
    else:
        raise ValueError(f"value_range desconhecido: {value_range!r}")
    x = x.clamp(0, 1)
    if x.ndim == 3:
        x = x.permute(1, 2, 0)
    return (x.numpy() * 255.0).round().astype(np.uint8)
