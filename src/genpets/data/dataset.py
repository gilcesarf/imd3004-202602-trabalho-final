"""Dataset PyTorch para imagenes segmentadas elegibles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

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

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        row = self.manifest.iloc[idx]
        path = self.dataset_dir / row["out_image"]
        img = Image.open(path).convert("RGB")
        if self.image_size is not None and img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # normalizacion a [-1, 1]
        tensor = torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0
        breed_idx = BREED_TO_IDX[row["breed"]]
        return {
            "image": tensor,
            "breed_idx": torch.tensor(breed_idx, dtype=torch.long),
            "species_idx": torch.tensor(SPECIES_TO_IDX[row["species"]], dtype=torch.long),
            "id": row["id"],
            "breed": row["breed"],
        }


def tensor_to_rgb_uint8(t: torch.Tensor) -> np.ndarray:
    """Convierte tensor CHW en [-1,1] o [0,1] a HxWx3 uint8."""
    x = t.detach().cpu().float()
    if x.min() < 0:
        x = (x + 1.0) / 2.0
    x = x.clamp(0, 1)
    if x.ndim == 3:
        x = x.permute(1, 2, 0)
    return (x.numpy() * 255.0).round().astype(np.uint8)
