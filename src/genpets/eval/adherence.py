"""Aderência a raça com classificador congelado."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torchvision import transforms

from genpets.common.device import resolve_device
from genpets.data.dataset import BREED_NAMES, SPECIES_TO_IDX
from genpets.models.classifier import load_classifier_checkpoint

IMAGENET_TF = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


@torch.inference_mode()
def predict_breeds(
    model,
    images_uint8: np.ndarray,
    device: torch.device,
    batch: int = 32,
) -> np.ndarray:
    _, breed = predict_species_and_breeds(model, images_uint8, device, batch=batch)
    return breed


@torch.inference_mode()
def predict_species_and_breeds(
    model,
    images_uint8: np.ndarray,
    device: torch.device,
    batch: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Prediz espécie e raça em um único passe (necessário em MPS: sem autograd)."""
    model.eval().to(device)
    species_preds: list[np.ndarray] = []
    breed_preds: list[np.ndarray] = []
    for i in range(0, len(images_uint8), batch):
        chunk = images_uint8[i : i + batch]
        tensors = []
        for im in chunk:
            pil = Image.fromarray(im.astype(np.uint8), mode="RGB")
            tensors.append(IMAGENET_TF(pil))
        x = torch.stack(tensors).to(device)
        sp, breed_logits = model(x)
        species_preds.append(sp.argmax(dim=1).cpu().numpy())
        breed_preds.append(breed_logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(species_preds, axis=0), np.concatenate(breed_preds, axis=0)


def adherence_report(
    requested_breed_idx: np.ndarray,
    predicted_breed_idx: np.ndarray,
    class_names: list[str] | None = None,
) -> dict:
    names = list(class_names) if class_names is not None else list(BREED_NAMES)
    acc = accuracy_score(requested_breed_idx, predicted_breed_idx)
    f1 = f1_score(requested_breed_idx, predicted_breed_idx, average="macro", zero_division=0)
    cm = confusion_matrix(requested_breed_idx, predicted_breed_idx, labels=list(range(len(names))))
    per_class = {}
    for i, name in enumerate(names):
        mask = requested_breed_idx == i
        if mask.sum() == 0:
            per_class[name] = None
        else:
            per_class[name] = float((predicted_breed_idx[mask] == i).mean())
    return {
        "accuracy": float(acc),
        "f1_macro": float(f1),
        "per_breed": per_class,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "breed_names": names,
        "class_names": names,
    }


@torch.inference_mode()
def predict_fashion_classes(
    model,
    images_uint8: np.ndarray,
    device: torch.device,
    batch: int = 64,
) -> np.ndarray:
    """Prediz classe Fashion com FashionCNN (entrada uint8 RGB -> [-1,1])."""
    from genpets.models.fashion_classifier import uint8_to_tensor_batch

    model.eval().to(device)
    preds: list[np.ndarray] = []
    for i in range(0, len(images_uint8), batch):
        chunk = images_uint8[i : i + batch]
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
        preds.append(model(x).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def evaluate_classifier_split(
    checkpoint: Path,
    dataset_dir: Path,
    split: str,
    device: str | None = None,
) -> dict:
    """Avalia classificador em imagens segmentadas elegíveis de um split."""
    import pandas as pd

    device_t = resolve_device(device)
    model = load_classifier_checkpoint(checkpoint, map_location=device_t)
    man = pd.read_csv(dataset_dir / "manifest.csv")
    man = man[(man["split"] == split) & (man["eligible"] == True)]  # noqa: E712
    images = []
    y_breed = []
    y_species = []
    for _, r in man.iterrows():
        img = np.asarray(Image.open(dataset_dir / r["out_image"]).convert("RGB"))
        images.append(img)
        y_breed.append(BREED_NAMES.index(r["breed"]))
        y_species.append(SPECIES_TO_IDX[r["species"]])
    images_np = np.stack(images)
    pred_species, pred_breed = predict_species_and_breeds(model, images_np, device_t)
    y_breed_a = np.array(y_breed)
    y_species_a = np.array(y_species)
    return {
        "split": split,
        "n": int(len(y_breed_a)),
        "breed_accuracy": float(accuracy_score(y_breed_a, pred_breed)),
        "breed_f1_macro": float(f1_score(y_breed_a, pred_breed, average="macro", zero_division=0)),
        "species_accuracy": float(accuracy_score(y_species_a, pred_species)),
        "breed_confusion": confusion_matrix(y_breed_a, pred_breed, labels=list(range(10))).tolist(),
        "species_confusion": confusion_matrix(y_species_a, pred_species, labels=[0, 1]).tolist(),
    }
