#!/usr/bin/env python3
"""Ajuste do classificador em imagens segmentadas (só train; seleção em val)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from genpets.common.device import resolve_device
from genpets.common.paths import assets_dir, data_dir, runs_dir
from genpets.data.dataset import BREED_NAMES, SPECIES_TO_IDX
from genpets.eval.adherence import evaluate_classifier_split
from genpets.models.classifier import build_classifier, load_classifier_checkpoint, save_classifier_checkpoint

TF = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class SegClsDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str):
        man = pd.read_csv(dataset_dir / "manifest.csv")
        self.rows = man[(man["split"] == split) & (man["eligible"] == True)].reset_index(drop=True)  # noqa: E712
        self.root = dataset_dir

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        img = Image.open(self.root / r["out_image"]).convert("RGB")
        x = TF(img)
        return x, BREED_NAMES.index(r["breed"]), SPECIES_TO_IDX[r["species"]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    dataset = Path(args.dataset or data_dir() / "segmentado_128_v1")
    device = resolve_device(args.device)
    init = Path(args.init or assets_dir() / "weights" / "classifier_frozen.pt")

    if init.exists():
        model = load_classifier_checkpoint(init, map_location=device)
    else:
        model = build_classifier(num_breeds=10, pretrained_backbone=True)
    model.to(device)

    train_loader = DataLoader(SegClsDataset(dataset, "train"), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SegClsDataset(dataset, "val"), batch_size=args.batch_size)

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-3)
    ce_b = nn.CrossEntropyLoss(label_smoothing=0.1)
    ce_s = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = float("inf")
    out = assets_dir() / "weights" / "classifier_frozen.pt"
    hist = []
    for epoch in range(args.epochs):
        model.train()
        tr = 0.0
        n = 0
        for x, yb, ys in train_loader:
            x, yb, ys = x.to(device), yb.to(device), ys.to(device)
            opt.zero_grad()
            sp, br = model(x)
            loss = 0.5 * ce_s(sp, ys) + 1.0 * ce_b(br, yb)
            loss.backward()
            opt.step()
            tr += float(loss.item())
            n += 1
        model.eval()
        va = 0.0
        m = 0
        with torch.no_grad():
            for x, yb, ys in val_loader:
                x, yb, ys = x.to(device), yb.to(device), ys.to(device)
                sp, br = model(x)
                loss = 0.5 * ce_s(sp, ys) + 1.0 * ce_b(br, yb)
                va += float(loss.item())
                m += 1
        row = {"epoch": epoch, "train_loss": tr / max(n, 1), "val_loss": va / max(m, 1)}
        hist.append(row)
        print(row)
        if row["val_loss"] < best:
            best = row["val_loss"]
            save_classifier_checkpoint(
                out,
                model,
                meta={"decision": "finetuned_on_segmented_train", "selected_on": "val", "best_val_loss": best},
            )

    report = evaluate_classifier_split(out, dataset, split="val", device=str(device))
    decision = {
        "checkpoint": str(out),
        "decision": "finetuned_segmented",
        "val_metrics": report,
        "history": hist,
        "note": "Métricas de teste adiadas para a etapa 8.",
    }
    ddir = runs_dir() / "classifier"
    ddir.mkdir(parents=True, exist_ok=True)
    (ddir / "decision_val.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"breed_f1_macro": report["breed_f1_macro"], "breed_accuracy": report["breed_accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
