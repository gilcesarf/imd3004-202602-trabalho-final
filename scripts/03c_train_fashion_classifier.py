#!/usr/bin/env python3
"""Entrena y congela el clasificador Fashion-MNIST (val para seleccion)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from genpets.common.device import resolve_device
from genpets.common.paths import assets_dir, data_dir, runs_dir
from genpets.data.dataset import FashionMNISTDataset, is_fashion_dataset
from genpets.models.fashion_classifier import FashionCNN, save_fashion_classifier
from genpets.train.seeds import set_seed


@torch.inference_mode()
def eval_accuracy(model: FashionCNN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["class_idx"].to(device)
        pred = model(x).argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return correct / max(total, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    dataset = Path(args.dataset or data_dir() / "fashion_mnist_v1")
    if not is_fashion_dataset(dataset):
        raise SystemExit(f"dataset no es fashion_mnist: {dataset}")

    set_seed(args.seed)
    device = resolve_device(args.device)
    out = Path(args.out or assets_dir() / "weights" / "fashion_classifier_frozen.pt")
    run_dir = runs_dir() / "fashion_mnist" / "classifier"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = FashionMNISTDataset(dataset, "train")
    val_ds = FashionMNISTDataset(dataset, "val")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = FashionCNN(num_classes=10).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    history = []
    best_acc = -1.0
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        loss_sum = n = 0
        for batch in tqdm(train_loader, desc=f"clf epoch {epoch}"):
            x = batch["image"].to(device)
            y = batch["class_idx"].to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            n += 1
        val_acc = eval_accuracy(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_sum / max(n, 1), "val_acc": val_acc}
        history.append(row)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(json.dumps(row))

    if best_state is not None:
        model.load_state_dict(best_state)

    meta = {
        "dataset": str(dataset),
        "seed": args.seed,
        "epochs": args.epochs,
        "val_acc": float(best_acc),
        "feature_layer": "proj",
        "feature_dim": model.feature_dim,
        "preprocess": "pad32_rgb_replicate_norm_[-1,1]",
        "selection": "best_val_acc",
        "test_reserved": True,
    }
    save_fashion_classifier(out, model, meta=meta)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "decision_val.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), **meta}, indent=2))


if __name__ == "__main__":
    main()
