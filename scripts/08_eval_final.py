#!/usr/bin/env python3
"""Etapa 8: metricas de test (clasificador + generadores) y curvas."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from genpets.common.config import load_yaml
from genpets.common.device import resolve_device
from genpets.common.paths import assets_dir, configs_dir, repo_root, runs_dir
from genpets.data.dataset import FashionMNISTDataset, is_fashion_dataset
from genpets.eval.adherence import evaluate_classifier_split
from genpets.models.fashion_classifier import load_fashion_classifier
from genpets.train.stopctl import abort_if_stop_requested
from sklearn.metrics import accuracy_score, f1_score


def evaluate_fashion_classifier_split(checkpoint: Path, dataset_dir: Path, split: str, device=None) -> dict:
    device_t = resolve_device(device)
    model, meta = load_fashion_classifier(checkpoint, map_location=device_t)
    model.to(device_t)
    ds = FashionMNISTDataset(dataset_dir, split)
    loader = DataLoader(ds, batch_size=128, shuffle=False)
    preds = []
    ys = []
    with torch.inference_mode():
        for batch in loader:
            x = batch["image"].to(device_t)
            y = batch["class_idx"]
            preds.append(model(x).argmax(dim=1).cpu())
            ys.append(y)
    pred = torch.cat(preds).numpy()
    y_true = torch.cat(ys).numpy()
    return {
        "split": split,
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "classifier_meta": meta,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-breed", type=int, default=None)
    args = p.parse_args()

    abort_if_stop_requested("eval_final")

    cfg = load_yaml(args.config or configs_dir() / "experiment.yaml")
    dataset = Path(cfg["dataset"])
    fashion = cfg.get("dataset_id") == "fashion_mnist" or is_fashion_dataset(dataset)
    n_per = int(args.n_per_breed or cfg.get("n_per_breed_eval", 20))
    device = args.device or cfg.get("device")
    resolution = int(cfg.get("resolution", 32 if fashion else 128))

    if fashion:
        eval_root = runs_dir() / "fashion_mnist" / "eval_final"
        main_root = runs_dir() / "fashion_mnist" / "main"
        clf = assets_dir() / "weights" / "fashion_classifier_frozen.pt"
        clf_test = evaluate_fashion_classifier_split(clf, dataset, split="test", device=device)
    else:
        eval_root = runs_dir() / "eval_final"
        main_root = runs_dir() / "main"
        clf = assets_dir() / "weights" / "classifier_frozen.pt"
        clf_test = evaluate_classifier_split(clf, dataset, split="test", device=device)

    eval_root.mkdir(parents=True, exist_ok=True)
    (eval_root / "classifier_test.json").write_text(
        json.dumps(clf_test, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    rows = []
    for block_dir in sorted(main_root.glob("block_*")):
        complete_path = block_dir / "block_complete.json"
        if not complete_path.exists():
            continue
        complete = json.loads(complete_path.read_text())
        if not complete.get("complete"):
            continue
        b = int(block_dir.name.split("_")[1])
        for fam in cfg["families"]:
            ckpt = block_dir / fam / "best.pt"
            if not ckpt.exists():
                ckpt = block_dir / fam / "last.pt"
            out = eval_root / f"block_{b:02d}" / fam
            cmd = [
                sys.executable,
                str(repo_root() / "scripts" / "05_generate_eval.py"),
                "--family",
                fam,
                "--ckpt",
                str(ckpt),
                "--dataset",
                str(dataset),
                "--split-ref",
                "test",
                "--n-per-breed",
                str(n_per),
                "--out",
                str(out),
                "--classifier",
                str(clf),
                "--resolution",
                str(resolution),
            ]
            if device:
                cmd += ["--device", str(device)]
            subprocess.check_call(cmd)
            metrics = json.loads((out / "metrics.json").read_text())
            if fashion:
                rows.append(
                    {
                        "block": b,
                        "model": fam,
                        "frechet_fashion_clf": metrics["frechet"]["frechet_fashion_clf"],
                        "precision_fashion_clf": metrics["prdc"]["precision_fashion_clf"],
                        "recall_fashion_clf": metrics["prdc"]["recall_fashion_clf"],
                        "adherence_acc": metrics["adherence"]["accuracy"],
                        "adherence_f1": metrics["adherence"]["f1_macro"],
                    }
                )
            else:
                rows.append(
                    {
                        "block": b,
                        "model": fam,
                        "frechet_internal": metrics["frechet"]["frechet_internal"],
                        "precision": metrics["prdc"]["precision"],
                        "recall": metrics["prdc"]["recall"],
                        "adherence_acc": metrics["adherence"]["accuracy"],
                        "adherence_f1": metrics["adherence"]["f1_macro"],
                    }
                )
            hist = block_dir / fam / "history.csv"
            if hist.exists():
                subprocess.check_call(
                    [
                        sys.executable,
                        str(repo_root() / "scripts" / "plot_curves.py"),
                        "--history",
                        str(hist),
                        "--out",
                        str(out / "curves.png"),
                        "--title",
                        f"{fam} block{b}",
                    ]
                )

    df = pd.DataFrame(rows)
    df.to_csv(eval_root / "metrics_by_block_model.csv", index=False)
    summary = {
        "n_rows": len(df),
        "dataset_id": "fashion_mnist" if fashion else "pets",
        "classifier_test": clf_test,
        "note": (
            "Fashion: Frechet/PR via FashionCNN. "
            if fashion
            else "Interpretar Frechet interno junto con adherencia, precision y recall."
        ),
    }
    (eval_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(df.to_string(index=False) if len(df) else "sin filas")


if __name__ == "__main__":
    main()
