#!/usr/bin/env python3
"""Compara treinamento contínuo vs interrompido+retomado (mesma config)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from genpets.common.paths import data_dir, runs_dir
from genpets.data.dataset import is_fashion_dataset, load_dataset_config
from genpets.train.loop import train_family


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--family", default="ae")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--dataset", default=None)
    p.add_argument("--resolution", type=int, default=None)
    args = p.parse_args()

    dataset = args.dataset or str(data_dir() / "segmentado_128_v1")
    if args.resolution is not None:
        image_size = args.resolution
    elif is_fashion_dataset(dataset):
        image_size = int(load_dataset_config(dataset).get("resolution", 32))
    else:
        image_size = 128

    if is_fashion_dataset(dataset):
        base = runs_dir() / "fashion_mnist" / "resume_test" / args.family
    else:
        base = runs_dir() / "resume_test" / args.family
    if base.exists():
        shutil.rmtree(base)
    cont = base / "continuous"
    part = base / "interrupted"

        # contínuo
    s1 = train_family(
        args.family,
        dataset,
        cont,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        resume=False,
        image_size=image_size,
    )
    h1 = pd.read_csv(cont / "history.csv")

        # parcial: epochs-1 e depois retoma até o total
    s2a = train_family(
        args.family,
        dataset,
        part,
        epochs=max(1, args.epochs - 1),
        batch_size=args.batch_size,
        seed=args.seed,
        resume=False,
        image_size=image_size,
    )
    s2b = train_family(
        args.family,
        dataset,
        part,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        resume=True,
        image_size=image_size,
    )
    h2 = pd.read_csv(part / "history.csv")

    # histórico sem épocas duplicadas
    dup = h2["epoch"].duplicated().any()
    report = {
        "continuous": s1,
        "interrupted_phase1": s2a,
        "interrupted_phase2": s2b,
        "history_epochs_continuous": h1["epoch"].tolist(),
        "history_epochs_resumed": h2["epoch"].tolist(),
        "duplicate_epochs_in_resumed_history": bool(dup),
        "same_n_epochs": len(h1) == len(h2) == args.epochs,
        "ok": (not dup) and len(h2) == args.epochs,
    }
    (base / "resume_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
