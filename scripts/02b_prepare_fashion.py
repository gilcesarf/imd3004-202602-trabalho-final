#!/usr/bin/env python3
"""Prepara Fashion-MNIST (download oficial, val estratificada, PNG 32x32 RGB)."""

from __future__ import annotations

import argparse
import json

from genpets.common.paths import data_dir
from genpets.data.fashion import build_fashion_prepared


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", default=None, help="Raiz raw (default: data/fashion_mnist_raw)")
    p.add_argument("--out", default=None, help="Salida preparada (default: data/fashion_mnist_v1)")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-download", action="store_true")
    args = p.parse_args()

    raw = args.raw_root or str(data_dir() / "fashion_mnist_raw")
    out = args.out or str(data_dir() / "fashion_mnist_v1")
    cfg = build_fashion_prepared(
        raw,
        out,
        val_fraction=args.val_fraction,
        seed=args.seed,
        download=not args.no_download,
    )
    print(json.dumps(cfg, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
