#!/usr/bin/env python3
"""Treina uma família generativa com retomada por época."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genpets.common.paths import data_dir, runs_dir
from genpets.data.dataset import is_fashion_dataset
from genpets.train.fashion_protocol import resolve_fashion_families
from genpets.train.loop import default_family_extra, train_family


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--family",
        required=True,
        choices=[
            "cgan",
            "ae",
            "vae",
            "ddpm",
            "ddpm_unet",
            "flow",
            "flow_ms",
            "flow_ms_masks",
        ],
    )
    p.add_argument("--dataset", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--device", default=None)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="DDPM / ddpm_unet timesteps (default: 40 legado, 1000 ddpm_unet)",
    )
    p.add_argument("--base", type=int, default=64, help="Canais base da U-Net (ddpm_unet)")
    args = p.parse_args()

    if args.dataset:
        dataset = args.dataset
    elif args.resolution == 32:
        # Heurística Fashion: resolution 32 sem --dataset aponta para fashion preparado
        fashion = data_dir() / "fashion_mnist_v1"
        dataset = str(fashion if fashion.exists() else data_dir() / f"segmentado_{args.resolution}_v1")
    else:
        dataset = str(data_dir() / f"segmentado_{args.resolution}_v1")

    if args.run_dir:
        run_dir = args.run_dir
    elif is_fashion_dataset(dataset):
        run_dir = str(runs_dir() / "fashion_mnist" / "train" / args.family / f"seed{args.seed}")
    else:
        run_dir = str(runs_dir() / "train" / args.family / f"seed{args.seed}")

    # Fashion preparado já está em 32; pets usam resolution CLI
    fashion = is_fashion_dataset(dataset)
    image_size = 32 if fashion else args.resolution
    if fashion:
        resolve_fashion_families([args.family], fashion=True)

    extra = default_family_extra(args.family)
    if args.family in ("ddpm", "ddpm_unet") and args.timesteps is not None:
        extra["timesteps"] = args.timesteps
    if args.family == "ddpm_unet":
        extra["base"] = args.base
    summary = train_family(
        args.family,
        Path(dataset),
        Path(run_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        resume=not args.no_resume,
        image_size=image_size,
        extra=extra,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
