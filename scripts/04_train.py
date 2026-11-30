#!/usr/bin/env python3
"""Entrena una familia generativa con retomada por epoca."""

from __future__ import annotations

import argparse
import json

from genpets.common.paths import data_dir, runs_dir
from genpets.train.loop import train_family


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--family", required=True, choices=["cgan", "ae", "vae", "ddpm", "flow"])
    p.add_argument("--dataset", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--device", default=None)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--timesteps", type=int, default=50, help="DDPM timesteps")
    args = p.parse_args()

    dataset = args.dataset or str(data_dir() / f"segmentado_{args.resolution}_v1")
    run_dir = args.run_dir or str(runs_dir() / "train" / args.family / f"seed{args.seed}")
    extra = {}
    if args.family == "ddpm":
        extra["timesteps"] = args.timesteps
    summary = train_family(
        args.family,
        dataset,
        run_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        resume=not args.no_resume,
        image_size=args.resolution,
        extra=extra,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
