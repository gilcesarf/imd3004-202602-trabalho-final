#!/usr/bin/env python3
"""Gera curvas train/val a partir de history.csv (sem épocas duplicadas)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--history", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="")
    p.add_argument(
        "--metric",
        default=None,
        help="Se indicado, só essa coluna (ex. val_frechet_fashion_clf)",
    )
    p.add_argument(
        "--best-epoch",
        type=int,
        default=None,
        help="Marca a época do best.pt na curva Fréchet",
    )
    args = p.parse_args()

    df = pd.read_csv(args.history)
    if "epoch" not in df.columns:
        raise SystemExit("history sem coluna epoch")
    df = df.drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch")

    if args.metric:
        if args.metric not in df.columns:
            raise SystemExit(f"columna ausente: {args.metric}")
        sub = df[["epoch", args.metric]].dropna(subset=[args.metric])
        fig, ax = plt.subplots(figsize=(8, 4))
        if sub.empty:
            ax.set_title(args.title or f"{args.metric} (sem pontos)")
        else:
            ax.plot(sub["epoch"], sub[args.metric], marker="o", linestyle="-", label=args.metric)
            if args.best_epoch is not None:
                hit = sub[sub["epoch"] == int(args.best_epoch)]
                if not hit.empty:
                    ax.scatter(
                        hit["epoch"],
                        hit[args.metric],
                        s=120,
                        c="red",
                        zorder=5,
                        label=f"best@ep{args.best_epoch}",
                    )
            ax.legend(fontsize=8)
        ax.set_xlabel("epoch")
        ax.set_ylabel(args.metric)
    else:
        metric_cols = [c for c in df.columns if c != "epoch"]
        fig, ax = plt.subplots(figsize=(8, 4))
        for c in metric_cols:
            ax.plot(df["epoch"], df[c], marker="o", label=c)
        ax.set_xlabel("epoch")
        ax.set_ylabel("metric")
        ax.legend(fontsize=8)

    ax.set_title(args.title or Path(args.history).parent.name)
    ax.grid(True, alpha=0.3)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
