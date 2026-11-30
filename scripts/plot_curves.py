#!/usr/bin/env python3
"""Genera curvas train/val desde history.csv (sin epocas duplicadas)."""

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
    args = p.parse_args()

    df = pd.read_csv(args.history)
    if "epoch" not in df.columns:
        raise SystemExit("history sin columna epoch")
    df = df.drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch")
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
