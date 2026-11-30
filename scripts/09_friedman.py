#!/usr/bin/env python3
"""Etapa 9: Friedman + Nemenyi sobre matriz Frechet interna."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from genpets.common.paths import runs_dir
from genpets.eval.friedman import run_friedman_nemenyi


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--metrics-csv",
        default=None,
        help="CSV con columnas block,model,frechet_internal",
    )
    args = p.parse_args()

    csv_path = Path(args.metrics_csv or runs_dir() / "eval_final" / "metrics_by_block_model.csv")
    out = runs_dir() / "stats"
    out.mkdir(parents=True, exist_ok=True)

    result = run_friedman_nemenyi(csv_path)
    (out / "friedman_nemenyi.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # diagrama de rangos medios
    models = result["models"]
    mean_ranks = np.array(result["mean_ranks"])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(models, mean_ranks)
    ax.set_xlabel("mean rank (lower better for FID/Frechet)")
    ax.set_title("Friedman mean ranks")
    if result.get("nemenyi"):
        ax.axvline(0, alpha=0)  # noop keep style simple
        ax.set_title(f"Friedman mean ranks (CD={result['nemenyi']['critical_difference']:.3f})")
    fig.tight_layout()
    fig.savefig(out / "mean_ranks.png", dpi=120)
    plt.close(fig)

    print(json.dumps({k: result[k] for k in ("statistic", "pvalue", "reject_h0", "models", "mean_ranks", "n_blocks")}, indent=2))


if __name__ == "__main__":
    main()
