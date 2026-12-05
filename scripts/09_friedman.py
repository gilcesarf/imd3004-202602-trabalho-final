#!/usr/bin/env python3
"""Etapa 9: Friedman + Nemenyi sobre matriz Fréchet (pets ou Fashion)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from genpets.common.paths import runs_dir
from genpets.eval.friedman import run_friedman_nemenyi
from genpets.train.stopctl import abort_if_stop_requested


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--metrics-csv",
        default=None,
        help="CSV com colunas block,model e coluna de métrica",
    )
    p.add_argument(
        "--value-col",
        default=None,
        help="Coluna métrica (default: frechet_internal ou frechet_fashion_clf)",
    )
    p.add_argument("--out", default=None, help="Diretório de saída das estatísticas")
    p.add_argument(
        "--expect-protocol-id",
        default=None,
        help="Se informado, exige protocol_id compatível em matrix_status.json",
    )
    p.add_argument(
        "--matrix-status",
        default=None,
        help="matrix_status.json para checar protocol_id",
    )
    args = p.parse_args()

    abort_if_stop_requested("friedman")

    if args.expect_protocol_id:
        ms_path = Path(
            args.matrix_status
            or runs_dir() / "fashion_mnist" / "main" / "matrix_status.json"
        )
        if ms_path.exists():
            ms = json.loads(ms_path.read_text(encoding="utf-8"))
            got = ms.get("protocol_id")
            if got != args.expect_protocol_id:
                raise SystemExit(
                    f"protocol_id incompatible: expected {args.expect_protocol_id!r}, got {got!r}"
                )
        else:
            raise SystemExit(f"matrix_status ausente: {ms_path}")

    csv_path = Path(args.metrics_csv or runs_dir() / "eval_final" / "metrics_by_block_model.csv")
    out = Path(args.out or runs_dir() / "stats")
    out.mkdir(parents=True, exist_ok=True)

    df_head = pd.read_csv(csv_path, nrows=1)
    if args.value_col:
        value_col = args.value_col
    elif "frechet_fashion_clf" in df_head.columns:
        value_col = "frechet_fashion_clf"
    else:
        value_col = "frechet_internal"

    result = run_friedman_nemenyi(csv_path, value_col=value_col)
    result["value_col"] = value_col
    (out / "friedman_nemenyi.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    models = result["models"]
    mean_ranks = np.array(result["mean_ranks"])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(models, mean_ranks)
    ax.set_xlabel(f"mean rank (lower better for {value_col})")
    ax.set_title("Friedman mean ranks")
    if result.get("nemenyi"):
        ax.set_title(f"Friedman mean ranks (CD={result['nemenyi']['critical_difference']:.3f})")
    fig.tight_layout()
    fig.savefig(out / "mean_ranks.png", dpi=120)
    plt.close(fig)

    print(
        json.dumps(
            {
                k: result[k]
                for k in ("statistic", "pvalue", "reject_h0", "models", "mean_ranks", "n_blocks", "value_col")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
