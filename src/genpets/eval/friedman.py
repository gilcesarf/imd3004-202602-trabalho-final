"""Friedman y post-hoc Nemenyi sobre matriz de metricas (bloques x modelos)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata


def friedman_test(matrix: np.ndarray) -> dict:
    """matrix: shape (n_blocks, n_models), menor es mejor (FID)."""
    cols = [matrix[:, j] for j in range(matrix.shape[1])]
    stat, p = friedmanchisquare(*cols)
    # ranks within each block (average ties); lower FID -> better -> rank 1
    ranks = np.vstack([rankdata(row) for row in matrix])
    mean_ranks = ranks.mean(axis=0)
    return {
        "statistic": float(stat),
        "pvalue": float(p),
        "mean_ranks": mean_ranks.tolist(),
        "ranks": ranks.tolist(),
        "alpha": 0.05,
        "reject_h0": bool(p < 0.05),
    }


def nemenyi_critical_difference(n_models: int, n_blocks: int, alpha: float = 0.05) -> float:
    # q_alpha aproximado para alpha=0.05 (tabla Demsar); fallback formula
    # valores criticos studentized range / sqrt(2)
    q = {
        2: 1.960,
        3: 2.343,
        4: 2.569,
        5: 2.728,
        6: 2.850,
        7: 2.949,
        8: 3.031,
        9: 3.102,
        10: 3.164,
    }.get(n_models, 3.164)
    return float(q * np.sqrt(n_models * (n_models + 1) / (6.0 * n_blocks)))


def nemenyi_pairwise(mean_ranks: np.ndarray, n_blocks: int) -> dict:
    k = len(mean_ranks)
    cd = nemenyi_critical_difference(k, n_blocks)
    diffs = np.abs(mean_ranks[:, None] - mean_ranks[None, :])
    sig = diffs > cd
    return {
        "critical_difference": cd,
        "rank_diffs": diffs.tolist(),
        "significant": sig.tolist(),
    }


def run_friedman_nemenyi(csv_path: Path, value_col: str = "frechet_internal") -> dict:
    df = pd.read_csv(csv_path)
    pivot = df.pivot(index="block", columns="model", values=value_col).sort_index()
    # solo bloques completos
    pivot = pivot.dropna(axis=0, how="any")
    matrix = pivot.to_numpy(dtype=float)
    models = list(pivot.columns)
    result = friedman_test(matrix)
    result["models"] = models
    result["n_blocks"] = int(matrix.shape[0])
    if result["reject_h0"]:
        result["nemenyi"] = nemenyi_pairwise(np.array(result["mean_ranks"]), result["n_blocks"])
    else:
        result["nemenyi"] = None
    return result
