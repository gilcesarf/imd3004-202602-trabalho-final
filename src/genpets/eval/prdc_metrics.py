"""Precision y revocacion de variedades via prdc (lab_4 MPR)."""

from __future__ import annotations

import numpy as np


def compute_prdc(real_features: np.ndarray, fake_features: np.ndarray, nearest_k: int = 5) -> dict:
    from prdc import compute_prdc as _prdc

    out = _prdc(real_features=real_features, fake_features=fake_features, nearest_k=nearest_k)
    return {
        "precision": float(out["precision"]),
        "recall": float(out["recall"]),
        "density": float(out["density"]),
        "coverage": float(out["coverage"]),
        "nearest_k": nearest_k,
    }
