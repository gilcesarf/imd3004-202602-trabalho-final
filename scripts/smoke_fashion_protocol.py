#!/usr/bin/env python3
"""Smokes isolados do protocolo Fashion (sem piloto completo)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from genpets.data.dataset import tensor_to_rgb_uint8
from genpets.models.ddpm_unet import CondDDPMUnet
from genpets.train.fashion_protocol import (
    FASHION_DEFAULT_FAMILIES,
    is_better_frechet,
    parse_family_epochs,
    parse_gen_eval_cfg,
    resolve_fashion_families,
)


def test_cli_maps() -> None:
    fams = list(FASHION_DEFAULT_FAMILIES)
    m = parse_family_epochs("ae=12,cgan=8", fams, 20)
    assert m["ae"] == 12 and m["cgan"] == 8 and m["vae"] == 20
    resolve_fashion_families(fams, fashion=True)
    try:
        resolve_fashion_families(["ddpm"], fashion=True)
        raise AssertionError("deveria rejeitar ddpm")
    except ValueError as e:
        assert "ddpm_unet" in str(e)
    print("ok cli maps")


def test_frechet_selection_resume() -> None:
    # historico simulado: ep0=10, ep2=5 (best), retoma ep3=7
    best_f, best_f1, best_ep = math.inf, float("-inf"), None
    hist = {0: 10.0, 2: 5.0, 3: 7.0}
    f1s = {0: 0.1, 2: 0.2, 3: 0.15}
    eval_eps = {0, 2, 3}
    for ep in sorted(hist):
        if ep not in eval_eps:
            continue
        if is_better_frechet(
            hist[ep],
            f1s[ep],
            ep,
            best_frechet=best_f,
            best_f1=best_f1,
            best_epoch=best_ep if best_ep is not None else 10**9,
        ):
            best_f, best_f1, best_ep = hist[ep], f1s[ep], ep
    assert best_ep == 2 and best_f == 5.0
    # épocas sem eval não entram
    cands = parse_gen_eval_cfg({"gen_eval": {"every": 2}}, 5)  # 0,2,4
    assert cands == {0, 2, 4}
    print("ok frechet selection")


def test_plot_sparse() -> None:
    import subprocess
    import sys

    with tempfile.TemporaryDirectory() as td:
        hist = Path(td) / "history.csv"
        out = Path(td) / "frechet.png"
        pd.DataFrame(
            {
                "epoch": [0, 1, 2, 3],
                "train_recon": [1, 0.9, 0.8, 0.7],
                "val_frechet_fashion_clf": [10.0, np.nan, 5.0, np.nan],
            }
        ).to_csv(hist, index=False)
        subprocess.check_call(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "plot_curves.py"),
                "--history",
                str(hist),
                "--out",
                str(out),
                "--metric",
                "val_frechet_fashion_clf",
                "--best-epoch",
                "2",
            ]
        )
        assert out.exists()
    print("ok plot sparse")


def test_ddpm_seed() -> None:
    m = CondDDPMUnet(num_breeds=10, image_size=32, timesteps=10, base=16)
    m.eval()
    a = m.generate(0, 2, seed=123, device=torch.device("cpu"))
    b = m.generate(0, 2, seed=123, device=torch.device("cpu"))
    assert torch.allclose(a, b), "generate não determinístico"
    c = m.generate(0, 2, seed=124, device=torch.device("cpu"))
    assert not torch.allclose(a, c)
    print("ok ddpm seed")


def test_uint8_range() -> None:
    # [-1,1] com valores 0 e 1 -> 128 e 255
    t = torch.zeros(3, 2, 2)
    t[:, 0, 0] = 0.0
    t[:, 0, 1] = 1.0
    u = tensor_to_rgb_uint8(t, value_range="minus_one_one")
    assert u[0, 0, 0] == 128
    assert u[0, 1, 0] == 255
    # mesma imagem não deve ser interpretada como [0,1] por min>=0
    u2 = tensor_to_rgb_uint8(t, value_range="minus_one_one")
    assert u2[0, 0, 0] == 128
    print("ok uint8")


def main() -> None:
    test_cli_maps()
    test_frechet_selection_resume()
    test_plot_sparse()
    test_ddpm_seed()
    test_uint8_range()
    print("ALL SMOKES OK")


if __name__ == "__main__":
    main()
