#!/usr/bin/env python3
"""Monta grades comparativas a partir das grids oficiais (sem regenerar amostras).

Fonte: runs/eval_final/block_00/{modelo}/grid_{raca}.png
Cada grid oficial tem 1 real + 4 geradas (ncols=5). Extraimos as 4 geradas
(indices 1..4) com regra deterministica comum a todos os modelos.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EVAL = REPO / "runs" / "eval_final"
BLOCK = "block_00"
MODELS = ["ae", "cgan", "vae", "ddpm", "flow"]
BREEDS = [
    "Bengal",
    "Birman",
    "Egyptian_Mau",
    "Ragdoll",
    "Siamese",
    "american_bulldog",
    "basset_hound",
    "beagle",
    "boxer",
    "english_cocker_spaniel",
]
N_SAMPLES = 4  # primeiros indices gerados da grid oficial


def extract_cells(grid_path: Path, n_expected: int = 5) -> list[np.ndarray | None]:
    """Recorta células de uma grid matplotlib (1 linha, n_expected colunas)."""
    if not grid_path.exists():
        return [None] * n_expected
    im = np.asarray(Image.open(grid_path).convert("RGB"))
    gray = im.mean(axis=2)
    row_has = (gray < 250).any(axis=1)
    col_has = (gray < 250).any(axis=0)
    rs = np.where(row_has)[0]
    cs = np.where(col_has)[0]
    if len(rs) == 0 or len(cs) == 0:
        return [None] * n_expected
    # descartar a faixa superior do título (primeiros ~18% do conteúdo vertical)
    y0, y1 = rs[0], rs[-1] + 1
    x0, x1 = cs[0], cs[-1] + 1
    content = im[y0:y1, x0:x1]
    # se houver faixa branca sob o título, recortar linhas quase brancas no início
    crow = content.mean(axis=(1, 2))
    # linhas com conteúdo de imagem (não só título/branco)
    # heurística: pular linhas muito claras no início
    start = 0
    for i, v in enumerate(crow):
        if v < 245:
            start = i
            break
    content = content[start:]
    h, w, _ = content.shape
    cw = w // n_expected
    cells = []
    for i in range(n_expected):
        cell = content[:, i * cw : (i + 1) * cw]
        # recorte interno leve do padding branco
        g = cell.mean(axis=2)
        rr = np.where((g < 252).any(axis=1))[0]
        cc = np.where((g < 252).any(axis=0))[0]
        if len(rr) and len(cc):
            cell = cell[rr[0] : rr[-1] + 1, cc[0] : cc[-1] + 1]
        cells.append(cell)
    return cells


def placeholder(h: int = 128, w: int = 128) -> np.ndarray:
    img = np.full((h, w, 3), 230, dtype=np.uint8)
    return img


def main() -> None:
    grids_out = HERE / "grids"
    grids_out.mkdir(parents=True, exist_ok=True)
    crops_dir = HERE / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    missing = []

    for breed in BREEDS:
        fig, axes = plt.subplots(len(MODELS), N_SAMPLES, figsize=(2.2 * N_SAMPLES, 2.2 * len(MODELS)))
        if len(MODELS) == 1:
            axes = np.expand_dims(axes, 0)
        for mi, model in enumerate(MODELS):
            src = EVAL / BLOCK / model / f"grid_{breed}.png"
            cells = extract_cells(src)
            # índices 1..4 = primeiras 4 geradas (índice 0 = real de referência)
            gens = cells[1 : 1 + N_SAMPLES]
            while len(gens) < N_SAMPLES:
                gens.append(None)
            axes[mi, 0].set_ylabel(model, fontsize=11, rotation=0, labelpad=28, va="center")
            for j in range(N_SAMPLES):
                ax = axes[mi, j]
                ax.axis("off")
                cell = gens[j]
                absent = cell is None
                if absent:
                    ax.imshow(placeholder())
                    ax.text(0.5, 0.5, "AUSENTE", ha="center", va="center", transform=ax.transAxes, color="red")
                    missing.append({"breed": breed, "model": model, "sample_idx": j, "src": str(src)})
                else:
                    ax.imshow(cell)
                    crop_path = crops_dir / f"{BLOCK}_{model}_{breed}_gen{j}.png"
                    Image.fromarray(cell).save(crop_path)
                manifest_rows.append(
                    {
                        "block": BLOCK,
                        "resolution": 128,
                        "breed": breed,
                        "model": model,
                        "sample_idx": j,
                        "source_grid": str(src.relative_to(REPO)) if src.exists() else "",
                        "crop_path": str((crops_dir / f"{BLOCK}_{model}_{breed}_gen{j}.png").relative_to(HERE))
                        if not absent
                        else "",
                        "absent": absent,
                        "selection_rule": "official_grid_cells_1_to_4 (skip real at index 0)",
                    }
                )
            if mi == 0:
                for j in range(N_SAMPLES):
                    axes[mi, j].set_title(f"gen[{j}]", fontsize=9)
        fig.suptitle(f"{breed} — block_00 / 128px / geracoes independentes", fontsize=12)
        fig.tight_layout()
        out_png = grids_out / f"compare_{breed}.png"
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
        print("wrote", out_png.name)

    man = pd.DataFrame(manifest_rows)
    man.to_csv(HERE / "manifesto_amostras.csv", index=False)
    meta = {
        "block": BLOCK,
        "resolution": 128,
        "models": MODELS,
        "breeds": BREEDS,
        "n_samples_per_model_breed_in_grid": N_SAMPLES,
        "n_generated_in_official_eval": 20,
        "note_official_grid": "grid oficial = 1 real + 4 primeiras geradas; usamos so as 4 geradas",
        "lacunas": missing,
        "individual_pngs_salvos_no_eval": False,
        "artefato_oficial": "runs/eval_final/block_00/{model}/grid_{breed}.png",
    }
    (HERE / "meta_fontes.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("manifest rows", len(man), "missing", len(missing))


if __name__ == "__main__":
    main()
