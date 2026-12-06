#!/usr/bin/env python3
"""Curva de entrenamiento de una familia y un bloque Fashion.

El panel izquierdo usa el diagnóstico nativo de la familia.
El panel derecho usa el Fréchet de validación en las épocas candidatas.
La época marcada es la del checkpoint elegido en esa ejecución.

El ranking del título usa Fréchet (menor es mejor):
- teste: Fréchet de test del checkpoint, en eval_final.
- treino: Fréchet de validación del checkpoint elegido, calculado durante el entrenamiento.
  No hay Fréchet calculado sobre el split de train.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "runs" / "fashion_mnist" / "main"
EVAL = ROOT / "runs" / "fashion_mnist" / "eval_final"
DEFAULT_OUT = ROOT / "relatorio_figuras_v2"

FAMILIES = {
    "ae": "ae",
    "vae": "vae",
    "cgan": "cgan",
    "ddpm": "ddpm_unet",
    "ddpm_unet": "ddpm_unet",
    "fluxo": "flow_ms",
    "flow": "flow_ms",
    "flow_ms": "flow_ms",
}

LABELS = {
    "ae": "AE",
    "vae": "VAE",
    "cgan": "cGAN",
    "ddpm_unet": "DDPM",
    "flow_ms": "fluxo",
}

SLUGS = {
    "ae": "ae",
    "vae": "vae",
    "cgan": "cgan",
    "ddpm_unet": "ddpm",
    "flow_ms": "flow",
}

PANELS = {
    "ae": (
        [("train_recon", "recon. treino"), ("val_recon", "recon. validação")],
        "MSE de reconstrução",
    ),
    "vae": (
        [("train_recon", "recon. treino"), ("train_kl", "KL treino")],
        "reconstrução e KL",
    ),
    "cgan": (
        [("train_loss_g", "perda do gerador"), ("train_loss_d", "perda do discriminador")],
        "perdas adversariais",
    ),
    "ddpm_unet": (
        [("train_noise_mse", "MSE de ruído treino"), ("val_noise_mse", "MSE de ruído validação")],
        "erro de predição de ruído",
    ),
    "flow_ms": (
        [("train_nll", "NLL treino"), ("val_nll", "NLL validação")],
        "NLL",
    ),
}

ORDINALS = {1: "1º", 2: "2º", 3: "3º", 4: "4º", 5: "5º"}


def resolve_family(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    if key not in FAMILIES:
        known = ", ".join(sorted(set(FAMILIES)))
        raise SystemExit(f"familia desconocida: {name}. Use: {known}")
    return FAMILIES[key]


def resolve_split(name: str) -> str:
    key = name.strip().lower()
    aliases = {
        "teste": "teste",
        "test": "teste",
        "treino": "treino",
        "train": "treino",
        "val": "treino",
        "validacao": "treino",
        "validação": "treino",
    }
    if key not in aliases:
        raise SystemExit("split desconocido. Use teste o treino")
    return aliases[key]


def test_frechet(block: int, family: str) -> float:
    path = EVAL / f"block_{block:02d}" / family / "metrics.json"
    if not path.is_file():
        raise SystemExit(f"falta Fréchet de teste: {path}")
    data = json.loads(path.read_text())
    if data.get("split_ref") not in (None, "test"):
        raise SystemExit(f"metrics.json no es de test: {path}")
    try:
        return float(data["frechet"]["frechet_fashion_clf"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Fréchet de teste ausente en {path}") from exc


def train_frechet(block: int, family: str) -> float:
    path = MAIN / f"block_{block:02d}" / family / "summary.json"
    if not path.is_file():
        raise SystemExit(f"falta summary de treino: {path}")
    data = json.loads(path.read_text())
    if data.get("best_metric") is None:
        raise SystemExit(f"best_metric ausente en {path}")
    return float(data["best_metric"])


def selected_epoch(block: int, family: str) -> int:
    path = MAIN / f"block_{block:02d}" / family / "summary.json"
    if not path.is_file():
        raise SystemExit(f"falta summary: {path}")
    data = json.loads(path.read_text())
    if data.get("best_epoch") is None:
        raise SystemExit(f"best_epoch ausente en {path}")
    return int(data["best_epoch"])


def frechet_of(block: int, family: str, split: str) -> float:
    if split == "teste":
        return test_frechet(block, family)
    return train_frechet(block, family)


def rank_block(family: str, block: int, split: str) -> int:
    scores = [(b, frechet_of(b, family, split)) for b in range(5)]
    target = frechet_of(block, family, split)
    better = sum(1 for _, value in scores if value < target)
    return better + 1


def history_frame(block: int, family: str) -> pd.DataFrame:
    path = MAIN / f"block_{block:02d}" / family / "history.csv"
    if not path.is_file():
        raise SystemExit(f"falta history: {path}")
    df = pd.read_csv(path)
    if "epoch" not in df.columns:
        raise SystemExit(f"history sin columna epoch: {path}")
    return df.drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch")


def output_path(family: str, block: int, split: str, out: Path | None) -> Path:
    if out is not None:
        return out
    slug = SLUGS[family]
    if split == "teste":
        return DEFAULT_OUT / f"curvas_{slug}_bloco{block}.png"
    return DEFAULT_OUT / f"curvas_{slug}_bloco{block}_treino.png"


def plot_curve(family: str, block: int, split: str, out: Path) -> Path:
    df = history_frame(block, family)
    left_cols, left_ylabel = PANELS[family]
    best_epoch = selected_epoch(block, family)
    rank = rank_block(family, block, split)
    split_label = "teste" if split == "teste" else "treino"
    title = (
        f"{LABELS[family]}, bloco {block} — "
        f"{ORDINALS[rank]} melhor Fréchet de {split_label}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharex=True)
    for col, lab in left_cols:
        if col not in df.columns:
            raise SystemExit(f"columna ausente en history: {col}")
        axes[0].plot(df["epoch"], df[col], marker="o", markersize=3, label=lab)
    axes[0].axvline(best_epoch, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
    axes[0].set_ylabel(left_ylabel)
    axes[0].set_xlabel("época (índice 0-based)")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    if "val_frechet_fashion_clf" not in df.columns:
        raise SystemExit("history sin val_frechet_fashion_clf")
    sub = df[["epoch", "val_frechet_fashion_clf"]].dropna()
    axes[1].plot(sub["epoch"], sub["val_frechet_fashion_clf"], marker="o", color="#1f4e79")
    hit = sub[sub["epoch"] == best_epoch]
    if hit.empty:
        raise SystemExit(f"época seleccionada {best_epoch} sin Fréchet de validación")
    axes[1].scatter(
        hit["epoch"],
        hit["val_frechet_fashion_clf"],
        s=70,
        c="red",
        zorder=5,
        label=f"selecionada {best_epoch}",
    )
    axes[1].axvline(best_epoch, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
    axes[1].set_ylabel("Fréchet de validação")
    axes[1].set_xlabel("época (índice 0-based)")
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera la curva de entrenamiento de una familia y un bloque."
    )
    parser.add_argument("--family", required=True, help="ae, vae, cgan, ddpm_unet o flow_ms")
    parser.add_argument("--block", required=True, type=int, help="bloque 0..4")
    parser.add_argument(
        "--split",
        default="teste",
        help="teste (default) o treino. treino usa el Fréchet de validación del checkpoint",
    )
    parser.add_argument("--out", default=None, help="ruta PNG de salida")
    args = parser.parse_args()

    family = resolve_family(args.family)
    if args.block < 0 or args.block > 4:
        raise SystemExit("block debe estar entre 0 y 4")
    split = resolve_split(args.split)
    out = output_path(family, args.block, split, Path(args.out) if args.out else None)
    saved = plot_curve(family, args.block, split, out)
    print(saved)


if __name__ == "__main__":
    main()
