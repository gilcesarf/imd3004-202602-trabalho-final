#!/usr/bin/env python3
"""Figuras nuevas del informe v2. No modifica los originales del informe v1."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "relatorio_figuras_v2"
EVAL = ROOT / "runs" / "fashion_mnist" / "eval_final" / "block_00"
MAIN = ROOT / "runs" / "fashion_mnist" / "main" / "block_00"

# Recortes medidos sobre las grades 1200x240 del protocolo.
TILE_COLS = [(44, 210), (281, 447), (517, 683), (753, 919), (990, 1156)]
TILE_ROWS = (56, 221)

FAMILIES = [
    ("ddpm_unet", "DDPM"),
    ("ae", "AE"),
    ("vae", "VAE"),
    ("cgan", "cGAN"),
    ("flow_ms", "fluxo"),
]


def _box(ax, x, y, w, h, text, fc="#e8f2e8"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.0,
        edgecolor="#333333",
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.0,
            color="#333333",
        )
    )


def _canvas(title: str, w=10.5, h=3.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.set_title(title, fontsize=11, pad=6)
    return fig, ax


def draw_conceptual() -> None:
    # AE: prior por clase destacado
    fig, ax = _canvas("AE condicional — reconstrução e prior empírico por classe")
    _box(ax, 0.2, 1.9, 1.8, 0.8, "imagem\n32×32×3")
    _box(ax, 2.5, 1.9, 1.8, 0.8, "encoder\n$z \\in \\mathbb{R}^{64}$")
    _box(ax, 4.8, 1.9, 2.2, 0.8, "decoder\n$z$ + classe")
    _box(ax, 7.6, 1.9, 2.4, 0.8, "reconstrução\n32×32×3")
    _box(ax, 2.5, 0.35, 2.4, 0.85, "prior empírico\n$\\mu_y,\\,\\sigma_y$", fc="#f7e7c6")
    _box(ax, 5.4, 0.35, 2.0, 0.85, "amostra\n$z = \\mu_y + \\sigma_y\\odot\\varepsilon$", fc="#f7e7c6")
    _arrow(ax, 2.0, 2.3, 2.5, 2.3)
    _arrow(ax, 4.3, 2.3, 4.8, 2.3)
    _arrow(ax, 7.0, 2.3, 7.6, 2.3)
    _arrow(ax, 3.4, 1.9, 3.5, 1.2)
    _arrow(ax, 4.9, 0.78, 5.4, 0.78)
    _arrow(ax, 6.4, 1.2, 6.0, 1.9)
    fig.savefig(OUT / "ae_conceito.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = _canvas("VAE condicional — ELBO e geração pelo prior gaussiano")
    _box(ax, 0.2, 1.15, 1.7, 0.9, "imagem\n+ classe")
    _box(ax, 2.3, 1.15, 2.0, 0.9, "encoder\n$\\mu,\\,\\log\\sigma^2$")
    _box(ax, 4.7, 1.15, 2.1, 0.9, "reparam.\n$z=\\mu+\\sigma\\odot\\varepsilon$")
    _box(ax, 7.2, 1.15, 2.8, 0.9, "decoder\n$z$ + classe → imagem")
    _box(ax, 4.7, 0.2, 2.1, 0.7, "geração:\n$z \\sim \\mathcal{N}(0,I)$", fc="#f7e7c6")
    _arrow(ax, 1.9, 1.6, 2.3, 1.6)
    _arrow(ax, 4.3, 1.6, 4.7, 1.6)
    _arrow(ax, 6.8, 1.6, 7.2, 1.6)
    _arrow(ax, 5.75, 0.9, 5.75, 1.15)
    fig.savefig(OUT / "vae_conceito.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = _canvas("cGAN — gerador e discriminador por projeção")
    _box(ax, 0.2, 1.9, 1.6, 0.8, "$z$ + classe")
    _box(ax, 2.2, 1.9, 2.0, 0.8, "gerador\nDCGAN")
    _box(ax, 4.6, 1.9, 1.8, 0.8, "imagem\ngerada")
    _box(ax, 6.8, 1.9, 3.2, 0.8, "discriminador\nconvolucional")
    _box(ax, 6.8, 0.4, 3.2, 0.9, "projeção\n$\\psi(h)+\\langle\\phi(h), e_y\\rangle$", fc="#f7e7c6")
    _box(ax, 0.2, 0.4, 2.2, 0.9, "classe $y$\n*embedding*", fc="#f7e7c6")
    _arrow(ax, 1.8, 2.3, 2.2, 2.3)
    _arrow(ax, 4.2, 2.3, 4.6, 2.3)
    _arrow(ax, 6.4, 2.3, 6.8, 2.3)
    _arrow(ax, 8.4, 1.9, 8.4, 1.3)
    _arrow(ax, 2.4, 0.85, 6.8, 0.85)
    fig.savefig(OUT / "cgan_conceito.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = _canvas("DDPM — U-Net condicionada ao tempo e à classe", h=3.6)
    ax.set_ylim(0, 3.6)
    _box(ax, 0.2, 1.55, 1.8, 0.9, "$x_t$\npasso $t$")
    _box(ax, 2.4, 2.45, 2.2, 0.7, "*embedding*\nde tempo", fc="#f7e7c6")
    _box(ax, 2.4, 0.85, 2.2, 0.7, "*embedding*\nde classe", fc="#f7e7c6")
    _box(ax, 5.1, 1.45, 2.6, 1.1, "U-Net\nsaltos + FiLM")
    _box(ax, 8.1, 1.55, 2.1, 0.9, "ruído\nprevisto")
    _arrow(ax, 2.0, 2.0, 5.1, 2.0)
    _arrow(ax, 4.6, 2.8, 5.1, 2.3)
    _arrow(ax, 4.6, 1.2, 5.1, 1.7)
    _arrow(ax, 7.7, 2.0, 8.1, 2.0)
    ax.text(5.2, 0.28, "amostragem: 1.000 passos reversos a partir de ruído", ha="center", fontsize=8)
    fig.savefig(OUT / "ddpm_conceito.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, ax = _canvas("Fluxo multi-escala — densidade tratável condicionada")
    _box(ax, 0.15, 1.15, 1.7, 0.9, "imagem\n32×32×3")
    _box(ax, 2.1, 1.15, 1.9, 0.9, "dequant.\n+ logit")
    _box(ax, 4.25, 1.15, 2.5, 0.9, "acoplamentos\nmulti-escala")
    _box(ax, 7.05, 1.15, 1.5, 0.9, "latente\n$z$")
    _box(ax, 8.75, 1.15, 1.55, 0.9, "densidade\n$\\mathcal{N}(0,I)$")
    _box(ax, 4.25, 0.2, 2.5, 0.7, "classe em $s$ e $t$", fc="#f7e7c6")
    _arrow(ax, 1.85, 1.6, 2.1, 1.6)
    _arrow(ax, 4.0, 1.6, 4.25, 1.6)
    _arrow(ax, 6.75, 1.6, 7.05, 1.6)
    _arrow(ax, 8.55, 1.6, 8.75, 1.6)
    _arrow(ax, 5.5, 0.9, 5.5, 1.15)
    ax.text(5.2, 2.35, "geração: $z \\sim \\mathcal{N}(0,I)$ e transformação inversa", ha="center", fontsize=8)
    fig.savefig(OUT / "flow_conceito.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _font(size: int):
    for name in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        p = Path(name)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def compose_grid(class_name: str, out_name: str) -> None:
    tile_w = TILE_COLS[0][1] - TILE_COLS[0][0] + 1
    tile_h = TILE_ROWS[1] - TILE_ROWS[0] + 1
    scale = 2
    tw, th = tile_w * scale, tile_h * scale
    left = 150
    top = 42
    gap_x, gap_y = 8, 8
    width = left + 5 * tw + 4 * gap_x + 16
    height = top + len(FAMILIES) * (th + gap_y) + 8
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(22)
    font_s = _font(16)
    headers = ["real", "g1", "g2", "g3", "g4"]
    for j, lab in enumerate(headers):
        x = left + j * (tw + gap_x) + tw // 2
        draw.text((x, 10), lab, fill="black", font=font_s, anchor="mt")
    for i, (fam, label) in enumerate(FAMILIES):
        grid = Image.open(EVAL / fam / f"grid_{class_name}.png").convert("RGB")
        y = top + i * (th + gap_y)
        draw.text((8, y + th // 2), label, fill="black", font=font, anchor="lm")
        for j, (x0, x1) in enumerate(TILE_COLS):
            tile = grid.crop((x0, TILE_ROWS[0], x1 + 1, TILE_ROWS[1] + 1))
            tile = tile.resize((tw, th), Image.NEAREST)
            canvas.paste(tile, (left + j * (tw + gap_x), y))
    canvas.save(OUT / out_name)


def _hist(family: str) -> pd.DataFrame:
    df = pd.read_csv(MAIN / family / "history.csv")
    return df.drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch")


def two_panel(family: str, left_cols: list[tuple[str, str]], left_ylabel: str, best_epoch: int, title: str, out_name: str) -> None:
    df = _hist(family)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharex=True)
    for col, lab in left_cols:
        axes[0].plot(df["epoch"], df[col], marker="o", markersize=3, label=lab)
    axes[0].set_ylabel(left_ylabel)
    axes[0].set_xlabel("época (índice 0-based)")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    sub = df[["epoch", "val_frechet_fashion_clf"]].dropna()
    axes[1].plot(sub["epoch"], sub["val_frechet_fashion_clf"], marker="o", color="#1f4e79")
    hit = sub[sub["epoch"] == best_epoch]
    if not hit.empty:
        axes[1].scatter(hit["epoch"], hit["val_frechet_fashion_clf"], s=70, c="red", zorder=5, label=f"selecionada {best_epoch}")
        axes[1].axvline(best_epoch, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
    axes[1].set_ylabel("Fréchet de validação")
    axes[1].set_xlabel("época (índice 0-based)")
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / out_name, dpi=130)
    plt.close(fig)


def flow_nll_blocks() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for b in range(5):
        df = pd.read_csv(ROOT / "runs" / "fashion_mnist" / "main" / f"block_{b:02d}" / "flow_ms" / "history.csv")
        df = df.drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch")
        ax.plot(df["epoch"], df["val_nll"], marker="o", label=f"bloco {b}")
    ax.set_xlabel("época (índice 0-based)")
    ax.set_ylabel("NLL de validação")
    ax.set_title("Fluxo: NLL de validação nos cinco blocos")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(OUT / "flow_nll_blocos.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    draw_conceptual()
    compose_grid("sneaker", "grade_sneaker.png")
    compose_grid("shirt", "grade_shirt.png")
    two_panel(
        "ae",
        [("train_recon", "recon. treino"), ("val_recon", "recon. validação")],
        "MSE de reconstrução",
        5,
        "AE, bloco 0",
        "curvas_ae_bloco0.png",
    )
    two_panel(
        "vae",
        [("train_recon", "recon. treino"), ("train_kl", "KL treino")],
        "reconstrução e KL",
        45,
        "VAE, bloco 0",
        "curvas_vae_bloco0.png",
    )
    two_panel(
        "cgan",
        [("train_loss_g", "perda do gerador"), ("train_loss_d", "perda do discriminador")],
        "perdas adversariais",
        30,
        "cGAN, bloco 0",
        "curvas_cgan_bloco0.png",
    )
    two_panel(
        "ddpm_unet",
        [("train_noise_mse", "MSE de ruído treino"), ("val_noise_mse", "MSE de ruído validação")],
        "erro de predição de ruído",
        15,
        "DDPM, bloco 0",
        "curvas_ddpm_bloco0.png",
    )
    two_panel(
        "flow_ms",
        [("train_nll", "NLL treino"), ("val_nll", "NLL validação")],
        "NLL",
        5,
        "fluxo, bloco 0",
        "curvas_flow_bloco0.png",
    )
    flow_nll_blocks()
    src = ROOT / "runs" / "fashion_mnist" / "stats" / "mean_ranks.png"
    if src.exists():
        Image.open(src).save(OUT / "mean_ranks.png")
    print(f"figuras em {OUT}")


if __name__ == "__main__":
    main()
