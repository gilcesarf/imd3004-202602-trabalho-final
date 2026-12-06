#!/usr/bin/env python3
"""Grades comparativas: melhor checkpoint de teste por família (bloco distinto por família).

Fonte: runs/fashion_mnist/eval_final/block_XX/{familia}/grid_{classe}.png
(1 real + 4 geradas, mesmo protocolo da avaliação final).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "runs" / "fashion_mnist" / "eval_final"
DEFAULT_OUT = ROOT / "relatorio_figuras_v2" / "grades_melhor_teste"

# Bloco com menor frechet_fashion_clf no teste (eval_final), por família.
BEST_BLOCK = {
    "ddpm_unet": 1,
    "ae": 2,
    "vae": 3,
    "cgan": 3,
    "flow_ms": 2,
}

FAMILIES = [
    ("ddpm_unet", "DDPM"),
    ("ae", "AE"),
    ("vae", "VAE"),
    ("cgan", "cGAN"),
    ("flow_ms", "fluxo"),
]

CLASS_NAMES = [
    "t_shirt_top",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle_boot",
]

# Recortes medidos sobre grids 1200x240 do protocolo.
TILE_COLS = [(44, 210), (281, 447), (517, 683), (753, 919), (990, 1156)]
TILE_ROWS = (56, 221)


def _font(size: int):
    for name in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        p = Path(name)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def grid_path(family: str, block: int, class_name: str) -> Path:
    return EVAL_ROOT / f"block_{block:02d}" / family / f"grid_{class_name}.png"


def compose_grade(class_name: str, out_path: Path) -> None:
    tile_w = TILE_COLS[0][1] - TILE_COLS[0][0] + 1
    tile_h = TILE_ROWS[1] - TILE_ROWS[0] + 1
    scale = 2
    tw, th = tile_w * scale, tile_h * scale
    left = 150
    gap_x, gap_y = 8, 8
    title_h = 46
    header_h = 30
    top = title_h + header_h
    foot_h = 28
    width = left + 5 * tw + 4 * gap_x + 16
    height = top + len(FAMILIES) * (th + gap_y) + foot_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(22)
    font_title = _font(24)
    font_sub = _font(17)
    font_s = _font(17)
    font_xs = _font(13)
    cx = width // 2
    draw.text((cx, 10), class_name.replace("_", " "), fill="#111111", font=font_title, anchor="mt")
    draw.text(
        (cx, 38),
        "Teste final — melhor Fréchet por família (1 real + 4 geradas)",
        fill="#444444",
        font=font_sub,
        anchor="mt",
    )
    headers = ["real", "g1", "g2", "g3", "g4"]
    header_y = title_h + 4
    for j, lab in enumerate(headers):
        x = left + j * (tw + gap_x) + tw // 2
        draw.text((x, header_y), lab, fill="black", font=font_s, anchor="mt")
    for i, (fam, label) in enumerate(FAMILIES):
        block = BEST_BLOCK[fam]
        src = grid_path(fam, block, class_name)
        if not src.is_file():
            raise SystemExit(f"falta grade: {src}")
        grid = Image.open(src).convert("RGB")
        y = top + i * (th + gap_y)
        draw.text((8, y + th // 2), f"{label}\nb{block}", fill="black", font=font, anchor="lm")
        for j, (x0, x1) in enumerate(TILE_COLS):
            tile = grid.crop((x0, TILE_ROWS[0], x1 + 1, TILE_ROWS[1] + 1))
            tile = tile.resize((tw, th), Image.NEAREST)
            canvas.paste(tile, (left + j * (tw + gap_x), y))
    legend = ", ".join(f"{lab} bloco {BEST_BLOCK[fam]}" for fam, lab in FAMILIES)
    draw.text((8, height - foot_h + 4), legend, fill="#555555", font=font_xs, anchor="lt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monta grades com o melhor teste por família.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--also-report",
        action="store_true",
        help="copia sneaker e shirt para relatorio_figuras_v2/grade_*.png",
    )
    args = parser.parse_args()
    meta = {
        "source": "eval_final",
        "best_block_per_family": BEST_BLOCK,
        "classes": CLASS_NAMES,
        "selection": "menor frechet_fashion_clf no teste por família",
    }
    for cls in CLASS_NAMES:
        out = args.out / f"grade_{cls}.png"
        compose_grade(cls, out)
        print(out)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.also_report:
        report = ROOT / "relatorio_figuras_v2"
        for cls in ("sneaker", "shirt"):
            src = args.out / f"grade_{cls}.png"
            dst = report / f"grade_{cls}.png"
            dst.write_bytes(src.read_bytes())
            print("report", dst)


if __name__ == "__main__":
    main()