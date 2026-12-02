#!/usr/bin/env python3
"""Gera grade com o mesmo z latente para todas as classes (efeito de condicionamento)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from genpets.common.device import resolve_device
from genpets.common.paths import data_dir
from genpets.data.dataset import resolve_class_names, tensor_to_rgb_uint8
from genpets.eval.grids import save_image_grid
from genpets.models.flow_ms import logit_to_images
from genpets.train.loop import load_generator_for_eval


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--family", default="flow_ms_masks")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dataset", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=4, help="Linhas (amostras) por classe")
    p.add_argument("--device", default=None)
    p.add_argument("--resolution", type=int, default=32)
    args = p.parse_args()

    dataset = Path(args.dataset) if args.dataset else data_dir() / "fashion_mnist_v1"
    class_names = resolve_class_names(dataset)
    device = resolve_device(args.device)
    model = load_generator_for_eval(
        args.family, Path(args.ckpt), device=device, image_size=args.resolution
    )
    g = torch.Generator(device="cpu")
    g.manual_seed(args.seed)
    z = torch.randn(args.n, model.latent_dim(), generator=g).to(device)

    rows = []
    model.eval()
    with torch.no_grad():
        for ci, _name in enumerate(class_names):
            b = torch.full((args.n,), ci, dtype=torch.long, device=device)
            x_logit, _ = model._reverse_flow(z, b)
            x = logit_to_images(x_logit, alpha=model.logit_alpha).clamp(-1, 1)
            for i in range(args.n):
                rows.append(tensor_to_rgb_uint8(x[i], value_range="minus_one_one"))

    # rows está em ordem classe-major; reordenar a amostra-major (fila=sample, col=classe)
    n, c = args.n, len(class_names)
    ordered = []
    for si in range(n):
        for ci in range(c):
            ordered.append(rows[ci * n + si])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image_grid(ordered, out, ncols=c, title="same z x classes")
    print(f"wrote {out} (rows=samples, cols=classes, same z)")


if __name__ == "__main__":
    main()
