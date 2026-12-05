#!/usr/bin/env python3
"""Genera diagramas de arquitectura con torchview.

Usa las clases ya existentes (ae, cgan, ddpm_unet, flow_ms, vae).
No modifica los módulos del paquete. Hiperparámetros = protocolo Fashion 32×32.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from genpets.models.ae import ConditionalAE  # noqa: E402
from genpets.models.cgan import ConditionalCGAN  # noqa: E402
from genpets.models.ddpm_unet import CondDDPMUnet  # noqa: E402
from genpets.models.flow_ms import CondRealNVPMS, images_to_logit  # noqa: E402
from genpets.models.vae import CondVAE  # noqa: E402
from genpets.train.loop import build_model, default_family_extra  # noqa: E402

FAMILIAS = ("ae", "vae", "cgan", "ddpm_unet", "flow_ms")


class TrazaAE(nn.Module):
    def __init__(self, model: ConditionalAE):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        recon, _z = self.model(x, breed_idx)
        return recon


class TrazaVAE(nn.Module):
    def __init__(self, model: CondVAE):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        recon, _mu, _logvar = self.model(x, breed_idx)
        return recon


class TrazaCGANGenerador(nn.Module):
    def __init__(self, model: ConditionalCGAN):
        super().__init__()
        self.G = model.G

    def forward(self, z: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        return self.G(z, breed_idx)


class TrazaCGANDiscriminador(nn.Module):
    def __init__(self, model: ConditionalCGAN):
        super().__init__()
        self.D = model.D

    def forward(self, img: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        return self.D(img, breed_idx)


class TrazaDDPMUnet(nn.Module):
    def __init__(self, model: CondDDPMUnet):
        super().__init__()
        self.unet = model.unet

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, breed_idx: torch.Tensor
    ) -> torch.Tensor:
        return self.unet(x, t, breed_idx)


class TrazaFlowMS(nn.Module):
    def __init__(self, model: CondRealNVPMS):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        x_logit, _logdet_pre = images_to_logit(
            x, alpha=self.model.logit_alpha, dequantize=False
        )
        z, _logdet_flow = self.model._forward_flow(x_logit, breed_idx)
        return z


def _instanciar(familia: str, image_size: int, num_classes: int) -> nn.Module:
    extra = default_family_extra(familia)
    extra = {k: v for k, v in extra.items() if k not in ("lr", "grad_clip", "num_workers")}
    return build_model(familia, image_size=image_size, num_breeds=num_classes, **extra)


def _guardar_grafo(
    modelo: nn.Module,
    input_data,
    out_dir: Path,
    nombre: str,
    depth: int,
) -> list[Path]:
    from torchview import draw_graph

    modelo.eval()
    graph = draw_graph(
        modelo,
        input_data=input_data,
        graph_name=nombre,
        depth=depth,
        expand_nested=True,
        roll=True,
        show_shapes=True,
        hide_inner_tensors=True,
        hide_module_functions=True,
        save_graph=False,
        device="cpu",
    )
    graph.visual_graph.graph_attr.update(rankdir="TB", dpi="140")
    escritos: list[Path] = []
    for fmt in ("svg", "png"):
        dest = out_dir / f"{nombre}.{fmt}"
        graph.visual_graph.render(
            filename=nombre,
            directory=str(out_dir),
            format=fmt,
            cleanup=True,
        )
        escritos.append(dest)
    return escritos


def generar(
    out_dir: Path,
    image_size: int = 32,
    num_classes: int = 10,
    depth: int = 4,
    overview_depth: int = 2,
    familias: tuple[str, ...] = FAMILIAS,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = 1
    x = torch.zeros(batch, 3, image_size, image_size)
    breed = torch.zeros(batch, dtype=torch.long)
    escritos: list[Path] = []

    if "ae" in familias:
        model = _instanciar("ae", image_size, num_classes)
        escritos += _guardar_grafo(
            TrazaAE(model), (x, breed), out_dir, "ae", depth
        )
        escritos += _guardar_grafo(
            TrazaAE(model), (x, breed), out_dir, "ae_visao", overview_depth
        )

    if "vae" in familias:
        model = _instanciar("vae", image_size, num_classes)
        escritos += _guardar_grafo(
            TrazaVAE(model), (x, breed), out_dir, "vae", depth
        )
        escritos += _guardar_grafo(
            TrazaVAE(model), (x, breed), out_dir, "vae_visao", overview_depth
        )

    if "cgan" in familias:
        model = _instanciar("cgan", image_size, num_classes)
        z = torch.zeros(batch, model.z_dim)
        escritos += _guardar_grafo(
            TrazaCGANGenerador(model), (z, breed), out_dir, "cgan_gerador", depth
        )
        escritos += _guardar_grafo(
            TrazaCGANGenerador(model), (z, breed), out_dir, "cgan_gerador_visao", overview_depth
        )
        escritos += _guardar_grafo(
            TrazaCGANDiscriminador(model), (x, breed), out_dir, "cgan_discriminador", depth
        )
        escritos += _guardar_grafo(
            TrazaCGANDiscriminador(model),
            (x, breed),
            out_dir,
            "cgan_discriminador_visao",
            overview_depth,
        )

    if "ddpm_unet" in familias:
        model = _instanciar("ddpm_unet", image_size, num_classes)
        t = torch.zeros(batch, dtype=torch.long)
        escritos += _guardar_grafo(
            TrazaDDPMUnet(model), (x, t, breed), out_dir, "ddpm_unet", depth
        )
        escritos += _guardar_grafo(
            TrazaDDPMUnet(model), (x, t, breed), out_dir, "ddpm_unet_visao", overview_depth
        )

    if "flow_ms" in familias:
        model = _instanciar("flow_ms", image_size, num_classes)
        model.train()
        with torch.no_grad():
            x_logit, _ = images_to_logit(x, alpha=model.logit_alpha, dequantize=False)
            model._forward_flow(x_logit, breed)
        model.eval()
        escritos += _guardar_grafo(
            TrazaFlowMS(model), (x, breed), out_dir, "flow_ms", depth
        )
        escritos += _guardar_grafo(
            TrazaFlowMS(model), (x, breed), out_dir, "flow_ms_visao", overview_depth
        )

    return escritos


def main() -> None:
    p = argparse.ArgumentParser(
        description="Diagramas torchview de ae, vae, cgan, ddpm_unet y flow_ms"
    )
    p.add_argument(
        "--out",
        default=str(REPO / "diagramas" / "arquiteturas"),
        help="Directorio de salida (por defecto: diagramas/arquiteturas)",
    )
    p.add_argument("--image-size", type=int, default=32)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument(
        "--depth",
        type=int,
        default=4,
        help="Profundidad máxima del grafo detallado",
    )
    p.add_argument(
        "--overview-depth",
        type=int,
        default=2,
        help="Profundidad del diagrama de visión general (*_visao)",
    )
    p.add_argument(
        "--families",
        default=",".join(FAMILIAS),
        help="Lista CSV: ae,vae,cgan,ddpm_unet,flow_ms",
    )
    args = p.parse_args()
    familias = tuple(f.strip() for f in args.families.split(",") if f.strip())
    desconocidas = [f for f in familias if f not in FAMILIAS]
    if desconocidas:
        raise SystemExit(f"familias no soportadas: {desconocidas}")

    escritos = generar(
        Path(args.out),
        image_size=args.image_size,
        num_classes=args.num_classes,
        depth=args.depth,
        overview_depth=args.overview_depth,
        familias=familias,
    )
    for path in escritos:
        print(f"guardado {path}")


if __name__ == "__main__":
    main()
