#!/usr/bin/env python3
"""Exporta ae, vae, cgan, ddpm_unet y flow_ms a ONNX para abrirlos en Netron.

Usa las clases existentes. No modifica los módulos del paquete.
Hiperparámetros = protocolo Fashion 32×32. Pesos aleatorios: el grafo no depende
del checkpoint.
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


class ExportAE(nn.Module):
    def __init__(self, model: ConditionalAE):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor):
        return self.model(x, breed_idx)


class ExportVAE(nn.Module):
    def __init__(self, model: CondVAE):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor):
        return self.model(x, breed_idx)


class ExportCGANGenerador(nn.Module):
    def __init__(self, model: ConditionalCGAN):
        super().__init__()
        self.G = model.G

    def forward(self, z: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        return self.G(z, breed_idx)


class ExportCGANDiscriminador(nn.Module):
    def __init__(self, model: ConditionalCGAN):
        super().__init__()
        self.D = model.D

    def forward(self, img: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        return self.D(img, breed_idx)


class ExportDDPMUnet(nn.Module):
    def __init__(self, model: CondDDPMUnet):
        super().__init__()
        self.unet = model.unet

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, breed_idx: torch.Tensor
    ) -> torch.Tensor:
        return self.unet(x, t, breed_idx)


class ExportFlowMS(nn.Module):
    def __init__(self, model: CondRealNVPMS):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor):
        x_logit, logdet_pre = images_to_logit(
            x, alpha=self.model.logit_alpha, dequantize=False
        )
        z, logdet_flow = self.model._forward_flow(x_logit, breed_idx)
        return z, logdet_flow, logdet_pre


def _instanciar(familia: str, image_size: int, num_classes: int) -> nn.Module:
    extra = default_family_extra(familia)
    extra = {k: v for k, v in extra.items() if k not in ("lr", "grad_clip", "num_workers")}
    model = build_model(familia, image_size=image_size, num_breeds=num_classes, **extra)
    model.eval()
    return model


def _exportar(
    modelo: nn.Module,
    args: tuple[torch.Tensor, ...],
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
    opset: int,
) -> Path:
    modelo.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        modelo,
        args,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        dynamo=False,
        do_constant_folding=True,
    )
    import onnx

    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def exportar(
    out_dir: Path,
    image_size: int = 32,
    num_classes: int = 10,
    opset: int = 17,
    familias: tuple[str, ...] = FAMILIAS,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = 1
    x = torch.zeros(batch, 3, image_size, image_size)
    breed = torch.zeros(batch, dtype=torch.long)
    escritos: list[Path] = []

    if "ae" in familias:
        model = ExportAE(_instanciar("ae", image_size, num_classes))
        escritos.append(
            _exportar(
                model,
                (x, breed),
                out_dir / "ae.onnx",
                ["imagen", "clase"],
                ["reconstruccion", "z"],
                opset,
            )
        )

    if "vae" in familias:
        model = ExportVAE(_instanciar("vae", image_size, num_classes))
        escritos.append(
            _exportar(
                model,
                (x, breed),
                out_dir / "vae.onnx",
                ["imagen", "clase"],
                ["reconstruccion", "mu", "logvar"],
                opset,
            )
        )

    if "cgan" in familias:
        cgan = _instanciar("cgan", image_size, num_classes)
        z = torch.zeros(batch, cgan.z_dim)
        escritos.append(
            _exportar(
                ExportCGANGenerador(cgan),
                (z, breed),
                out_dir / "cgan_gerador.onnx",
                ["z", "clase"],
                ["imagen"],
                opset,
            )
        )
        escritos.append(
            _exportar(
                ExportCGANDiscriminador(cgan),
                (x, breed),
                out_dir / "cgan_discriminador.onnx",
                ["imagen", "clase"],
                ["logit"],
                opset,
            )
        )

    if "ddpm_unet" in familias:
        model = ExportDDPMUnet(_instanciar("ddpm_unet", image_size, num_classes))
        t = torch.zeros(batch, dtype=torch.long)
        escritos.append(
            _exportar(
                model,
                (x, t, breed),
                out_dir / "ddpm_unet.onnx",
                ["imagen_ruidosa", "timestep", "clase"],
                ["ruido_predicho"],
                opset,
            )
        )

    if "flow_ms" in familias:
        flow = _instanciar("flow_ms", image_size, num_classes)
        flow.train()
        with torch.no_grad():
            x_logit, _ = images_to_logit(x, alpha=flow.logit_alpha, dequantize=False)
            flow._forward_flow(x_logit, breed)
        flow.eval()
        escritos.append(
            _exportar(
                ExportFlowMS(flow),
                (x, breed),
                out_dir / "flow_ms.onnx",
                ["imagen", "clase"],
                ["z", "logdet_flujo", "logdet_logit"],
                opset,
            )
        )

    return escritos


def main() -> None:
    p = argparse.ArgumentParser(
        description="Exporta ae, vae, cgan, ddpm_unet y flow_ms a ONNX (Netron)"
    )
    p.add_argument(
        "--out",
        default=str(REPO / "diagramas" / "onnx"),
        help="Directorio de salida (por defecto: diagramas/onnx)",
    )
    p.add_argument("--image-size", type=int, default=32)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--opset", type=int, default=17)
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

    escritos = exportar(
        Path(args.out),
        image_size=args.image_size,
        num_classes=args.num_classes,
        opset=args.opset,
        familias=familias,
    )
    for path in escritos:
        print(f"guardado {path}")


if __name__ == "__main__":
    main()
