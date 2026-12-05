#!/usr/bin/env python3
"""Gera figuras PlotNeuralNet (TikZ) a partir dos modelos PyTorch.

Traça o forward com hooks nos módulos folha e escreve um .tex autônomo
com o estilo de caixas 3D do PlotNeuralNet. Não modifica os modelos.
Hiperparâmetros = protocolo Fashion 32×32.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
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

# Camadas que não mudam a geometria do mapa e saturam a figura.
IGNORAR_POR_PADRAO = (
    "ReLU",
    "LeakyReLU",
    "SiLU",
    "Tanh",
    "Sigmoid",
    "GELU",
    "Dropout",
    "Flatten",
    "Identity",
    "BatchNorm2d",
    "GroupNorm",
    "LayerNorm",
)

PREAMBULO = r"""\documentclass[border=8pt,tikz]{standalone}
\usepackage{tikz}
\usetikzlibrary{quotes,arrows.meta,positioning,calc,3d}

\def\ConvColor{rgb,255:red,255;green,210;blue,50}
\def\DeconvColor{rgb,255:red,120;green,180;blue,255}
\def\PoolColor{rgb,255:red,200;green,40;blue,40}
\def\LinearColor{rgb,255:red,255;green,80;blue,220}
\def\EmbeddingColor{rgb,255:red,40;green,40;blue,160}
\def\NormColor{rgb,255:red,160;green,40;blue,40}
\def\ActColor{rgb,255:red,255;green,100;blue,0}
\def\EdgeColor{rgb,255:red,80;green,80;blue,80}

\newcommand{\midarrow}{\tikz \draw[-Stealth,line width=0.8mm,draw=\EdgeColor] (-0.3,0) -- ++(0.3,0);}

\tikzset{Box/.pic={
    \tikzset{/boxblock/.cd,#1}
    \tikzstyle{box}=[every edge/.append style={pic actions, densely dashed, opacity=.7},fill opacity=\opacity, pic actions,fill=\fill]
    \pgfmathsetmacro{\y}{\cubey*\scale}
    \pgfmathsetmacro{\z}{\cubez*\scale}
    \pgfmathsetmacro{\x}{\cubex*\scale}
    \coordinate (a) at (0, \y/2, \z/2);
    \coordinate (b) at (0,-\y/2, \z/2);
    \coordinate (c) at (\x,-\y/2, \z/2);
    \coordinate (d) at (\x, \y/2, \z/2);
    \coordinate (e) at (\x, \y/2,-\z/2);
    \coordinate (f) at (\x,-\y/2,-\z/2);
    \coordinate (g) at (0,-\y/2,-\z/2);
    \coordinate (h) at (0, \y/2,-\z/2);
    \draw[box] (d)--(a)--(b)--(c)--cycle (d)--(a)--(h)--(e)--cycle;
    \draw[box] (f) edge (g) (b) edge (g) (h) edge (g);
    \draw[box] (d)--(e)--(f)--(c)--cycle;
    \path (c) edge ["\small\zlabel"',pos=0,sloped] (f);
    \path (b) edge ["\ylabel",midway] (a);
    \path (\x/2,-\y/2,\z/2) +(0,-26pt) coordinate (cap)
        edge ["\textcolor{black}{\tiny \caption}"'] (cap);
    \coordinate (\name-west) at (0,0,0);
    \coordinate (\name-east) at (\x,0,0);
    \coordinate (\name-anchor) at (\x/2,0,0);
},
/boxblock/.search also={/tikz},
/boxblock/.cd,
width/.store in=\cubex,
height/.store in=\cubey,
depth/.store in=\cubez,
scale/.store in=\scale,
ylabel/.store in=\ylabel,
zlabel/.store in=\zlabel,
caption/.store in=\caption,
name/.store in=\name,
fill/.store in=\fill,
opacity/.store in=\opacity,
fill=\ConvColor,
opacity=0.45,
width=4,
height=16,
depth=16,
scale=.18,
ylabel=,
zlabel=,
caption=,
name=,
}

\tikzset{RightBandedBox/.pic={
    \tikzset{/bandblock/.cd,#1}
    \tikzstyle{box}=[every edge/.append style={pic actions, densely dashed, opacity=.7},fill opacity=\opacity, pic actions,fill=\fill]
    \tikzstyle{band}=[every edge/.append style={pic actions, densely dashed, opacity=.7},fill opacity=0.7, pic actions,fill=\bandfill,draw=\bandfill]
    \pgfmathsetmacro{\y}{\cubey*\scale}
    \pgfmathsetmacro{\z}{\cubez*\scale}
    \pgfmathsetmacro{\x}{\cubex*\scale}
    \coordinate (a) at (0, \y/2, \z/2);
    \coordinate (art) at (\x*2/3, \y/2, \z/2);
    \coordinate (b) at (0,-\y/2, \z/2);
    \coordinate (brt) at (\x*2/3,-\y/2, \z/2);
    \coordinate (c) at (\x,-\y/2, \z/2);
    \coordinate (d) at (\x, \y/2, \z/2);
    \coordinate (e) at (\x, \y/2,-\z/2);
    \coordinate (f) at (\x,-\y/2,-\z/2);
    \coordinate (g) at (0,-\y/2,-\z/2);
    \coordinate (h) at (0, \y/2,-\z/2);
    \coordinate (hrt) at (\x*2/3, \y/2,-\z/2);
    \draw[box] (d)--(a)--(b)--(c)--cycle (d)--(a)--(h)--(e)--cycle;
    \draw[box] (f) edge (g) (b) edge (g) (h) edge (g);
    \draw[band] (d)--(art)--(brt)--(c)--cycle (d)--(art)--(hrt)--(e)--cycle;
    \draw[box,fill opacity=0] (d)--(a)--(b)--(c)--cycle (d)--(a)--(h)--(e)--cycle;
    \draw[box] (d)--(e)--(f)--(c)--cycle;
    \draw[band] (d)--(e)--(f)--(c)--cycle;
    \path (c) edge ["\small\zlabel"',pos=0,sloped] (f);
    \path (b) edge ["\ylabel",midway] (a);
    \path (\x/2,-\y/2,\z/2) +(0,-26pt) coordinate (cap)
        edge ["\textcolor{black}{\tiny \caption}"'] (cap);
    \coordinate (\name-west) at (0,0,0);
    \coordinate (\name-east) at (\x,0,0);
    \coordinate (\name-anchor) at (\x/2,0,0);
},
/bandblock/.search also={/tikz},
/bandblock/.cd,
width/.store in=\cubex,
height/.store in=\cubey,
depth/.store in=\cubez,
scale/.store in=\scale,
ylabel/.store in=\ylabel,
zlabel/.store in=\zlabel,
caption/.store in=\caption,
name/.store in=\name,
fill/.store in=\fill,
bandfill/.store in=\bandfill,
opacity/.store in=\opacity,
fill=\ConvColor,
bandfill=\ActColor,
opacity=0.45,
width=4,
height=16,
depth=16,
scale=.18,
ylabel=,
zlabel=,
caption=,
name=,
}
"""


@dataclass
class Passo:
    tipo: str
    forma: tuple[int, ...]


class TracoAE(nn.Module):
    def __init__(self, model: ConditionalAE):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor):
        return self.model(x, breed_idx)


class TracoVAE(nn.Module):
    def __init__(self, model: CondVAE):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, breed_idx: torch.Tensor):
        return self.model(x, breed_idx)


class TracoCGANGerador(nn.Module):
    def __init__(self, model: ConditionalCGAN):
        super().__init__()
        self.G = model.G

    def forward(self, z: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        return self.G(z, breed_idx)


class TracoCGANDiscriminador(nn.Module):
    def __init__(self, model: ConditionalCGAN):
        super().__init__()
        self.D = model.D

    def forward(self, img: torch.Tensor, breed_idx: torch.Tensor) -> torch.Tensor:
        return self.D(img, breed_idx)


class TracoDDPMUnet(nn.Module):
    def __init__(self, model: CondDDPMUnet):
        super().__init__()
        self.unet = model.unet

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, breed_idx: torch.Tensor
    ) -> torch.Tensor:
        return self.unet(x, t, breed_idx)


class TracoFlowMS(nn.Module):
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


def _primeiro_tensor(obj) -> torch.Tensor | None:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            achado = _primeiro_tensor(item)
            if achado is not None:
                return achado
    return None


def _eh_folha(module: nn.Module) -> bool:
    return next(module.children(), None) is None


def tracar(
    modelo: nn.Module,
    args: tuple[torch.Tensor, ...],
    ignorar: tuple[str, ...],
) -> list[Passo]:
    passos: list[Passo] = []
    handles = []

    def hook(module: nn.Module, _inputs, output) -> None:
        tipo = type(module).__name__
        if tipo in ignorar:
            return
        tensor = _primeiro_tensor(output)
        if tensor is None:
            return
        forma = tuple(int(d) for d in tensor.shape)
        passos.append(Passo(tipo=tipo, forma=forma))

    for _nome, module in modelo.named_modules():
        if _eh_folha(module):
            handles.append(module.register_forward_hook(hook))

    modelo.eval()
    with torch.inference_mode():
        modelo(*args)

    for handle in handles:
        handle.remove()
    return passos


def _dimensoes(forma: tuple[int, ...]) -> tuple[float, float, str, str]:
    """Devolve altura, profundidade, rótulo espacial e rótulo de canais."""
    if len(forma) >= 4:
        espacial = forma[-2]
        canais = forma[-3]
        alto = max(6.0, min(28.0, 4.0 + espacial * 0.55))
        profundidade = max(4.0, min(26.0, 3.0 + math.log2(canais + 1) * 3.2))
        return alto, profundidade, str(espacial), str(canais)
    if len(forma) == 3:
        espacial = forma[-1]
        canais = forma[-2]
        alto = max(6.0, min(24.0, 4.0 + espacial * 0.35))
        profundidade = max(4.0, min(22.0, 3.0 + math.log2(canais + 1) * 3.0))
        return alto, profundidade, str(espacial), str(canais)
    unidades = forma[-1] if forma else 1
    alto = 8.0
    profundidade = max(4.0, min(22.0, 3.0 + math.log2(unidades + 1) * 2.4))
    return alto, profundidade, "", str(unidades)


def _estilo(tipo: str) -> tuple[str, str, str, float]:
    if tipo == "Conv2d":
        return "RightBandedBox", r"\ConvColor", r"\ActColor", 4.2
    if tipo == "ConvTranspose2d":
        return "RightBandedBox", r"\DeconvColor", r"\ActColor", 4.2
    if "Pool" in tipo:
        return "Box", r"\PoolColor", r"\PoolColor", 3.2
    if tipo == "Linear":
        return "Box", r"\LinearColor", r"\LinearColor", 2.4
    if tipo == "Embedding":
        return "Box", r"\EmbeddingColor", r"\EmbeddingColor", 2.2
    if "Norm" in tipo or tipo == "ActNorm":
        return "Box", r"\NormColor", r"\NormColor", 2.6
    if tipo in ("ReLU", "LeakyReLU", "SiLU", "Tanh", "Sigmoid", "GELU"):
        return "Box", r"\ActColor", r"\ActColor", 2.0
    return "Box", r"\ConvColor", r"\ConvColor", 3.0


def _nome_curto(tipo: str) -> str:
    curtos = {
        "Conv2d": "Conv",
        "ConvTranspose2d": "Deconv",
        "Linear": "FC",
        "Embedding": "Emb",
        "ActNorm": "ActNorm",
        "SinusoidalTimeEmb": "TimeEmb",
    }
    return curtos.get(tipo, tipo.replace("_", r"\_"))


def _caption(passo: Passo) -> str:
    forma = "x".join(str(d) for d in passo.forma[1:]) if len(passo.forma) > 1 else str(passo.forma[0])
    return f"{_nome_curto(passo.tipo)} {forma}"


def render_tex(passos: list[Passo], titulo: str) -> str:
    if not passos:
        raise RuntimeError(f"nenhuma camada traçada para {titulo}")

    linhas = [
        PREAMBULO,
        r"\begin{document}",
        r"\begin{tikzpicture}",
        r"\tikzstyle{connection}=[ultra thick,draw=\EdgeColor,opacity=0.75]",
        rf"\node[anchor=south] at (0,4.8) {{\textbf{{{titulo}}}}};",
    ]
    anterior = None
    for i, passo in enumerate(passos):
        nome = f"b{i}"
        alto, profundidade, ylabel, zlabel = _dimensoes(passo.forma)
        pic, fill, band, largura = _estilo(passo.tipo)
        caption = _caption(passo)
        opts = (
            f"name={nome}, width={largura:.2f}, height={alto:.2f}, "
            f"depth={profundidade:.2f}, fill={{{fill}}}, caption={{{caption}}}, "
            f"ylabel={{{ylabel}}}, zlabel={{{zlabel}}}"
        )
        if pic == "RightBandedBox":
            opts += f", bandfill={{{band}}}"
        if anterior is None:
            linhas.append(rf"\pic at (0,0) {{{pic}={{{opts}}}}};")
        else:
            linhas.append(
                rf"\pic[shift={{(1.85,0)}}] at ({anterior}-east) {{{pic}={{{opts}}}}};"
            )
            linhas.append(
                rf"\draw[connection] ({anterior}-east) -- node {{\midarrow}} ({nome}-west);"
            )
        anterior = nome

    linhas.extend([r"\end{tikzpicture}", r"\end{document}", ""])
    return "\n".join(linhas)


def _compilar(tex_path: Path) -> Path:
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise SystemExit("pdflatex não encontrado; o .tex foi gerado sem PDF")
    cmd = [
        pdflatex,
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={tex_path.parent}",
        str(tex_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log = tex_path.with_suffix(".log")
        cauda = ""
        if log.exists():
            cauda = "\n".join(log.read_text(errors="replace").splitlines()[-40:])
        raise SystemExit(f"pdflatex falhou em {tex_path.name}\n{cauda}\n{proc.stdout[-2000:]}")
    for sufixo in (".aux", ".log"):
        lixo = tex_path.with_suffix(sufixo)
        if lixo.exists():
            lixo.unlink()
    return tex_path.with_suffix(".pdf")


def _png(pdf_path: Path) -> Path | None:
    magick = shutil.which("magick") or shutil.which("convert")
    if magick is None:
        return None
    png_path = pdf_path.with_suffix(".png")
    proc = subprocess.run(
        [
            magick,
            "-density",
            "140",
            str(pdf_path),
            "-background",
            "white",
            "-alpha",
            "remove",
            "-alpha",
            "off",
            "-quality",
            "90",
            str(png_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not png_path.exists():
        return None
    return png_path


def gerar(
    out_dir: Path,
    image_size: int = 32,
    num_classes: int = 10,
    familias: tuple[str, ...] = FAMILIAS,
    detalhe: bool = False,
    compilar: bool = True,
    png: bool = True,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ignorar = () if detalhe else IGNORAR_POR_PADRAO
    batch = 1
    x = torch.zeros(batch, 3, image_size, image_size)
    breed = torch.zeros(batch, dtype=torch.long)
    escritos: list[Path] = []

    casos: list[tuple[str, nn.Module, tuple[torch.Tensor, ...]]] = []

    if "ae" in familias:
        casos.append(
            ("ae", TracoAE(_instanciar("ae", image_size, num_classes)), (x, breed))
        )
    if "vae" in familias:
        casos.append(
            ("vae", TracoVAE(_instanciar("vae", image_size, num_classes)), (x, breed))
        )
    if "cgan" in familias:
        cgan = _instanciar("cgan", image_size, num_classes)
        z = torch.zeros(batch, cgan.z_dim)
        casos.append(("cgan_gerador", TracoCGANGerador(cgan), (z, breed)))
        casos.append(("cgan_discriminador", TracoCGANDiscriminador(cgan), (x, breed)))
    if "ddpm_unet" in familias:
        model = TracoDDPMUnet(_instanciar("ddpm_unet", image_size, num_classes))
        t = torch.zeros(batch, dtype=torch.long)
        casos.append(("ddpm_unet", model, (x, t, breed)))
    if "flow_ms" in familias:
        flow = _instanciar("flow_ms", image_size, num_classes)
        flow.train()
        with torch.no_grad():
            x_logit, _ = images_to_logit(x, alpha=flow.logit_alpha, dequantize=False)
            flow._forward_flow(x_logit, breed)
        flow.eval()
        casos.append(("flow_ms", TracoFlowMS(flow), (x, breed)))

    for nome, modelo, args in casos:
        passos = tracar(modelo, args, ignorar)
        tex_path = out_dir / f"{nome}.tex"
        tex_path.write_text(render_tex(passos, nome.replace("_", " ")), encoding="utf-8")
        escritos.append(tex_path)
        if compilar:
            pdf_path = _compilar(tex_path)
            escritos.append(pdf_path)
            if png:
                png_path = _png(pdf_path)
                if png_path is not None:
                    escritos.append(png_path)
    return escritos


def main() -> None:
    p = argparse.ArgumentParser(
        description="Gera figuras PlotNeuralNet (TikZ) de ae, vae, cgan, ddpm_unet e flow_ms"
    )
    p.add_argument(
        "--out",
        default=str(REPO / "diagramas" / "plotneuralnet"),
        help="Diretório de saída (padrão: diagramas/plotneuralnet)",
    )
    p.add_argument("--image-size", type=int, default=32)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument(
        "--families",
        default=",".join(FAMILIAS),
        help="Lista CSV: ae,vae,cgan,ddpm_unet,flow_ms",
    )
    p.add_argument(
        "--detalhe",
        action="store_true",
        help="Inclui ativações, normas e flatten",
    )
    p.add_argument(
        "--sem-pdf",
        action="store_true",
        help="Escreve só o .tex, sem compilar com pdflatex",
    )
    p.add_argument(
        "--sem-png",
        action="store_true",
        help="Não rasteriza o PDF em PNG",
    )
    args = p.parse_args()
    familias = tuple(f.strip() for f in args.families.split(",") if f.strip())
    desconhecidas = [f for f in familias if f not in FAMILIAS]
    if desconhecidas:
        raise SystemExit(f"famílias não suportadas: {desconhecidas}")

    escritos = gerar(
        Path(args.out),
        image_size=args.image_size,
        num_classes=args.num_classes,
        familias=familias,
        detalhe=args.detalhe,
        compilar=not args.sem_pdf,
        png=not args.sem_png,
    )
    for path in escritos:
        print(f"salvo {path}")


if __name__ == "__main__":
    main()
