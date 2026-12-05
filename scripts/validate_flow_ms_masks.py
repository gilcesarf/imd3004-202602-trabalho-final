#!/usr/bin/env python3
"""Valida máscaras de acoplamento do CondRealNVPMS.

Verifica:
1) paridade correta em CouplingStack (cb e ch alternam as metades);
2) cobertura: nenhuma coordenada vai ao latente sem passar por algum acoplamento s/t;
3) invertibilidade: reverse(forward(x)) ~ x no espaço logit e os logdets se cancelam.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genpets.models.flow_ms import (  # noqa: E402
    ChannelCoupling,
    CheckerboardCoupling,
    CondRealNVPMS,
    CouplingStack,
    images_to_logit,
    squeeze2x2,
)


def _cb_transform_mask(c: int, h: int, w: int, even_sum: bool) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    identity = (yy + xx) % 2 == 0
    if not even_sum:
        identity = ~identity
    inv = ~identity
    return inv.view(1, h, w).expand(c, h, w).contiguous()


def _ch_transform_mask(c: int, h: int, w: int, layer: ChannelCoupling) -> torch.Tensor:
    m = torch.zeros(c, h, w, dtype=torch.bool)
    if layer.mask_even or layer.c_a != layer.c_b:
        m[layer.c_a :] = True
    else:
        m[: layer.c_a] = True
    return m


def _apply_stack_coverage(touched: torch.Tensor, stack: CouplingStack) -> torch.Tensor:
    c, h, w = touched.shape
    out = touched.clone()
    for layer in stack.layers:
        if isinstance(layer, CheckerboardCoupling):
            out = out | _cb_transform_mask(c, h, w, layer.even_sum)
        elif isinstance(layer, ChannelCoupling):
            out = out | _ch_transform_mask(c, h, w, layer)
        else:
            raise TypeError(type(layer))
    return out


def assert_stack_parity(stack: CouplingStack, label: str) -> dict:
    cbs = [(i, ly) for i, ly in enumerate(stack.layers) if isinstance(ly, CheckerboardCoupling)]
    chs = [(i, ly) for i, ly in enumerate(stack.layers) if isinstance(ly, ChannelCoupling)]
    cb_flags = [ly.even_sum for _, ly in cbs]
    ch_flags = [ly.mask_even for _, ly in chs]
    ok_cb = len(set(cb_flags)) == len(cb_flags) if len(cb_flags) > 1 else True
    ok_ch = True
    if len(chs) > 1:
        # Com C par, mask_even deve alternar; com C ímpar o corte já muda
        ok_ch = len(set(ch_flags)) == len(ch_flags)
    info = {
        "label": label,
        "kinds": list(stack.kinds),
        "cb_even_sum": cb_flags,
        "ch_mask_even": ch_flags,
        "cb_alternates": ok_cb,
        "ch_alternates": ok_ch,
    }
    if not (ok_cb and ok_ch):
        raise AssertionError(f"paridade falhou em {label}: {info}")
    return info


def check_coverage(model: CondRealNVPMS) -> dict:
    parity_reports = [assert_stack_parity(model.fullres, "fullres")]
    touched = torch.zeros(3, model.image_size, model.image_size, dtype=torch.bool)
    touched = _apply_stack_coverage(touched, model.fullres)

    uncovered_factor_outs: list[dict] = []
    h_touch = touched
    for s, block in enumerate(model.scales):
        parity_reports.append(assert_stack_parity(block.stack, f"scale{s}"))
        if block.do_squeeze:
            # squeeze2x2 sobre (C,H,W) via batch fingido
            t4 = h_touch.unsqueeze(0)
            h_touch = squeeze2x2(t4.float()).squeeze(0).bool()
        h_touch = _apply_stack_coverage(h_touch, block.stack)
        if s < model.n_scales - 1:
            z_part, h_touch = h_touch.chunk(2, dim=0)
            n_bad = int((~z_part).sum().item())
            if n_bad:
                uncovered_factor_outs.append(
                    {
                        "scale": s,
                        "uncovered": n_bad,
                        "factor_out_numel": int(z_part.numel()),
                    }
                )
    n_final_bad = int((~h_touch).sum().item())
    total = 3 * model.image_size * model.image_size
    covered = total - sum(r["uncovered"] for r in uncovered_factor_outs) - n_final_bad
    # Recalcular covered de forma direta: coords nunca fatoradas sem touch
    report = {
        "image_numel": total,
        "uncovered_factor_outs": uncovered_factor_outs,
        "uncovered_final": n_final_bad,
        "ok": not uncovered_factor_outs and n_final_bad == 0,
        "parity": parity_reports,
        "approx_covered_before_exit": covered,
    }
    if not report["ok"]:
        raise AssertionError(f"cobertura incompleta: {report}")
    return report


def check_invertibility(
    model: CondRealNVPMS,
    batch: int = 4,
    tol: float = 1e-4,
    device: torch.device | None = None,
) -> dict:
    device = device or torch.device("cpu")
    model = model.to(device)
    model.eval()
    # Inicializar ActNorm com um forward de treinamento curto
    model.train()
    x = torch.randn(batch, 3, model.image_size, model.image_size, device=device).clamp(-0.9, 0.9)
    breed = torch.randint(0, model.num_breeds, (batch,), device=device)
    with torch.no_grad():
        _ = model.nll(x, breed)
    model.eval()

    with torch.no_grad():
        x = torch.randn(batch, 3, model.image_size, model.image_size, device=device).clamp(-0.9, 0.9)
        breed = torch.randint(0, model.num_breeds, (batch,), device=device)
        x_logit, _ = images_to_logit(x, alpha=model.logit_alpha, dequantize=False)
        z, ld_f = model._forward_flow(x_logit, breed)
        x_rec, ld_r = model._reverse_flow(z, breed)
        err = (x_rec - x_logit).abs().max().item()
        ld_sum = (ld_f + ld_r).abs().max().item()
    report = {
        "max_abs_recon_err": err,
        "max_abs_logdet_sum": ld_sum,
        "tol": tol,
        "ok": err < tol and ld_sum < tol * 10,
    }
    if not report["ok"]:
        raise AssertionError(f"invertibilidade falhou: {report}")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image-size", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None, help="JSON de relatório (opcional)")
    args = p.parse_args()

    model = CondRealNVPMS(num_breeds=10, image_size=args.image_size)
    cov = check_coverage(model)
    inv = check_invertibility(model, device=torch.device(args.device))
    report = {"coverage": cov, "invertibility": inv, "ok": cov["ok"] and inv["ok"]}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
