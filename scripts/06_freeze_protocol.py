#!/usr/bin/env python3
"""Etapa 6: congela configs/experiment.yaml a partir de costos del piloto."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genpets.common.config import save_yaml
from genpets.common.paths import configs_dir, data_dir, runs_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-dir", default=None)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--min-complete-blocks", type=int, default=5)
    p.add_argument("--n-per-breed", type=int, default=20)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--families", default="cgan,ae,vae,ddpm,flow")
    args = p.parse_args()

    pilot_dir = Path(args.pilot_dir or runs_dir() / "pilot")
    costs = {}
    if pilot_dir.exists():
        for fam_dir in pilot_dir.iterdir():
            s = fam_dir / "summary.json"
            if s.exists():
                costs[fam_dir.name] = json.loads(s.read_text())

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    # EBM excluido por defecto
    exp = {
        "dataset": str(data_dir() / f"segmentado_{args.resolution}_v1"),
        "resolution": args.resolution,
        "device": "mps",
        "families": families,
        "ebm_included": False,
        "ebm_note": "Pendiente de material de la disciplina; demas familias avanzan.",
        "epochs": args.epochs,
        "batch_size": 32,
        "lr": 0.0002,
        "n_per_breed_eval": args.n_per_breed,
        "blocks": args.blocks,
        "min_complete_blocks": args.min_complete_blocks,
        "failure_policy": {
            "resume": True,
            "retries": 1,
            "incomplete_blocks": "exclude_without_imputation",
        },
        "checkpoint_selection": {
            "primary": "val_metric_or_frechet_internal",
            "tie_break": "adherence_macro",
        },
        "frechet": {
            "implementation": "genpets.eval.fid.InternalFrechetInceptionV3",
            "label": "variante_interna_frechet",
            "extractor": "torchvision.inception_v3",
            "weights": "Inception_V3_Weights.IMAGENET1K_V1",
            "feature_layer": "avgpool_2048",
        },
        "test_policy": {
            "audit_and_prepare_allowed": True,
            "performance_metrics_only_after_freeze": True,
            "metrics_stage": 8,
        },
        "pilot_costs": costs,
        "base_seed": 2026,
    }
    out = configs_dir() / "experiment.yaml"
    save_yaml(out, exp)
    note = configs_dir() / "TEST_RESERVED.md"
    note.write_text(
        "# Reserva del conjunto de test\n\n"
        "La auditoria y preparacion de archivos de test estan permitidas.\n"
        "Las metricas de desempeno en test (clasificador y generadores) solo se\n"
        "calculan en la etapa 8, tras congelar este protocolo y los modelos.\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")
    print(json.dumps({"families": families, "blocks": args.blocks, "ebm_included": False}, indent=2))


if __name__ == "__main__":
    main()
