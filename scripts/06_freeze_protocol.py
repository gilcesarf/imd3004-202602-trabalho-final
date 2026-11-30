#!/usr/bin/env python3
"""Etapa 6: congela experiment.yaml (pets) o experiment_fashion.yaml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genpets.common.config import save_yaml
from genpets.common.paths import configs_dir, data_dir, runs_dir
from genpets.data.dataset import is_fashion_dataset, resolve_class_names
from genpets.train.stopctl import abort_if_stop_requested


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-dir", default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--out", default=None, help="Ruta YAML de salida")
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--min-complete-blocks", type=int, default=5)
    p.add_argument("--n-per-breed", type=int, default=20)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--families", default="cgan,ae,vae,ddpm,ddpm_unet,flow,flow_ms")
    args = p.parse_args()

    abort_if_stop_requested("freeze")

    dataset = Path(args.dataset or data_dir() / f"segmentado_{args.resolution}_v1")
    fashion = is_fashion_dataset(dataset)

    if args.pilot_dir:
        pilot_dir = Path(args.pilot_dir)
    elif fashion:
        pilot_dir = runs_dir() / "fashion_mnist" / "pilot"
    else:
        pilot_dir = runs_dir() / "pilot"

    costs = {}
    if pilot_dir.exists():
        for fam_dir in pilot_dir.iterdir():
            if not fam_dir.is_dir():
                continue
            s = fam_dir / "summary.json"
            if s.exists():
                costs[fam_dir.name] = json.loads(s.read_text())

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    resolution = 32 if fashion else args.resolution

    if fashion:
        frechet = {
            "implementation": "genpets.models.fashion_classifier.FashionFeatureExtractor",
            "label": "frechet_fashion_clf",
            "extractor": "FashionCNN.forward_features",
            "feature_layer": "proj",
            "weights": "assets/weights/fashion_classifier_frozen.pt",
        }
        out = Path(args.out or configs_dir() / "experiment_fashion.yaml")
        runs_namespace = "fashion_mnist"
    else:
        frechet = {
            "implementation": "genpets.eval.fid.InternalFrechetInceptionV3",
            "label": "variante_interna_frechet",
            "extractor": "torchvision.inception_v3",
            "weights": "Inception_V3_Weights.IMAGENET1K_V1",
            "feature_layer": "avgpool_2048",
        }
        out = Path(args.out or configs_dir() / "experiment.yaml")
        runs_namespace = "pets"

    exp = {
        "dataset": str(dataset.resolve()),
        "dataset_id": "fashion_mnist" if fashion else "pets",
        "class_names": resolve_class_names(dataset),
        "resolution": resolution,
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
        "runs_namespace": runs_namespace,
        "failure_policy": {
            "resume": True,
            "retries": 1,
            "incomplete_blocks": "exclude_without_imputation",
        },
        "checkpoint_selection": {
            "primary": "val_metric_or_frechet_fashion_clf" if fashion else "val_metric_or_frechet_internal",
            "tie_break": "adherence_macro",
        },
        "frechet": frechet,
        "test_policy": {
            "audit_and_prepare_allowed": True,
            "performance_metrics_only_after_freeze": True,
            "metrics_stage": 8,
        },
        "pilot_costs": costs,
        "base_seed": 2026,
    }
    save_yaml(out, exp)
    if not fashion:
        note = configs_dir() / "TEST_RESERVED.md"
        note.write_text(
            "# Reserva del conjunto de test\n\n"
            "La auditoria y preparacion de archivos de test estan permitidas.\n"
            "Las metricas de desempeno en test (clasificador y generadores) solo se\n"
            "calculan en la etapa 8, tras congelar este protocolo y los modelos.\n",
            encoding="utf-8",
        )
    else:
        note = configs_dir() / "TEST_RESERVED_FASHION.md"
        note.write_text(
            "# Reserva del test Fashion-MNIST\n\n"
            "El split test oficial no se usa para seleccion de modelos.\n"
            "Metricas de desempeno en test solo en la etapa 8 del pipeline Fashion.\n",
            encoding="utf-8",
        )
    print(f"wrote {out}")
    print(json.dumps({"families": families, "blocks": args.blocks, "dataset_id": exp["dataset_id"]}, indent=2))


if __name__ == "__main__":
    main()
