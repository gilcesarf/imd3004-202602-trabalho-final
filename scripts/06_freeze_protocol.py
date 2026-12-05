#!/usr/bin/env python3
"""Etapa 6: congela experiment.yaml (pets) ou experiment_fashion.yaml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genpets.common.config import save_yaml
from genpets.common.paths import configs_dir, data_dir, runs_dir
from genpets.data.dataset import is_fashion_dataset, resolve_class_names
from genpets.train.fashion_protocol import FASHION_DEFAULT_FAMILIES, resolve_fashion_families
from genpets.train.stopctl import abort_if_stop_requested


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-dir", default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--out", default=None, help="Caminho YAML de saída")
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--min-complete-blocks", type=int, default=5)
    p.add_argument("--n-per-breed", type=int, default=20)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument(
        "--families",
        default=",".join(FASHION_DEFAULT_FAMILIES),
    )
    p.add_argument("--protocol-id", default="fashion_v1")
    p.add_argument(
        "--b-hours",
        type=float,
        default=None,
        help="Orçamento de parede B (horas) por família/bloco (documentação)",
    )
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

    raw = [f.strip() for f in args.families.split(",") if f.strip()]
    families = resolve_fashion_families(raw, fashion=fashion) if fashion else raw
    resolution = 32 if fashion else args.resolution

    # epochs_per_family a partir de summaries do piloto se existirem target_epochs / epochs
    epochs_per_family: dict[str, int] = {}
    for fam in families:
        note = pilot_dir / fam / "pilot_note.json"
        summ = pilot_dir / fam / "summary.json"
        n = None
        if note.exists():
            n = json.loads(note.read_text()).get("target_epochs")
        if n is None and summ.exists():
            n = json.loads(summ.read_text()).get("epochs")
        if n is not None:
            epochs_per_family[fam] = int(n)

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
        gen_eval = {"epochs": []}  # fallback global; preferir gen_eval_per_family
        gen_eval_per_family: dict = {}  # preencher após piloto (épocas 0-based)
        checkpoint_selection = {
            "primary": "frechet_fashion_clf",
            "tie_break": "adherence_f1_macro_then_oldest_epoch",
        }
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
        gen_eval = None
        checkpoint_selection = {
            "primary": "val_metric_or_frechet_internal",
            "tie_break": "adherence_macro",
        }

    exp = {
        "dataset": str(dataset.resolve()),
        "dataset_id": "fashion_mnist" if fashion else "pets",
        "class_names": resolve_class_names(dataset),
        "resolution": resolution,
        "device": "mps",
        "families": families,
        "ebm_included": False,
        "ebm_note": "Pendente de material da disciplina; demais famílias avançam.",
        "epochs": args.epochs,
        "epochs_per_family": epochs_per_family,
        "B_hours_per_family_block": args.b_hours,
        "batch_size": 32,
        "lr": 0.0002,
        "n_per_breed_eval": args.n_per_breed,
        "blocks": args.blocks,
        "min_complete_blocks": args.min_complete_blocks,
        "runs_namespace": runs_namespace,
        "protocol_id": args.protocol_id if fashion else None,
        "failure_policy": {
            "resume": True,
            "retries": 1,
            "incomplete_blocks": "exclude_without_imputation",
        },
        "checkpoint_selection": checkpoint_selection,
        "frechet": frechet,
        "test_policy": {
            "audit_and_prepare_allowed": True,
            "performance_metrics_only_after_freeze": True,
            "metrics_stage": 8,
        },
        "pilot_costs": costs,
        "base_seed": 2026,
    }
    if gen_eval is not None:
        exp["gen_eval"] = gen_eval
    if fashion:
        exp["gen_eval_per_family"] = gen_eval_per_family
    save_yaml(out, exp)
    if not fashion:
        note = configs_dir() / "TEST_RESERVED.md"
        note.write_text(
            "# Reserva do conjunto de teste\n\n"
            "A auditoria e a preparação dos arquivos de teste estão permitidas.\n"
            "As métricas de desempenho em teste (classificador e geradores) só são\n"
            "calculadas na etapa 8, depois de congelar este protocolo e os modelos.\n",
            encoding="utf-8",
        )
    else:
        note = configs_dir() / "TEST_RESERVED_FASHION.md"
        note.write_text(
            "# Reserva do test Fashion-MNIST\n\n"
            "O split test oficial não se usa para seleção de modelos.\n"
            "Métricas de desempenho em test só na etapa 8 do pipeline Fashion.\n",
            encoding="utf-8",
        )
    print(f"wrote {out}")
    print(
        json.dumps(
            {
                "families": families,
                "blocks": args.blocks,
                "dataset_id": exp["dataset_id"],
                "protocol_id": exp.get("protocol_id"),
                "epochs_per_family": epochs_per_family,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
