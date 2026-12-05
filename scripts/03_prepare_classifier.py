#!/usr/bin/env python3
"""Etapa 3: converter pesos IMD1114, avaliar na validação segmentada e congelar.

Não calcula métricas de test (reservadas à etapa 8).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from genpets.common.paths import assets_dir, data_dir, runs_dir
from genpets.data.dataset import BREED_NAMES
from genpets.eval.adherence import evaluate_classifier_split
from genpets.models.classifier import (
    FINAL_CONFIG,
    MultiTaskCNNConfig,
    TransferMultiTaskCNN,
    build_classifier,
    load_classifier_checkpoint,
    save_classifier_checkpoint,
)


def convert_legacy_pickle(src: Path, dst: Path) -> None:
    """Carrega o .pt legado (dict com model_state_dict) e grava checkpoint local."""
    import __main__

    __main__.TransferMultiTaskCNN = TransferMultiTaskCNN
    __main__.MultiTaskCNNConfig = MultiTaskCNNConfig
    globals()["TransferMultiTaskCNN"] = TransferMultiTaskCNN
    globals()["MultiTaskCNNConfig"] = MultiTaskCNNConfig

    obj = torch.load(src, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        cfg = obj.get("config", FINAL_CONFIG)
        if isinstance(cfg, dict):
            cfg = MultiTaskCNNConfig(**cfg)
        cfg.use_pretrained_weights = False
        model = TransferMultiTaskCNN(num_breeds=10, config=cfg)
        model.load_state_dict(obj["model_state_dict"], strict=True)
    elif isinstance(obj, dict) and "state_dict" in obj:
        model = load_classifier_checkpoint(src)
    elif isinstance(obj, torch.nn.Module):
        model = build_classifier(num_breeds=10, pretrained_backbone=False)
        model.load_state_dict(obj.state_dict(), strict=False)
    else:
        raise TypeError(type(obj))
    save_classifier_checkpoint(
        dst,
        model,
        meta={
            "source": str(src.name),
            "decision": "pending_val_eval",
            "train_images": "data/train.csv (1400, não segmentadas no IMD1114)",
            "selection": "data/val.csv + kfold sobre kfold_train_val.csv",
            "test_held_out": True,
            "breeds": BREED_NAMES,
            "config": FINAL_CONFIG.__dict__,
        },
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--legacy-pt",
        default=str(assets_dir() / "weights" / "classifier_resnet50_multitask_016.pt"),
    )
    p.add_argument(
        "--out",
        default=str(assets_dir() / "weights" / "classifier_frozen.pt"),
    )
    p.add_argument(
        "--dataset",
        default=str(data_dir() / "segmentado_128_v1"),
    )
    p.add_argument("--skip-convert", action="store_true")
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_convert:
        convert_legacy_pickle(Path(args.legacy_pt), out)

    # Avaliação só em validação
    report = evaluate_classifier_split(out, Path(args.dataset), split="val")
    decision_dir = runs_dir() / "classifier"
    decision_dir.mkdir(parents=True, exist_ok=True)
    decision = {
        "checkpoint": str(out),
        "decision": "reuse_weights" if report["breed_f1_macro"] >= 0.5 else "needs_finetune",
        "val_metrics": report,
        "note": "Métricas de teste adiadas para a etapa 8. Ajustes só com train; seleção em val.",
        "overlap_audit": {
            "imd1114_train": "data/train.csv",
            "imd1114_val": "data/val.csv",
            "imd1114_kfold": "data/kfold_train_val.csv = train∪val",
            "test_isolated": True,
            "same_split_as_this_project": True,
        },
    }
    (decision_dir / "decision_val.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
