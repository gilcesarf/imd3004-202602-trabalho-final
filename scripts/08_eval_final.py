#!/usr/bin/env python3
"""Etapa 8: metricas de test (clasificador + generadores) y curvas."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from genpets.common.config import load_yaml
from genpets.common.paths import assets_dir, configs_dir, repo_root, runs_dir
from genpets.eval.adherence import evaluate_classifier_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-per-breed", type=int, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config or configs_dir() / "experiment.yaml")
    dataset = Path(cfg["dataset"])
    n_per = int(args.n_per_breed or cfg.get("n_per_breed_eval", 20))
    device = args.device or cfg.get("device")
    resolution = int(cfg.get("resolution", 128))
    eval_root = runs_dir() / "eval_final"
    eval_root.mkdir(parents=True, exist_ok=True)

    # 1) clasificador en TEST (diferido desde etapa 3)
    clf = assets_dir() / "weights" / "classifier_frozen.pt"
    clf_test = evaluate_classifier_split(clf, dataset, split="test", device=device)
    (eval_root / "classifier_test.json").write_text(
        json.dumps(clf_test, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2) evaluar cada bloque/modelo completo
    main_root = runs_dir() / "main"
    rows = []
    for block_dir in sorted(main_root.glob("block_*")):
        complete = json.loads((block_dir / "block_complete.json").read_text())
        if not complete.get("complete"):
            continue
        b = int(block_dir.name.split("_")[1])
        for fam in cfg["families"]:
            ckpt = block_dir / fam / "best.pt"
            if not ckpt.exists():
                ckpt = block_dir / fam / "last.pt"
            out = eval_root / f"block_{b:02d}" / fam
            cmd = [
                sys.executable,
                str(repo_root() / "scripts" / "05_generate_eval.py"),
                "--family",
                fam,
                "--ckpt",
                str(ckpt),
                "--dataset",
                str(dataset),
                "--split-ref",
                "test",
                "--n-per-breed",
                str(n_per),
                "--out",
                str(out),
                "--classifier",
                str(clf),
                "--resolution",
                str(resolution),
            ]
            if device:
                cmd += ["--device", str(device)]
            subprocess.check_call(cmd)
            metrics = json.loads((out / "metrics.json").read_text())
            rows.append(
                {
                    "block": b,
                    "model": fam,
                    "frechet_internal": metrics["frechet"]["frechet_internal"],
                    "precision": metrics["prdc"]["precision"],
                    "recall": metrics["prdc"]["recall"],
                    "adherence_acc": metrics["adherence"]["accuracy"],
                    "adherence_f1": metrics["adherence"]["f1_macro"],
                }
            )
            # curvas
            hist = block_dir / fam / "history.csv"
            if hist.exists():
                subprocess.check_call(
                    [
                        sys.executable,
                        str(repo_root() / "scripts" / "plot_curves.py"),
                        "--history",
                        str(hist),
                        "--out",
                        str(out / "curves.png"),
                        "--title",
                        f"{fam} block{b}",
                    ]
                )

    df = pd.DataFrame(rows)
    df.to_csv(eval_root / "metrics_by_block_model.csv", index=False)
    summary = {
        "n_rows": len(df),
        "classifier_test": clf_test,
        "note": "Interpretar Frechet interno junto con adherencia, precision y recall.",
        "test_n_note": "Referencia test ~300 originales antes de exclusiones.",
    }
    (eval_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(df.to_string(index=False) if len(df) else "sin filas")


if __name__ == "__main__":
    main()
