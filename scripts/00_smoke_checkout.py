#!/usr/bin/env python3
"""Smoke end-to-end: prep -> train -> generate -> eval -> plot (escala minima)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from genpets.common.paths import data_dir, repo_root, runs_dir


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)


def main() -> None:
    py = sys.executable
    root = repo_root()
    scripts = root / "scripts"

    # auditoria se faltar
    if not (data_dir() / "audit_v1" / "manifest.csv").exists():
        run([py, str(scripts / "01_audit.py")])

    # segmentação reduzida se faltar dataset
    seg = data_dir() / "segmentado_128_v1"
    if not (seg / "manifest.csv").exists():
        run(
            [
                py,
                str(scripts / "02_segment.py"),
                "--trimap-fallback",
                "--min-area",
                "0.02",
                "--resolution",
                "128",
            ]
        )

    run_dir = runs_dir() / "smoke" / "ae"
    run(
        [
            py,
            str(scripts / "04_train.py"),
            "--family",
            "ae",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--resolution",
            "128",
            "--seed",
            "0",
            "--run-dir",
            str(run_dir),
            "--no-resume",
        ]
    )
    ckpt = run_dir / "best.pt"
    if not ckpt.exists():
        ckpt = run_dir / "last.pt"
    out = runs_dir() / "smoke" / "eval"
    # classificador: se não houver frozen, pular aderência criando dummy? exigir convert
    clf = root / "assets" / "weights" / "classifier_frozen.pt"
    if not clf.exists() and (root / "assets" / "weights" / "classifier_resnet50_multitask_016.pt").exists():
        run([py, str(scripts / "03_prepare_classifier.py")])

    cmd = [
        py,
        str(scripts / "05_generate_eval.py"),
        "--family",
        "ae",
        "--ckpt",
        str(ckpt),
        "--split-ref",
        "val",
        "--n-per-breed",
        "2",
        "--out",
        str(out),
    ]
    run(cmd)
    run(
        [
            py,
            str(scripts / "plot_curves.py"),
            "--history",
            str(run_dir / "history.csv"),
            "--out",
            str(out / "curves.png"),
        ]
    )
    print(json.dumps({"ok": True, "eval": str(out / "metrics.json")}, indent=2))


if __name__ == "__main__":
    main()
