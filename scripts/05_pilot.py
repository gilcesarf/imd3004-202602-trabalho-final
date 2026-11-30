#!/usr/bin/env python3
"""Etapa 5: pilotos por familia (train+val), costos y curvas."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from genpets.common.paths import data_dir, repo_root, runs_dir
from genpets.train.loop import train_family
from genpets.train.seeds import derive_seed


def run_plot(history: Path, out: Path) -> None:
    subprocess.check_call(
        [
            sys.executable,
            str(repo_root() / "scripts" / "plot_curves.py"),
            "--history",
            str(history),
            "--out",
            str(out),
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--families", default="cgan,ae,vae,ddpm,flow")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--dataset", default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    dataset = args.dataset or str(data_dir() / f"segmentado_{args.resolution}_v1")
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    pilot_root = runs_dir() / "pilot"
    pilot_root.mkdir(parents=True, exist_ok=True)
    reports = {}

    for i, fam in enumerate(families):
        seed = derive_seed(2026, i)
        run_dir = pilot_root / fam
        summary = train_family(
            fam,
            dataset,
            run_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=seed,
            device=args.device,
            resume=True,
            image_size=args.resolution,
            extra={"timesteps": 40} if fam == "ddpm" else {},
        )
        hist = run_dir / "history.csv"
        if hist.exists():
            run_plot(hist, run_dir / "curves.png")
            df_epochs = __import__("pandas").read_csv(hist)["epoch"]
            dup = bool(df_epochs.duplicated().any())
        else:
            dup = True
        reports[fam] = {
            **summary,
            "go": True,
            "duplicate_epochs_in_history": dup,
            "curves_ok": hist.exists() and not dup,
        }
        (run_dir / "pilot_note.json").write_text(
            json.dumps(reports[fam], indent=2), encoding="utf-8"
        )

    # EBM pendiente
    reports["ebm"] = {
        "go": False,
        "reason": "Material de la disciplina pendiente; stub reserved.",
    }
    (pilot_root / "pilot_summary.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: {"seconds": v.get("seconds"), "go": v.get("go"), "curves_ok": v.get("curves_ok")} for k, v in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
