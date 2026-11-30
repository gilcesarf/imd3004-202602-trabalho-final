#!/usr/bin/env python3
"""Etapa 5: pilotos por familia (train+val), custos e curvas."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from genpets.common.paths import data_dir, repo_root, runs_dir
from genpets.data.dataset import is_fashion_dataset
from genpets.train.loop import default_family_extra, train_family
from genpets.train.seeds import derive_seed
from genpets.train.stopctl import EXIT_STOPPED, clear_stop, stop_requested, write_pipeline_state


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
    p.add_argument(
        "--clear-stop",
        action="store_true",
        help="Remove a sentinela STOP antes de iniciar o piloto",
    )
    args = p.parse_args()

    if args.clear_stop:
        clear_stop()

    dataset = args.dataset or str(data_dir() / f"segmentado_{args.resolution}_v1")
    fashion = is_fashion_dataset(dataset)
    image_size = 32 if fashion else args.resolution
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    pilot_root = runs_dir() / "fashion_mnist" / "pilot" if fashion else runs_dir() / "pilot"
    state_root = runs_dir() / "fashion_mnist" if fashion else runs_dir()
    pilot_root.mkdir(parents=True, exist_ok=True)
    reports = {}
    stopped = False

    for i, fam in enumerate(families):
        if stop_requested():
            stopped = True
            write_pipeline_state(
                state_root,
                stage="pilot",
                status="stopped_before_family",
                next_family=fam,
                completed_families=list(reports.keys()),
            )
            break

        write_pipeline_state(
            state_root,
            stage="pilot",
            status="running",
            family=fam,
            family_index=i,
            target_epochs=args.epochs,
        )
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
            image_size=image_size,
            extra=default_family_extra(fam),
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
        if summary.get("stopped"):
            stopped = True
            write_pipeline_state(
                state_root,
                stage="pilot",
                status="stopped",
                family=fam,
                stopped_after_epoch=summary.get("stopped_after_epoch"),
                completed_families=list(reports.keys()),
            )
            break

    reports["ebm"] = {
        "go": False,
        "reason": "Material da disciplina pendente; stub reservado.",
    }
    if stopped:
        reports["_pipeline"] = {"stopped": True}
    (pilot_root / "pilot_summary.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: {
                    "seconds": v.get("seconds"),
                    "go": v.get("go"),
                    "curves_ok": v.get("curves_ok"),
                    "stopped": v.get("stopped"),
                }
                for k, v in reports.items()
                if k != "_pipeline"
            },
            indent=2,
        )
    )
    if stopped:
        print("Piloto interrompido por sentinela STOP (retomavel).", file=sys.stderr)
        raise SystemExit(EXIT_STOPPED)


if __name__ == "__main__":
    main()
