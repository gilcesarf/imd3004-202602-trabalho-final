#!/usr/bin/env python3
"""Etapa 5: pilotos por família (train+val), custos e curvas."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from genpets.common.paths import data_dir, repo_root, runs_dir
from genpets.data.dataset import is_fashion_dataset
from genpets.train.fashion_protocol import (
    FASHION_DEFAULT_FAMILIES,
    parse_family_epochs,
    resolve_fashion_families,
)
from genpets.train.loop import default_family_extra, train_family
from genpets.train.seeds import derive_seed
from genpets.train.stopctl import EXIT_STOPPED, clear_stop, stop_requested, write_pipeline_state


def run_plot(history: Path, out: Path, *, frechet: bool = False, best_epoch: int | None = None) -> None:
    cmd = [
        sys.executable,
        str(repo_root() / "scripts" / "plot_curves.py"),
        "--history",
        str(history),
        "--out",
        str(out),
    ]
    if frechet:
        cmd.extend(["--metric", "val_frechet_fashion_clf"])
        if best_epoch is not None:
            cmd.extend(["--best-epoch", str(best_epoch)])
    subprocess.check_call(cmd)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--families",
        default=",".join(FASHION_DEFAULT_FAMILIES),
        help="Lista CSV de famílias (Fashion default: ae,vae,cgan,ddpm_unet,flow_ms)",
    )
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument(
        "--family-epochs",
        default=None,
        help="Overrides por família, ex. ae=50,cgan=40",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--dataset", default=None)
    p.add_argument("--device", default=None)
    p.add_argument(
        "--out-dir",
        default=None,
        help="Raiz do piloto (default: runs/.../pilot)",
    )
    p.add_argument(
        "--protocol-id",
        default="",
        help="Identificador simples do protocolo (propaga-se a summaries/ckpts)",
    )
    p.add_argument(
        "--gen-eval-every",
        type=int,
        default=5,
        help="Avaliar Fréchet Fashion a cada k épocas (default 5; sempre inclui a última)",
    )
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
    raw_families = [f.strip() for f in args.families.split(",") if f.strip()]
    try:
        families = resolve_fashion_families(raw_families, fashion=fashion)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc

    epochs_map = parse_family_epochs(args.family_epochs, families, args.epochs)
    print(
        json.dumps(
            {"effective_epochs": epochs_map, "families": families, "fashion": fashion},
            indent=2,
        )
    )

    if args.out_dir:
        pilot_root = Path(args.out_dir)
    elif fashion:
        pilot_root = runs_dir() / "fashion_mnist" / "pilot"
    else:
        pilot_root = runs_dir() / "pilot"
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

        n_ep = int(epochs_map[fam])
        write_pipeline_state(
            state_root,
            stage="pilot",
            status="running",
            family=fam,
            family_index=i,
            target_epochs=n_ep,
        )
        seed = derive_seed(2026, i)
        run_dir = pilot_root / fam
        extra = default_family_extra(fam)
        if fashion:
            extra["gen_eval"] = {"every": int(args.gen_eval_every)}
            if args.protocol_id:
                extra["protocol_id"] = args.protocol_id
        summary = train_family(
            fam,
            dataset,
            run_dir,
            epochs=n_ep,
            batch_size=args.batch_size,
            seed=seed,
            device=args.device,
            resume=True,
            image_size=image_size,
            extra=extra,
        )
        hist = run_dir / "history.csv"
        if hist.exists():
            run_plot(hist, run_dir / "curves.png")
            if fashion:
                run_plot(
                    hist,
                    run_dir / "frechet_curve.png",
                    frechet=True,
                    best_epoch=summary.get("best_epoch"),
                )
            df_epochs = __import__("pandas").read_csv(hist)["epoch"]
            dup = bool(df_epochs.duplicated().any())
        else:
            dup = True
        reports[fam] = {
            **summary,
            "go": True,
            "duplicate_epochs_in_history": dup,
            "curves_ok": hist.exists() and not dup,
            "target_epochs": n_ep,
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
                    "best_epoch": v.get("best_epoch"),
                    "best_metric": v.get("best_metric"),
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
