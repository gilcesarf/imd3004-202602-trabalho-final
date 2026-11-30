#!/usr/bin/env python3
"""Etapa 7: repeticoes pareadas sob experiment.yaml."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from genpets.common.config import load_yaml
from genpets.common.paths import configs_dir, runs_dir
from genpets.data.dataset import is_fashion_dataset
from genpets.train.loop import default_family_extra, train_family
from genpets.train.seeds import derive_seed
from genpets.train.stopctl import (
    EXIT_STOPPED,
    abort_if_stop_requested,
    clear_stop,
    stop_requested,
    write_pipeline_state,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--blocks", type=int, default=None, help="Override blocks")
    p.add_argument(
        "--clear-stop",
        action="store_true",
        help="Remove a sentinela STOP antes de iniciar a rodada",
    )
    args = p.parse_args()

    if args.clear_stop:
        clear_stop()
    else:
        abort_if_stop_requested("main")

    cfg_path = Path(args.config or configs_dir() / "experiment.yaml")
    cfg = load_yaml(cfg_path)
    blocks = int(args.blocks or cfg["blocks"])
    families = list(cfg["families"])
    dataset = cfg["dataset"]
    base_seed = int(cfg.get("base_seed", 2026))
    if cfg.get("runs_namespace") == "fashion_mnist" or is_fashion_dataset(dataset):
        main_root = runs_dir() / "fashion_mnist" / "main"
        state_root = runs_dir() / "fashion_mnist"
    else:
        main_root = runs_dir() / "main"
        state_root = runs_dir()
    main_root.mkdir(parents=True, exist_ok=True)

    matrix_status = []
    stopped = False
    for b in range(blocks):
        if stop_requested():
            stopped = True
            write_pipeline_state(
                state_root,
                stage="main",
                status="stopped_before_block",
                block=b,
            )
            break
        block_ok = True
        for mi, fam in enumerate(families):
            if stop_requested():
                stopped = True
                block_ok = False
                write_pipeline_state(
                    state_root,
                    stage="main",
                    status="stopped_before_family",
                    block=b,
                    family=fam,
                )
                break
            seed = derive_seed(base_seed, b, mi)
            run_dir = main_root / f"block_{b:02d}" / fam
            write_pipeline_state(
                state_root,
                stage="main",
                status="running",
                block=b,
                family=fam,
            )
            try:
                summary = train_family(
                    fam,
                    dataset,
                    run_dir,
                    epochs=int(cfg.get("epochs", 100)),
                    batch_size=int(cfg.get("batch_size", 32)),
                    lr=float(cfg.get("lr", 2e-4)),
                    seed=seed,
                    device=args.device or cfg.get("device"),
                    resume=True,
                    image_size=int(cfg.get("resolution", 128)),
                    extra=default_family_extra(fam),
                )
                matrix_status.append({"block": b, "model": fam, "status": "ok", "summary": summary})
                if summary.get("stopped"):
                    stopped = True
                    block_ok = False
                    write_pipeline_state(
                        state_root,
                        stage="main",
                        status="stopped",
                        block=b,
                        family=fam,
                        stopped_after_epoch=summary.get("stopped_after_epoch"),
                    )
                    break
            except Exception as exc:  # noqa: BLE001
                block_ok = False
                matrix_status.append({"block": b, "model": fam, "status": "fail", "error": str(exc)})
        (main_root / f"block_{b:02d}" / "block_complete.json").write_text(
            json.dumps({"block": b, "complete": block_ok and not stopped}, indent=2),
            encoding="utf-8",
        )
        if stopped:
            break

    (main_root / "matrix_status.json").write_text(
        json.dumps(matrix_status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "n_entries": len(matrix_status),
                "blocks": blocks,
                "families": families,
                "stopped": stopped,
            },
            indent=2,
        )
    )
    if stopped:
        print("Main interrompido por sentinela STOP (retomavel).", file=sys.stderr)
        raise SystemExit(EXIT_STOPPED)


if __name__ == "__main__":
    main()
