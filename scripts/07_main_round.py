#!/usr/bin/env python3
"""Etapa 7: repetições pareadas sob experiment.yaml / experiment_fashion.yaml."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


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


def _resolve_gen_eval(cfg: dict[str, Any], fam: str, n_ep: int) -> dict[str, Any]:
    """Prioriza gen_eval_per_family[fam]; senão gen_eval global; senão every≈N/4."""
    per = cfg.get("gen_eval_per_family") or {}
    if isinstance(per, dict) and fam in per and isinstance(per[fam], dict):
        ge = per[fam]
        if ge.get("every") is not None or (
            ge.get("epochs") is not None and len(ge.get("epochs") or []) > 0
        ):
            return dict(ge)
    ge = cfg.get("gen_eval")
    if isinstance(ge, dict) and (
        ge.get("every") is not None
        or (ge.get("epochs") is not None and len(ge.get("epochs") or []) > 0)
    ):
        return dict(ge)
    return {"every": max(1, n_ep // 4)}


def _merge_matrix_entries(
    old: list[dict[str, Any]], new: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Substitui entradas com o mesmo (block, model); preserva o restante."""
    key = lambda e: (int(e["block"]), str(e["model"]))
    merged = {key(e): e for e in old}
    for e in new:
        merged[key(e)] = e
    return [merged[k] for k in sorted(merged.keys())]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--device", default=None)
    p.add_argument(
        "--blocks",
        type=int,
        default=None,
        help="Executa blocos 0..N-1 (default: blocks do YAML)",
    )
    p.add_argument(
        "--block",
        type=int,
        action="append",
        default=None,
        dest="block_list",
        help="Índice de bloco a executar (repetível). Ex.: --block 0 --block 2",
    )
    p.add_argument(
        "--families",
        default=None,
        help="Override CSV de famílias (deve ser subconjunto do protocolo)",
    )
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
    protocol_blocks = int(cfg["blocks"])
    protocol_families = list(cfg["families"])
    if args.families:
        families = [f.strip() for f in args.families.split(",") if f.strip()]
        unknown = [f for f in families if f not in protocol_families]
        if unknown:
            raise SystemExit(f"famílias fora do protocolo congelado: {unknown}")
        print(
            json.dumps(
                {
                    "decision": "reduced_families",
                    "protocol_families": protocol_families,
                    "running_families": families,
                },
                indent=2,
            )
        )
    else:
        families = protocol_families

    if args.block_list is not None:
        block_indices = sorted(set(int(b) for b in args.block_list))
        bad = [b for b in block_indices if b < 0 or b >= protocol_blocks]
        if bad:
            raise SystemExit(
                f"--block fora do protocolo (0..{protocol_blocks - 1}): {bad}"
            )
        print(
            json.dumps(
                {
                    "decision": "selected_blocks",
                    "protocol_blocks": protocol_blocks,
                    "running_blocks": block_indices,
                },
                indent=2,
            )
        )
    else:
        n_run = int(args.blocks) if args.blocks is not None else protocol_blocks
        if n_run < 1 or n_run > protocol_blocks:
            raise SystemExit(
                f"--blocks deve estar em 1..{protocol_blocks} (protocolo); got {n_run}"
            )
        block_indices = list(range(n_run))
        if args.blocks is not None and n_run != protocol_blocks:
            print(
                json.dumps(
                    {
                        "decision": "reduced_blocks",
                        "protocol_blocks": protocol_blocks,
                        "running_blocks": block_indices,
                    },
                    indent=2,
                )
            )

    dataset = cfg["dataset"]
    base_seed = int(cfg.get("base_seed", 2026))
    protocol_id = cfg.get("protocol_id")
    epochs_per_family = dict(cfg.get("epochs_per_family") or {})
    default_epochs = int(cfg.get("epochs", 100))
    fashion = cfg.get("runs_namespace") == "fashion_mnist" or is_fashion_dataset(dataset)
    if fashion:
        main_root = runs_dir() / "fashion_mnist" / "main"
        state_root = runs_dir() / "fashion_mnist"
    else:
        main_root = runs_dir() / "main"
        state_root = runs_dir()
    main_root.mkdir(parents=True, exist_ok=True)

    matrix_status: list[dict[str, Any]] = []
    stopped = False
    for b in block_indices:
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
        for fam in families:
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
            # Índice no protocolo congelado (estável com --families reduzido)
            mi = protocol_families.index(fam)
            seed = derive_seed(base_seed, b, mi)
            run_dir = main_root / f"block_{b:02d}" / fam
            write_pipeline_state(
                state_root,
                stage="main",
                status="running",
                block=b,
                family=fam,
            )
            n_ep = int(epochs_per_family.get(fam, default_epochs))
            extra = default_family_extra(fam)
            if fashion:
                if protocol_id:
                    extra["protocol_id"] = protocol_id
                extra["gen_eval"] = _resolve_gen_eval(cfg, fam, n_ep)
            try:
                summary = train_family(
                    fam,
                    dataset,
                    run_dir,
                    epochs=n_ep,
                    batch_size=int(cfg.get("batch_size", 32)),
                    lr=float(cfg.get("lr", 2e-4)),
                    seed=seed,
                    device=args.device or cfg.get("device"),
                    resume=True,
                    image_size=int(cfg.get("resolution", 128)),
                    extra=extra,
                )
                matrix_status.append(
                    {"block": b, "model": fam, "status": "ok", "summary": summary}
                )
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
                matrix_status.append(
                    {"block": b, "model": fam, "status": "fail", "error": str(exc)}
                )

        # complete só se todas as famílias do protocolo têm status ok neste bloco
        status_path = main_root / "matrix_status.json"
        prior_entries: list[dict[str, Any]] = []
        if status_path.exists():
            prior_entries = list(
                json.loads(status_path.read_text(encoding="utf-8")).get("entries") or []
            )
        merged_preview = _merge_matrix_entries(prior_entries, matrix_status)
        fams_ok = {
            e["model"]
            for e in merged_preview
            if int(e["block"]) == b and e.get("status") == "ok"
        }
        all_protocol_ok = all(f in fams_ok for f in protocol_families)
        (main_root / f"block_{b:02d}" / "block_complete.json").write_text(
            json.dumps(
                {
                    "block": b,
                    "complete": bool(all_protocol_ok and block_ok and not stopped),
                    "families_ok": sorted(fams_ok),
                    "protocol_families": protocol_families,
                    "ran_this_invocation": families,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if stopped:
            break

    status_path = main_root / "matrix_status.json"
    prior_entries = []
    if status_path.exists():
        prior_entries = list(
            json.loads(status_path.read_text(encoding="utf-8")).get("entries") or []
        )
    merged = _merge_matrix_entries(prior_entries, matrix_status)
    payload = {
        "protocol_id": protocol_id,
        "families_last_run": families,
        "protocol_families": protocol_families,
        "blocks_last_run": block_indices,
        "protocol_blocks": protocol_blocks,
        "entries": merged,
    }
    status_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "n_entries_this_run": len(matrix_status),
                "n_entries_merged": len(merged),
                "blocks": block_indices,
                "families": families,
                "protocol_id": protocol_id,
                "stopped": stopped,
            },
            indent=2,
        )
    )
    if stopped:
        print("Main interrompido por sentinela STOP (retomável).", file=sys.stderr)
        raise SystemExit(EXIT_STOPPED)


if __name__ == "__main__":
    main()
