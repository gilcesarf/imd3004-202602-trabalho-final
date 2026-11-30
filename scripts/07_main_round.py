#!/usr/bin/env python3
"""Etapa 7: repeticiones pareadas bajo experiment.yaml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genpets.common.config import load_yaml
from genpets.common.paths import configs_dir, runs_dir
from genpets.train.loop import train_family
from genpets.train.seeds import derive_seed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--blocks", type=int, default=None, help="Override blocks")
    args = p.parse_args()

    cfg_path = Path(args.config or configs_dir() / "experiment.yaml")
    cfg = load_yaml(cfg_path)
    blocks = int(args.blocks or cfg["blocks"])
    families = list(cfg["families"])
    dataset = cfg["dataset"]
    base_seed = int(cfg.get("base_seed", 2026))
    main_root = runs_dir() / "main"
    main_root.mkdir(parents=True, exist_ok=True)

    matrix_status = []
    for b in range(blocks):
        block_ok = True
        for mi, fam in enumerate(families):
            seed = derive_seed(base_seed, b, mi)
            run_dir = main_root / f"block_{b:02d}" / fam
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
                    extra={"timesteps": 40} if fam == "ddpm" else {},
                )
                matrix_status.append({"block": b, "model": fam, "status": "ok", "summary": summary})
            except Exception as exc:  # noqa: BLE001
                block_ok = False
                matrix_status.append({"block": b, "model": fam, "status": "fail", "error": str(exc)})
        (main_root / f"block_{b:02d}" / "block_complete.json").write_text(
            json.dumps({"block": b, "complete": block_ok}, indent=2), encoding="utf-8"
        )

    (main_root / "matrix_status.json").write_text(
        json.dumps(matrix_status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"n_entries": len(matrix_status), "blocks": blocks, "families": families}, indent=2))


if __name__ == "__main__":
    main()
