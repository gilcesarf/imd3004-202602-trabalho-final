#!/usr/bin/env python3
"""Reaplica prior empírico AE por checkpoint (sem retreino).

Se best.pt já foi sobrescrito por last em um run antigo, só se reajusta
o prior com os pesos que restam em cada arquivo.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from genpets.common.device import resolve_device
from genpets.common.paths import data_dir, runs_dir
from genpets.data.dataset import is_fashion_dataset, resolve_class_names
from genpets.train.checkpoint import load_checkpoint
from genpets.train.loop import build_model, fit_and_write_ae_prior, make_loaders


def _file_sha256(path: Path, nbytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(nbytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--run-dir",
        default=None,
        help="Diretório do run AE (default: pilot Fashion ae)",
    )
    p.add_argument("--dataset", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    dataset = Path(args.dataset) if args.dataset else data_dir() / "fashion_mnist_v1"
    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif is_fashion_dataset(dataset):
        run_dir = runs_dir() / "fashion_mnist" / "pilot" / "ae"
    else:
        run_dir = runs_dir() / "pilot" / "ae"

    device = resolve_device(args.device)
    image_size = 32 if is_fashion_dataset(dataset) else 128
    num_breeds = len(resolve_class_names(dataset))
    train_loader, _ = make_loaders(dataset, args.batch_size, num_workers=0)

    model = build_model("ae", image_size=image_size, num_breeds=num_breeds)
    model.to(device)

    paths = [run_dir / "best.pt", run_dir / "last.pt"]
    existing = [p for p in paths if p.exists()]
    if not existing:
        raise SystemExit(f"sem checkpoints em {run_dir}")

    hashes_before = {str(p): _file_sha256(p) for p in existing}
    identical = (
        len(existing) == 2 and hashes_before[str(existing[0])] == hashes_before[str(existing[1])]
    )
    if identical:
        print(
            "aviso: best.pt e last.pt são idênticos (provável sobrescrita anterior); "
            "só se reajusta o prior sobre esses pesos."
        )

    for path in existing:
        ep = load_checkpoint(path, map_location="cpu").get("epoch")
        print(f"refit prior -> {path} (epoch={ep})")
        fit_and_write_ae_prior(model, path, train_loader, device)

    print("ok")


if __name__ == "__main__":
    main()
