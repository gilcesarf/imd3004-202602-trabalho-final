#!/usr/bin/env python3
"""Genera muestras y calcula Frechet interno, PR y adherencia."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from genpets.common.device import resolve_device
from genpets.common.paths import assets_dir, data_dir, runs_dir
from genpets.data.dataset import BREED_NAMES, BREED_TO_IDX, tensor_to_rgb_uint8
from genpets.eval.adherence import adherence_report, predict_breeds
from genpets.eval.fid import InceptionFeatureExtractor, compute_internal_frechet
from genpets.eval.grids import save_image_grid
from genpets.eval.prdc_metrics import compute_prdc
from genpets.models.classifier import load_classifier_checkpoint
from genpets.train.loop import load_generator_for_eval


def load_split_images(dataset_dir: Path, split: str, per_breed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    man = pd.read_csv(dataset_dir / "manifest.csv")
    man = man[(man["split"] == split) & (man["eligible"] == True)]  # noqa: E712
    imgs = []
    breeds = []
    for breed in BREED_NAMES:
        sub = man[man["breed"] == breed]
        if per_breed is not None:
            sub = sub.head(per_breed)
        for _, r in sub.iterrows():
            imgs.append(np.asarray(Image.open(dataset_dir / r["out_image"]).convert("RGB")))
            breeds.append(BREED_TO_IDX[breed])
    return np.stack(imgs), np.array(breeds)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--family", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dataset", default=None)
    p.add_argument("--split-ref", default="val", choices=["val", "test"])
    p.add_argument("--n-per-breed", type=int, default=20)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--classifier", default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    dataset = Path(args.dataset or data_dir() / f"segmentado_{args.resolution}_v1")
    out = Path(args.out or runs_dir() / "eval" / args.family)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    model = load_generator_for_eval(
        args.family, Path(args.ckpt), device=device, image_size=args.resolution
    )
    real, real_breeds = load_split_images(dataset, args.split_ref)
    # balancear generacion
    fakes = []
    req = []
    for bi, breed in enumerate(BREED_NAMES):
        gen = model.generate(bi, args.n_per_breed, seed=args.seed + bi, device=device)
        for j in range(gen.size(0)):
            fakes.append(tensor_to_rgb_uint8(gen[j]))
            req.append(bi)
    fake_np = np.stack(fakes)
    req_np = np.array(req)

    frechet = compute_internal_frechet(real, fake_np, device=device)
    extractor = InceptionFeatureExtractor()
    real_f = extractor.extract_from_uint8(real, device)
    fake_f = extractor.extract_from_uint8(fake_np, device)
    pr = compute_prdc(real_f, fake_f, nearest_k=5)

    clf_path = Path(args.classifier or assets_dir() / "weights" / "classifier_frozen.pt")
    clf = load_classifier_checkpoint(clf_path, map_location=device)
    pred = predict_breeds(clf, fake_np, device)
    adh = adherence_report(req_np, pred)

    # grillas por raza (1 real + 4 fake)
    for bi, breed in enumerate(BREED_NAMES):
        real_b = real[real_breeds == bi][:1]
        fake_b = fake_np[req_np == bi][:4]
        panel = list(real_b) + list(fake_b)
        if panel:
            save_image_grid(panel, out / f"grid_{breed}.png", ncols=5, title=breed)

    result = {
        "family": args.family,
        "split_ref": args.split_ref,
        "n_real": int(len(real)),
        "n_fake": int(len(fake_np)),
        "n_per_breed": args.n_per_breed,
        "frechet": frechet,
        "prdc": pr,
        "adherence": adh,
        "limitation_note": (
            "Referencia real pequena (~300 test antes de exclusiones); "
            "Frechet reportado como variante interna (Inception-v3 torchvision)."
        ),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"frechet": frechet["frechet_internal"], "precision": pr["precision"], "recall": pr["recall"], "adh_acc": adh["accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
