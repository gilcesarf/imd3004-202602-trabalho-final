#!/usr/bin/env python3
"""Gera amostras e calcula Fréchet, PR e aderência (pets ou Fashion)."""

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
from genpets.data.dataset import (
    is_fashion_dataset,
    resolve_class_names,
    tensor_to_rgb_uint8,
)
from genpets.eval.adherence import adherence_report, predict_breeds, predict_fashion_classes
from genpets.eval.fid import (
    InceptionFeatureExtractor,
    compute_frechet_from_uint8_extractor,
    compute_internal_frechet,
)
from genpets.eval.grids import save_image_grid
from genpets.eval.prdc_metrics import compute_prdc
from genpets.models.classifier import load_classifier_checkpoint
from genpets.models.fashion_classifier import FashionFeatureExtractor, load_fashion_classifier
from genpets.train.loop import load_generator_for_eval


def load_split_images(
    dataset_dir: Path,
    split: str,
    class_names: list[str],
    per_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    man = pd.read_csv(dataset_dir / "manifest.csv")
    class_col = "breed" if "breed" in man.columns else "class"
    if "eligible" in man.columns:
        man = man[(man["split"] == split) & (man["eligible"] == True)]  # noqa: E712
    else:
        man = man[man["split"] == split]
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    imgs = []
    classes = []
    for name in class_names:
        sub = man[man[class_col] == name]
        if per_class is not None:
            sub = sub.head(per_class)
        for _, r in sub.iterrows():
            imgs.append(np.asarray(Image.open(dataset_dir / r["out_image"]).convert("RGB")))
            classes.append(name_to_idx[name])
    return np.stack(imgs), np.array(classes)


def save_recon_grids(
    model,
    dataset_dir: Path,
    class_names: list[str],
    out: Path,
    device: torch.device,
    n_per_class: int = 4,
) -> None:
    """Grades real|recon para AE/VAE."""
    from genpets.data.dataset import build_dataset

    ds = build_dataset(dataset_dir, "val", eligible_only=True)
    # Agrupar índices por classe
    by_class: dict[int, list[int]] = {i: [] for i in range(len(class_names))}
    for i in range(len(ds)):
        item = ds[i]
        bi = int(item["breed_idx"].item())
        if len(by_class[bi]) < n_per_class:
            by_class[bi].append(i)
    model.eval()
    for bi, name in enumerate(class_names):
        idxs = by_class[bi]
        if not idxs:
            continue
        panel = []
        with torch.no_grad():
            for idx in idxs:
                item = ds[idx]
                x = item["image"].unsqueeze(0).to(device)
                b = item["breed_idx"].unsqueeze(0).to(device)
                if hasattr(model, "encode") and hasattr(model, "decode"):
                    # VAE
                    mu, _ = model.encode(x, b)
                    recon = model.decode(mu, b)
                else:
                    recon, _ = model(x, b)
                panel.append(tensor_to_rgb_uint8(x[0], value_range="minus_one_one"))
                panel.append(tensor_to_rgb_uint8(recon[0], value_range="minus_one_one"))
        save_image_grid(panel, out / f"recon_{name}.png", ncols=2, title=f"recon {name}")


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

    if args.dataset:
        dataset = Path(args.dataset)
    elif args.resolution == 32:
        dataset = data_dir() / "fashion_mnist_v1"
    else:
        dataset = data_dir() / f"segmentado_{args.resolution}_v1"

    fashion = is_fashion_dataset(dataset)
    class_names = resolve_class_names(dataset)

    if args.out:
        out = Path(args.out)
    elif fashion:
        out = runs_dir() / "fashion_mnist" / "eval" / args.family
    else:
        out = runs_dir() / "eval" / args.family
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    image_size = 32 if fashion else args.resolution
    model = load_generator_for_eval(
        args.family, Path(args.ckpt), device=device, image_size=image_size
    )
    real, real_classes = load_split_images(dataset, args.split_ref, class_names)

    fakes = []
    req = []
    for bi, _name in enumerate(class_names):
        gen = model.generate(bi, args.n_per_breed, seed=args.seed + bi, device=device)
        for j in range(gen.size(0)):
            fakes.append(tensor_to_rgb_uint8(gen[j], value_range="minus_one_one"))
            req.append(bi)
    fake_np = np.stack(fakes)
    req_np = np.array(req)

    if fashion:
        clf_path = Path(
            args.classifier or assets_dir() / "weights" / "fashion_classifier_frozen.pt"
        )
        clf, clf_meta = load_fashion_classifier(clf_path, map_location=device)
        extractor = FashionFeatureExtractor(clf)
        frechet_pack = compute_frechet_from_uint8_extractor(
            real, fake_np, extractor, device=device, metric_key="frechet_fashion_clf"
        )
        real_f = frechet_pack.pop("real_features")
        fake_f = frechet_pack.pop("fake_features")
        pr_raw = compute_prdc(real_f, fake_f, nearest_k=5)
        pr = {
            "precision_fashion_clf": pr_raw["precision"],
            "recall_fashion_clf": pr_raw["recall"],
            "density_fashion_clf": pr_raw["density"],
            "coverage_fashion_clf": pr_raw["coverage"],
            "nearest_k": pr_raw["nearest_k"],
            "extractor": extractor.cfg,
        }
        frechet = {k: v for k, v in frechet_pack.items()}
        pred = predict_fashion_classes(clf, fake_np, device)
        adh = adherence_report(req_np, pred, class_names=class_names)
        adh["classifier_meta"] = clf_meta
    else:
        frechet = compute_internal_frechet(real, fake_np, device=device)
        extractor = InceptionFeatureExtractor()
        real_f = extractor.extract_from_uint8(real, device)
        fake_f = extractor.extract_from_uint8(fake_np, device)
        pr = compute_prdc(real_f, fake_f, nearest_k=5)
        clf_path = Path(args.classifier or assets_dir() / "weights" / "classifier_frozen.pt")
        clf = load_classifier_checkpoint(clf_path, map_location=device)
        pred = predict_breeds(clf, fake_np, device)
        adh = adherence_report(req_np, pred, class_names=class_names)

    for bi, name in enumerate(class_names):
        real_b = real[real_classes == bi][:1]
        fake_b = fake_np[req_np == bi][:4]
        panel = list(real_b) + list(fake_b)
        if panel:
            save_image_grid(panel, out / f"grid_{name}.png", ncols=5, title=name)

    if args.family in ("ae", "vae"):
        save_recon_grids(model, dataset, class_names, out, device, n_per_class=4)

    result = {
        "family": args.family,
        "dataset_id": "fashion_mnist" if fashion else "pets",
        "dataset": str(dataset),
        "class_names": class_names,
        "split_ref": args.split_ref,
        "n_real": int(len(real)),
        "n_fake": int(len(fake_np)),
        "n_per_breed": args.n_per_breed,
        "frechet": frechet,
        "prdc": pr,
        "adherence": adh,
        "limitation_note": (
            "Fashion: Frechet/PRDC via FashionCNN congelado (frechet_fashion_clf). "
            if fashion
            else "Referencia real pequena; Frechet variante interna (Inception-v3 torchvision)."
        ),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if fashion:
        print(
            json.dumps(
                {
                    "frechet_fashion_clf": frechet.get("frechet_fashion_clf"),
                    "precision_fashion_clf": pr.get("precision_fashion_clf"),
                    "recall_fashion_clf": pr.get("recall_fashion_clf"),
                    "adh_acc": adh["accuracy"],
                },
                indent=2,
            )
        )
    else:
        print(
            json.dumps(
                {
                    "frechet": frechet["frechet_internal"],
                    "precision": pr["precision"],
                    "recall": pr["recall"],
                    "adh_acc": adh["accuracy"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
