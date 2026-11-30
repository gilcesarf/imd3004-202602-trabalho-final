#!/usr/bin/env python3
"""Diagnostico aislado AE + prior por raza (checkpoint bloque 0, 128px).

Escribe solo dentro de investigacoes/ae/. El resto del repositorio es solo lectura.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "src"))

from genpets.common.device import resolve_device  # noqa: E402
from genpets.data.dataset import BREED_NAMES, BREED_TO_IDX, tensor_to_rgb_uint8  # noqa: E402
from genpets.train.checkpoint import load_checkpoint  # noqa: E402
from genpets.train.loop import load_generator_for_eval  # noqa: E402


def load_config() -> dict:
    cfg_path = HERE / "config.yaml"
    with cfg_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # rutas relativas a investigacoes/ae/
    for key in ("checkpoint", "dataset_dir", "originals_root", "out_dir"):
        p = Path(cfg[key])
        if not p.is_absolute():
            cfg[key] = str((HERE / p).resolve())
    return cfg


def tensor_from_composed(path: Path, image_size: int) -> torch.Tensor:
    """Misma transformacion que SegmentedPetDataset.__getitem__."""
    img = Image.open(path).convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


def load_mask_aligned(path: Path, image_size: int) -> np.ndarray:
    """Mascara binaria alineada a la entrada (mismo resize bilineal + umbral)."""
    m = Image.open(path)
    if m.mode not in ("L", "1"):
        m = m.convert("L")
    if m.size != (image_size, image_size):
        m = m.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(m, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return (arr >= 0.5).astype(np.float32)


def load_original_rgb(path: Path, display_size: int = 128) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((display_size, display_size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def select_ids(manifest: pd.DataFrame, seed: int, n_per: int) -> pd.DataFrame:
    """2 por raza y split (train/val), priorizando mezcla ok+fallback."""
    rng = np.random.default_rng(seed)
    rows = []
    for split in ("train", "val"):
        for breed in BREED_NAMES:
            sub = manifest[
                (manifest["split"] == split)
                & (manifest["breed"] == breed)
                & (manifest["eligible"] == True)  # noqa: E712
            ].copy()
            if sub.empty:
                continue
            picked = []
            for status in ("ok", "fallback"):
                pool = sub[sub["seg_status"] == status]
                if len(pool) == 0:
                    continue
                idx = int(rng.integers(0, len(pool)))
                picked.append(pool.iloc[idx])
                if len(picked) >= n_per:
                    break
            if len(picked) < n_per:
                rest = sub[~sub["id"].isin([r["id"] for r in picked])]
                while len(picked) < n_per and len(rest) > 0:
                    idx = int(rng.integers(0, len(rest)))
                    picked.append(rest.iloc[idx])
                    rest = rest.drop(rest.index[idx])
            for r in picked[:n_per]:
                rows.append(r)
    return pd.DataFrame(rows).reset_index(drop=True)


def save_comparison_grid(
    rows: list[dict],
    out_path: Path,
    title: str,
) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(10, 2.4 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    cols = ["Original", "Entrada AE (denorm)", "Reconstruccion", "Generacion prior (indep.)"]
    for j, c in enumerate(cols):
        axes[0, j].set_title(c, fontsize=10)
    for i, r in enumerate(rows):
        for j, key in enumerate(("original", "input", "recon", "prior")):
            axes[i, j].imshow(r[key])
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(
            f"{r['id'][:8]}\n{r['seg_status']}",
            fontsize=8,
            rotation=0,
            labelpad=28,
            va="center",
        )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_aux_mask_panel(row: dict, composed: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(row["original"])
    axes[0].set_title("Original")
    axes[1].imshow(composed)
    axes[1].set_title("Compuesto en disco")
    axes[2].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Mascara alineada")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{row['id']} | {row['breed']} | {row['split']} | {row['seg_status']}")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


@torch.inference_mode()
def main() -> None:
    cfg = load_config()
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "logs" / "diagnostico.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        logs.append(msg)

    device = resolve_device(cfg.get("device"))
    ckpt_path = Path(cfg["checkpoint"])
    dataset_dir = Path(cfg["dataset_dir"])
    originals_root = Path(cfg["originals_root"])
    image_size = int(cfg["image_size"])
    seed = int(cfg["selection_seed"])
    n_per = int(cfg["n_per_breed_split"])

    log(f"device={device}")
    log(f"checkpoint={ckpt_path}")
    log(f"dataset={dataset_dir}")

    raw = load_checkpoint(ckpt_path, map_location="cpu")
    recovered = {
        "checkpoint": str(ckpt_path),
        "family": raw.get("family"),
        "seed_train": raw.get("seed"),
        "epoch_metadata": raw.get("epoch"),
        "next_epoch_metadata": raw.get("next_epoch"),
        "global_step": raw.get("global_step"),
        "best_metric": raw.get("best_metric"),
        "prior_fitted_flag": raw.get("prior_fitted"),
        "config": raw.get("config"),
        "breed_names": BREED_NAMES,
        "breed_to_idx": BREED_TO_IDX,
        "input_transform": "RGB uint8/255 -> [-1,1]; resize bilineal solo si size!=image_size",
        "output_display": "tensor_to_rgb_uint8: (x+1)/2 clamp [0,1] *255 (sin min-max por imagen)",
        "decoder_activation": "Tanh -> [-1,1]",
        "notes_uncertain": [],
    }
    # Inferencia sobre epoca real de pesos
    gs = int(raw.get("global_step") or 0)
    bs = int((raw.get("config") or {}).get("batch_size") or 32)
    # train elegibles ~1397; steps/epoch ~43-44
    steps_per_epoch_est = max(gs // 100, 1) if gs else None
    recovered["weight_epoch_inference"] = {
        "metadata_epoch": raw.get("epoch"),
        "global_step": gs,
        "note": (
            "Tras el entrenamiento, fit_empirical_prior sobreescribe best.pt/last.pt con "
            "state_dict del modelo actual (fin de bucle) + prior. El campo epoch del "
            "checkpoint puede quedar desfasado respecto a los pesos."
        ),
        "estimated_steps_per_epoch_if_100_epochs": steps_per_epoch_est,
    }
    if raw.get("prior_fitted") is not True:
        recovered["notes_uncertain"].append("prior_fitted no True en checkpoint")
    pm = raw["model"]["prior_mean"]
    ps = raw["model"]["prior_std"]
    recovered["prior_stats"] = {
        "mean_abs_prior_mean": float(pm.abs().mean()),
        "prior_std_mean": float(ps.mean()),
        "prior_std_min": float(ps.min()),
        "prior_std_max": float(ps.max()),
        "shape": list(pm.shape),
    }
    (out_dir / "checkpoint_recovered.json").write_text(
        json.dumps(recovered, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    model = load_generator_for_eval("ae", ckpt_path, device=device, image_size=image_size)
    model.eval()
    assert hasattr(model, "prior_mean")
    log(f"prior_mean abs mean={float(model.prior_mean.abs().mean()):.4f}")
    log(f"prior_std mean={float(model.prior_std.mean()):.4f}")

    man = pd.read_csv(dataset_dir / "manifest.csv")
    selected = select_ids(man, seed=seed, n_per=n_per)
    sel_records = selected[
        ["id", "breed", "species", "split", "seg_status", "mask_source", "image_path", "out_image", "out_mask"]
    ].to_dict(orient="records")
    (HERE / "selection_ids.json").write_text(
        json.dumps({"selection_seed": seed, "n_per_breed_split": n_per, "ids": sel_records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log(f"seleccionados={len(selected)} (esperado {2 * 10 * n_per})")

    # --- Grades de comparacion ---
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    grid_meta = []

    for split in ("train", "val"):
        for breed in BREED_NAMES:
            sub = selected[(selected["split"] == split) & (selected["breed"] == breed)]
            if sub.empty:
                continue
            rows_vis = []
            for _, row in sub.iterrows():
                orig_path = originals_root / row["image_path"]
                comp_path = dataset_dir / row["out_image"]
                mask_path = dataset_dir / row["out_mask"]
                original = load_original_rgb(orig_path, image_size)
                x = tensor_from_composed(comp_path, image_size).unsqueeze(0).to(device)
                bidx = torch.tensor([BREED_TO_IDX[row["breed"]]], dtype=torch.long, device=device)
                recon, z = model(x, bidx)
                # generacion independiente del prior de la raza
                gen = model.generate(int(bidx.item()), n=1, seed=seed + BREED_TO_IDX[row["breed"]] + (0 if split == "train" else 1000), device=device)
                inp = tensor_to_rgb_uint8(x[0])
                rec = tensor_to_rgb_uint8(recon[0])
                pri = tensor_to_rgb_uint8(gen[0])
                composed_u8 = np.asarray(Image.open(comp_path).convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR))
                mask = load_mask_aligned(mask_path, image_size)
                item = {
                    "id": row["id"],
                    "breed": row["breed"],
                    "split": split,
                    "seg_status": row["seg_status"],
                    "original": original,
                    "input": inp,
                    "recon": rec,
                    "prior": pri,
                }
                rows_vis.append(item)
                save_aux_mask_panel(
                    item,
                    composed_u8,
                    mask,
                    out_dir / "aux_masks" / f"{split}_{breed}_{row['id']}.png",
                )
                grid_meta.append(
                    {
                        "id": row["id"],
                        "breed": breed,
                        "split": split,
                        "seg_status": row["seg_status"],
                        "z_norm": float(z[0].norm().cpu()),
                    }
                )
            out_png = out_dir / "grids" / f"compare_{split}_{breed}.png"
            save_comparison_grid(rows_vis, out_png, title=f"{breed} | {split}")
            log(f"grid -> {out_png.name}")

    (out_dir / "grid_meta.json").write_text(json.dumps(grid_meta, indent=2), encoding="utf-8")

    # --- MAE sobre todos los elegibles train+val ---
    log("Calculando MAE train+val elegibles...")
    metric_rows = []
    for split in ("train", "val"):
        sub = man[(man["split"] == split) & (man["eligible"] == True)]  # noqa: E712
        for i, (_, row) in enumerate(sub.iterrows()):
            comp_path = dataset_dir / row["out_image"]
            mask_path = dataset_dir / row["out_mask"]
            x = tensor_from_composed(comp_path, image_size).unsqueeze(0).to(device)
            bidx = torch.tensor([BREED_TO_IDX[row["breed"]]], dtype=torch.long, device=device)
            recon, _ = model(x, bidx)
            x01 = ((x[0] + 1.0) / 2.0).clamp(0, 1).cpu().numpy()  # CHW
            r01 = ((recon[0] + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
            err = np.abs(x01 - r01).mean(axis=0)  # HW
            mask = load_mask_aligned(mask_path, image_size)
            animal_frac = float(mask.mean())
            mae_full = float(err.mean())
            if mask.sum() > 0:
                mae_animal = float(err[mask > 0.5].mean())
            else:
                mae_animal = float("nan")
            if (mask < 0.5).sum() > 0:
                mae_bg = float(err[mask < 0.5].mean())
            else:
                mae_bg = float("nan")
            metric_rows.append(
                {
                    "id": row["id"],
                    "breed": row["breed"],
                    "species": row["species"],
                    "split": split,
                    "seg_status": row["seg_status"],
                    "mask_source": row["mask_source"],
                    "animal_area_fraction_manifest": float(row["animal_area_fraction"]),
                    "animal_frac_mask_aligned": animal_frac,
                    "mae_full": mae_full,
                    "mae_animal": mae_animal,
                    "mae_bg": mae_bg,
                }
            )
            if (i + 1) % 200 == 0:
                log(f"  {split}: {i+1}/{len(sub)}")

    metrics_df = pd.DataFrame(metric_rows)
    metrics_csv = out_dir / "metrics_per_image.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    def summarize(df: pd.DataFrame) -> pd.DataFrame:
        gcols = ["split", "breed", "mask_source"]
        agg = (
            df.groupby(gcols, dropna=False)
            .agg(
                n=("id", "count"),
                mae_full_mean=("mae_full", "mean"),
                mae_animal_mean=("mae_animal", "mean"),
                mae_bg_mean=("mae_bg", "mean"),
                animal_frac_mean=("animal_frac_mask_aligned", "mean"),
            )
            .reset_index()
        )
        return agg

    summary = summarize(metrics_df)
    summary_csv = out_dir / "metrics_summary.csv"
    summary.to_csv(summary_csv, index=False)

    overall = (
        metrics_df.groupby("split")
        .agg(
            n=("id", "count"),
            mae_full=("mae_full", "mean"),
            mae_animal=("mae_animal", "mean"),
            mae_bg=("mae_bg", "mean"),
            animal_frac=("animal_frac_mask_aligned", "mean"),
        )
        .reset_index()
    )
    overall.to_csv(out_dir / "metrics_overall_by_split.csv", index=False)
    log("overall by split:\n" + overall.to_string(index=False))

    # Figura resumen MAE animal vs full
    fig, ax = plt.subplots(figsize=(6, 4))
    for split, color in (("train", "C0"), ("val", "C1")):
        d = metrics_df[metrics_df["split"] == split]
        ax.scatter(d["mae_full"], d["mae_animal"], s=8, alpha=0.35, label=split, c=color)
    ax.plot([0, 0.4], [0, 0.4], "k--", lw=1)
    ax.set_xlabel("MAE full")
    ax.set_ylabel("MAE animal")
    ax.legend()
    ax.set_title("Reconstruccion AE: MAE global vs animal")
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "mae_full_vs_animal.png", dpi=120)
    plt.close(fig)

    log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
    log(f"listo. salidas en {out_dir}")


if __name__ == "__main__":
    main()
