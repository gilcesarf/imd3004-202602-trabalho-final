#!/usr/bin/env python3
"""Ablação A (fundo original) vs B (fundo branco) — memorização 16 IDs.

Escreve só em investigacoes/ae/ablacao_segmentacao_16/.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from genpets.common.device import resolve_device  # noqa: E402
from genpets.data.compose import compose_on_white, letterbox_mask, letterbox_white  # noqa: E402
from genpets.data.dataset import BREED_NAMES, BREED_TO_IDX, tensor_to_rgb_uint8  # noqa: E402
from genpets.models.ae import ConditionalAE  # noqa: E402
from genpets.train.seeds import set_seed  # noqa: E402


def load_cfg() -> dict:
    with (HERE / "config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k in ("dataset_dir", "originals_root"):
        p = Path(cfg[k])
        if not p.is_absolute():
            cfg[k] = str((HERE / p).resolve())
    return cfg


def to_tensor_m11(img: Image.Image | np.ndarray) -> torch.Tensor:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = img.astype(np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    tint = np.zeros_like(out)
    tint[..., 1] = 255  # verde
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * tint[m]
    return out.clip(0, 255).astype(np.uint8)


def candidate_pool(man: pd.DataFrame, min_frac: float) -> pd.DataFrame:
    train = man[(man["split"] == "train") & (man["eligible"] == True)].copy()  # noqa: E712
    return train[train["animal_area_fraction"] >= min_frac].sort_values(
        "animal_area_fraction", ascending=False
    )


def select_ids_with_pairs(
    man: pd.DataFrame,
    originals_root: Path,
    dataset_dir: Path,
    image_size: int,
    seed: int,
    min_frac: float,
    min_lb_frac: float,
) -> tuple[pd.DataFrame, dict]:
    """Seleciona 16 IDs com máscara preservada (fração letterbox >= min_lb_frac)."""
    rng = np.random.default_rng(seed)
    pool = candidate_pool(man, min_frac)
    picked_rows: list[pd.Series] = []
    pairs: dict = {}
    used: set[str] = set()

    def try_add(row: pd.Series) -> bool:
        if row["id"] in used:
            return False
        p = build_pair(row, originals_root, dataset_dir, image_size)
        if p["animal_frac"] < min_lb_frac:
            return False
        # buracos grandes no FG: muitos pixels brancos dentro da bbox da máscara em B
        b = np.asarray(p["arm_b"])
        m = p["mask"]
        if m.any():
            white_inside = ((b[m] > 250).all(axis=1)).mean()
            if white_inside > 0.08:
                return False
        pairs[row["id"]] = p
        picked_rows.append(row)
        used.add(row["id"])
        return True

    # 1) uma por raça
    for breed in BREED_NAMES:
        sub = pool[pool["breed"] == breed]
        # alternar ok primeiro, depois fallback
        ordered = pd.concat(
            [
                sub[sub["seg_status"] == "ok"],
                sub[sub["seg_status"] == "fallback"],
            ]
        )
        for _, row in ordered.iterrows():
            if try_add(row):
                break

    # 2) completar até 16: preferir fallback se faltarem, depois equilibrar espécie
    def need() -> int:
        return 16 - len(picked_rows)

    n_fb = sum(1 for r in picked_rows if r["seg_status"] == "fallback")
    for _, row in pool[pool["seg_status"] == "fallback"].iterrows():
        if need() <= 0 or n_fb >= 5:
            break
        if try_add(row):
            n_fb += 1

    n_cat = sum(1 for r in picked_rows if r["species"] == "cat")
    n_dog = sum(1 for r in picked_rows if r["species"] == "dog")
    for _, row in pool.iterrows():
        if need() <= 0:
            break
        if row["species"] == "cat" and n_cat >= 8:
            continue
        if row["species"] == "dog" and n_dog >= 8:
            continue
        if try_add(row):
            if row["species"] == "cat":
                n_cat += 1
            else:
                n_dog += 1

    for _, row in pool.iterrows():
        if need() <= 0:
            break
        try_add(row)

    if len(picked_rows) < 16:
        raise RuntimeError(f"Só {len(picked_rows)} IDs com máscara preservada")

    df = pd.DataFrame(picked_rows).head(16)
    # ordem fixa determinística
    df = df.sort_values(["breed", "id"]).reset_index(drop=True)
    # reordenar as chaves de pairs na ordem do df
    pairs = {i: pairs[i] for i in df["id"].tolist()}
    _ = rng
    return df, pairs



def build_pair(
    row: pd.Series,
    originals_root: Path,
    dataset_dir: Path,
    image_size: int,
) -> dict:
    """Constrói A, B e máscara com a mesma geometria letterbox."""
    from genpets.data.segment import load_trimap
    from genpets.common.paths import assets_dir

    rgb = Image.open(originals_root / row["image_path"]).convert("RGB")
    stem = Path(row["image_path"]).stem

    # máscara nativa: preferir a que corresponde a mask_source
    mask_native = None
    if row["mask_source"] == "trimap_fallback":
        tp = assets_dir() / "trimaps" / f"{stem}.png"
        if tp.exists():
            mask_native = load_trimap(tp)
            if mask_native.shape != (rgb.size[1], rgb.size[0]):
                mask_native = (
                    np.asarray(
                        Image.fromarray(mask_native.astype(np.uint8) * 255, mode="L").resize(
                            rgb.size, Image.Resampling.NEAREST
                        )
                    )
                    > 127
                )
    # se deeplab ou trimap não estiver disponível: usar máscara letterbox do dataset
    # e construir B a partir do composto salvo; A via letterbox do original.
    composed_disk = Image.open(dataset_dir / row["out_image"]).convert("RGB")
    mask_disk = np.asarray(Image.open(dataset_dir / row["out_mask"]).convert("L")) > 127

    if mask_native is not None and mask_native.any():
        arm_a = letterbox_white(rgb, image_size)
        arm_b = letterbox_white(compose_on_white(rgb, mask_native), image_size)
        mask_lb = letterbox_mask(mask_native, image_size)
        rebuild = "native_mask+letterbox"
    else:
        # deeplab: não reexecutamos o segmentador; usamos letterbox do original + composto em disco
        arm_a = letterbox_white(rgb, image_size)
        arm_b = composed_disk.resize((image_size, image_size), Image.Resampling.BILINEAR) if composed_disk.size != (image_size, image_size) else composed_disk
        # o composto já é letterbox 128
        arm_b = composed_disk if composed_disk.size == (image_size, image_size) else arm_b
        mask_lb = mask_disk
        rebuild = "letterbox_original + composed_disk"

    a_np = np.asarray(arm_a, dtype=np.uint8)
    b_np = np.asarray(arm_b, dtype=np.uint8)
    # correspondência FG
    if mask_lb.any():
        fg_mae = float(np.abs(a_np[mask_lb].astype(np.float32) - b_np[mask_lb].astype(np.float32)).mean() / 255.0)
    else:
        fg_mae = float("nan")
    disk_b = np.asarray(composed_disk.resize((image_size, image_size), Image.Resampling.BILINEAR), dtype=np.uint8)
    vs_disk = float(np.abs(b_np.astype(np.float32) - disk_b.astype(np.float32)).mean() / 255.0)

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "mask": mask_lb.astype(bool),
        "fg_mae_a_vs_b": fg_mae,
        "b_vs_composed_disk_mae": vs_disk,
        "rebuild": rebuild,
        "animal_pixels": int(mask_lb.sum()),
        "animal_frac": float(mask_lb.mean()),
    }


def save_pretrain_grid(ids_df: pd.DataFrame, pairs: dict, out_path: Path) -> None:
    n = len(ids_df)
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.1 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    axes[0, 0].set_title("A fundo original")
    axes[0, 1].set_title("B fundo branco")
    axes[0, 2].set_title("A + máscara")
    for i, row in ids_df.iterrows():
        p = pairs[row["id"]]
        a = np.asarray(p["arm_a"])
        b = np.asarray(p["arm_b"])
        ov = overlay_mask(a, p["mask"])
        axes[i, 0].imshow(a)
        axes[i, 1].imshow(b)
        axes[i, 2].imshow(ov)
        for j in range(3):
            axes[i, j].axis("off")
        axes[i, 0].set_ylabel(
            f"{row['id'][:8]}\n{row['breed'][:10]}\n{row['seg_status']}",
            fontsize=7,
            rotation=0,
            labelpad=32,
            va="center",
        )
    fig.suptitle("Pré-treino: 16 duplas A/B (mesmo enquadramento)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def make_batch(ids_df: pd.DataFrame, pairs: dict, arm: str, device: torch.device):
    xs, bs = [], []
    for _, row in ids_df.iterrows():
        img = pairs[row["id"]]["arm_a" if arm == "A" else "arm_b"]
        xs.append(to_tensor_m11(img))
        bs.append(BREED_TO_IDX[row["breed"]])
    x = torch.stack(xs, dim=0).to(device)
    b = torch.tensor(bs, dtype=torch.long, device=device)
    return x, b


@torch.inference_mode()
def eval_arm(model, x, b, masks: list[np.ndarray]) -> dict:
    model.eval()
    recon, _ = model(x, b)
    x01 = ((x + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
    r01 = ((recon + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
    rows = []
    for i, mask in enumerate(masks):
        err = np.abs(x01[i] - r01[i]).mean(axis=0)  # HW
        m = mask.astype(bool)
        mae_full = float(err.mean())
        mae_animal = float(err[m].mean()) if m.any() else float("nan")
        mae_bg = float(err[~m].mean()) if (~m).any() else float("nan")
        rows.append({"mae_full": mae_full, "mae_animal": mae_animal, "mae_bg": mae_bg})
    return {
        "per_image": rows,
        "mae_animal_mean": float(np.nanmean([r["mae_animal"] for r in rows])),
        "mae_full_mean": float(np.nanmean([r["mae_full"] for r in rows])),
        "mae_bg_mean": float(np.nanmean([r["mae_bg"] for r in rows])),
        "recon": recon.cpu(),
        "input": x.cpu(),
    }


def save_recon_grid(
    ids_df: pd.DataFrame,
    ev_a: dict,
    ev_b: dict,
    step: int,
    out_path: Path,
) -> None:
    n = len(ids_df)
    fig, axes = plt.subplots(n, 4, figsize=(11, 2.1 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for j, t in enumerate(["Entrada A", "Recon A", "Entrada B", "Recon B"]):
        axes[0, j].set_title(t, fontsize=10)
    for i in range(n):
        panels = [
            tensor_to_rgb_uint8(ev_a["input"][i]),
            tensor_to_rgb_uint8(ev_a["recon"][i]),
            tensor_to_rgb_uint8(ev_b["input"][i]),
            tensor_to_rgb_uint8(ev_b["recon"][i]),
        ]
        for j, im in enumerate(panels):
            axes[i, j].imshow(im)
            axes[i, j].axis("off")
        rid = ids_df.iloc[i]["id"]
        axes[i, 0].set_ylabel(rid[:8], fontsize=7, rotation=0, labelpad=28, va="center")
    fig.suptitle(f"Passo {step}: A (fundo original) vs B (fundo branco)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def save_ckpt(path: Path, model, opt, step: int, arm: str, seed: int, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "arm": arm,
            "seed": seed,
            **extra,
        },
        path,
    )


def main() -> None:
    cfg = load_cfg()
    device = resolve_device(cfg.get("device"))
    image_size = int(cfg["image_size"])
    latent_dim = int(cfg["latent_dim"])
    lr = float(cfg["lr"])
    total_steps = int(cfg["total_steps"])
    eval_steps = [int(s) for s in cfg["eval_steps"]]
    sel_seed = int(cfg["selection_seed"])
    train_seed = int(cfg["train_seed"])
    min_frac = float(cfg["min_animal_frac"])
    dataset_dir = Path(cfg["dataset_dir"])
    originals_root = Path(cfg["originals_root"])

    out = HERE / "out"
    data_dir = HERE / "data"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log(f"device={device}")
    man = pd.read_csv(dataset_dir / "manifest.csv")
    min_lb = float(cfg.get("min_animal_frac_letterbox", 0.25))
    ids_df, pairs = select_ids_with_pairs(
        man,
        originals_root,
        dataset_dir,
        image_size,
        seed=sel_seed,
        min_frac=min_frac,
        min_lb_frac=min_lb,
    )
    assert len(ids_df) == 16, len(ids_df)
    assert ids_df["breed"].nunique() == 10, ids_df["breed"].nunique()
    assert set(ids_df["species"]) >= {"cat", "dog"}
    assert set(ids_df["seg_status"]) >= {"ok", "fallback"}

    # limpar e salvar pares
    for d in (data_dir / "A", data_dir / "B", data_dir / "masks"):
        for f in d.glob("*.png"):
            f.unlink()
    meta_rows = []
    for _, row in ids_df.iterrows():
        p = pairs[row["id"]]
        p["arm_a"].save(data_dir / "A" / f"{row['id']}.png")
        p["arm_b"].save(data_dir / "B" / f"{row['id']}.png")
        Image.fromarray((p["mask"].astype(np.uint8) * 255), mode="L").save(
            data_dir / "masks" / f"{row['id']}.png"
        )
        meta_rows.append(
            {
                "id": row["id"],
                "breed": row["breed"],
                "species": row["species"],
                "seg_status": row["seg_status"],
                "mask_source": row["mask_source"],
                "animal_area_fraction_manifest": float(row["animal_area_fraction"]),
                "animal_frac_letterbox": p["animal_frac"],
                "animal_pixels": p["animal_pixels"],
                "fg_mae_a_vs_b": p["fg_mae_a_vs_b"],
                "b_vs_composed_disk_mae": p["b_vs_composed_disk_mae"],
                "rebuild": p["rebuild"],
                "image_path": row["image_path"],
            }
        )
        assert p["animal_pixels"] > 0
        # mesma posição/contagem: máscara única para A e B
        assert p["animal_pixels"] == int(p["mask"].sum())

    ids_csv = HERE / "ids_seleccionados.csv"
    pd.DataFrame(meta_rows).to_csv(ids_csv, index=False)
    ids_df.to_csv(HERE / "ids_raw_manifest.csv", index=False)
    log(f"IDs salvos em {ids_csv}")
    log("animal_pixels=" + str(pd.DataFrame(meta_rows)["animal_pixels"].tolist()))
    log(
        "animal_frac_lb min="
        + str(pd.DataFrame(meta_rows)["animal_frac_letterbox"].min())
        + " fg_mae_a_vs_b max="
        + str(pd.DataFrame(meta_rows)["fg_mae_a_vs_b"].max())
        + " b_vs_disk max="
        + str(pd.DataFrame(meta_rows)["b_vs_composed_disk_mae"].max())
    )

    save_pretrain_grid(ids_df, pairs, out / "grids" / "pretrain_pares_AB.png")

    # --- treino pareado ---
    set_seed(train_seed)
    base = ConditionalAE(num_breeds=10, latent_dim=latent_dim, image_size=image_size)
    init_state = copy.deepcopy(base.state_dict())
    torch.save({"model": init_state, "seed": train_seed}, out / "checkpoints" / "init.pt")

    models = {}
    opts = {}
    for arm in ("A", "B"):
        m = ConditionalAE(num_breeds=10, latent_dim=latent_dim, image_size=image_size)
        m.load_state_dict(copy.deepcopy(init_state))
        m.to(device)
        opt = torch.optim.Adam(m.parameters(), lr=lr)  # igual ao loop.py AE
        models[arm] = m
        opts[arm] = opt

    masks = [pairs[i]["mask"] for i in ids_df["id"].tolist()]
    x_a, b_idx = make_batch(ids_df, pairs, "A", device)
    x_b, _ = make_batch(ids_df, pairs, "B", device)

    # eval step 0
    metrics_rows = []
    per_image_rows = []

    def run_eval(step: int) -> None:
        ev = {}
        for arm, x in (("A", x_a), ("B", x_b)):
            ev[arm] = eval_arm(models[arm], x, b_idx, masks)
            save_ckpt(
                out / "checkpoints" / arm / f"step_{step:05d}.pt",
                models[arm],
                opts[arm],
                step,
                arm,
                train_seed,
                {"lr": lr, "latent_dim": latent_dim, "image_size": image_size},
            )
        save_recon_grid(
            ids_df, ev["A"], ev["B"], step, out / "grids" / f"recon_step_{step:05d}.png"
        )
        metrics_rows.append(
            {
                "step": step,
                "mae_animal_A": ev["A"]["mae_animal_mean"],
                "mae_animal_B": ev["B"]["mae_animal_mean"],
                "mae_full_A": ev["A"]["mae_full_mean"],
                "mae_full_B": ev["B"]["mae_full_mean"],
                "mae_bg_A": ev["A"]["mae_bg_mean"],
                "mae_bg_B": ev["B"]["mae_bg_mean"],
                "delta_animal_mean": ev["B"]["mae_animal_mean"] - ev["A"]["mae_animal_mean"],
            }
        )
        for i, rid in enumerate(ids_df["id"].tolist()):
            da = ev["A"]["per_image"][i]
            db = ev["B"]["per_image"][i]
            per_image_rows.append(
                {
                    "step": step,
                    "id": rid,
                    "breed": ids_df.iloc[i]["breed"],
                    "mae_animal_A": da["mae_animal"],
                    "mae_animal_B": db["mae_animal"],
                    "mae_full_A": da["mae_full"],
                    "mae_full_B": db["mae_full"],
                    "mae_bg_A": da["mae_bg"],
                    "mae_bg_B": db["mae_bg"],
                    "delta_animal": db["mae_animal"] - da["mae_animal"],
                }
            )
        log(
            f"step={step} mae_animal A={ev['A']['mae_animal_mean']:.4f} "
            f"B={ev['B']['mae_animal_mean']:.4f} "
            f"delta(B-A)={ev['B']['mae_animal_mean']-ev['A']['mae_animal_mean']:+.4f}"
        )

    run_eval(0)

    # laço de treino: cada step = 1 batch de 16 (ordem fixa)
    loss_log = []
    for step in range(1, total_steps + 1):
        for arm, x in (("A", x_a), ("B", x_b)):
            models[arm].train()
            opts[arm].zero_grad()
            recon, _ = models[arm](x, b_idx)
            loss = nn.functional.mse_loss(recon, x)
            loss.backward()
            opts[arm].step()
            if arm == "A":
                loss_a = float(loss.item())
            else:
                loss_b = float(loss.item())
        loss_log.append({"step": step, "loss_A": loss_a, "loss_B": loss_b})
        if step in eval_steps:
            run_eval(step)
        elif step % 500 == 0:
            log(f"step={step} loss_A={loss_a:.4f} loss_B={loss_b:.4f}")

    metrics_df = pd.DataFrame(metrics_rows)
    per_df = pd.DataFrame(per_image_rows)
    metrics_df.to_csv(out / "metrics_by_step.csv", index=False)
    per_df.to_csv(out / "metrics_per_image_step.csv", index=False)
    pd.DataFrame(loss_log).to_csv(out / "train_loss.csv", index=False)

    # resumo final 4400
    final = per_df[per_df["step"] == total_steps].copy()
    summary = {
        "n": int(len(final)),
        "delta_animal_mean": float(final["delta_animal"].mean()),
        "delta_animal_median": float(final["delta_animal"].median()),
        "n_B_better": int((final["delta_animal"] < 0).sum()),
        "n_A_better": int((final["delta_animal"] > 0).sum()),
        "n_tie": int((final["delta_animal"] == 0).sum()),
        "mae_animal_A_mean": float(final["mae_animal_A"].mean()),
        "mae_animal_B_mean": float(final["mae_animal_B"].mean()),
    }
    (out / "summary_step_4400.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    log("summary@4400: " + json.dumps(summary))

    # curvas
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(metrics_df["step"], metrics_df["mae_animal_A"], "o-", label="A fundo original")
    ax.plot(metrics_df["step"], metrics_df["mae_animal_B"], "s-", label="B fundo branco")
    ax.set_xlabel("Passo (updates)")
    ax.set_ylabel("MAE animal (RGB [0,1])")
    ax.set_title("Memorização 16 imgs: MAE no animal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curves" / "mae_animal_por_paso.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(metrics_df["step"], metrics_df["delta_animal_mean"], "D-", color="C2")
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Passo")
    ax.set_ylabel("delta_animal = MAE_B - MAE_A")
    ax.set_title("Negativo favorece a segmentação (B)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curves" / "delta_animal_por_paso.png", dpi=130)
    plt.close(fig)

    (out / "logs" / "ablacao.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
