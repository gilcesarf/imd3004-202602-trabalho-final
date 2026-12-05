"""Segmentação com DeepLabV3 e avaliação/fallback via trimaps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
from tqdm import tqdm

from genpets.common.config import save_yaml
from genpets.common.device import resolve_device
from genpets.common.io_rgb import load_rgb, save_png
from genpets.common.paths import assets_dir, data_dir
from genpets.data.compose import compose_on_white, letterbox_mask, letterbox_white
from genpets.data.manifests import write_csv

# COCO: 8=cat, 17=dog (DeepLabV3 torchvision)
COCO_CAT = 8
COCO_DOG = 17


def load_trimap(path: Path) -> np.ndarray:
    """Trimap Oxford: 1=FG, 2=BG, 3=unclassified. Devolve máscara FG bool."""
    arr = np.asarray(Image.open(path))
    return arr == 1


def animal_area_fraction(mask: np.ndarray) -> float:
    """Fração de área do animal em resolução nativa (antes do letterbox)."""
    h, w = mask.shape
    if h * w == 0:
        return 0.0
    return float(mask.astype(bool).sum()) / float(h * w)


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Conserva o maior componente conectado 4-conectado."""
    from scipy import ndimage

    labeled, n = ndimage.label(mask.astype(bool))
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = ndimage.sum(mask, labeled, index=range(1, n + 1))
    best = int(np.argmax(counts)) + 1
    return labeled == best


class DeepLabPetSegmenter:
    """Segmentador DeepLabV3-ResNet50 (COCO) com pesos congelados."""

    def __init__(self, device: str | None = None, score_thresh: float = 0.5):
        self.device = str(resolve_device(device))
        self.score_thresh = score_thresh
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        self.model = deeplabv3_resnet50(weights=weights)
        self.model.eval()
        self.model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.weights_name = str(weights)
        self.preprocess = weights.transforms()

    @torch.inference_mode()
    def predict_mask(self, rgb: Image.Image) -> np.ndarray:
        """Devolve máscara bool HxW na resolução da imagem de entrada."""
        # o preprocess do torchvision redimensiona; interpolamos de volta
        batch = self.preprocess(rgb).unsqueeze(0).to(self.device)
        out = self.model(batch)["out"][0]  # C x h' x w'
        probs = torch.softmax(out, dim=0)
        pet = torch.maximum(probs[COCO_CAT], probs[COCO_DOG])
        small = (pet >= self.score_thresh).cpu().numpy()
        # redimensiona para o tamanho original
        m_img = Image.fromarray((small.astype(np.uint8) * 255), mode="L")
        m_img = m_img.resize(rgb.size, Image.Resampling.NEAREST)
        mask = np.asarray(m_img) > 127
        return largest_connected_component(mask)


def iou_bool(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


def build_segmented_dataset(
    *,
    audit_manifest: Path,
    out_dir: Path,
    resolution: int = 64,
    min_animal_area_fraction: float = 0.02,
    use_trimap_fallback: bool = False,
    score_thresh: float = 0.5,
    device: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Gera dataset segmentado versionado. Não modifica data/images originais."""
    out_dir = Path(out_dir)
    img_out = out_dir / "images"
    mask_out = out_dir / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(audit_manifest)
    if limit is not None:
        man = man.head(limit).copy()

    segmenter = DeepLabPetSegmenter(device=device, score_thresh=score_thresh)
    trimap_root = assets_dir() / "trimaps"
    data_root = data_dir()

    rows: list[dict[str, Any]] = []
    for _, r in tqdm(man.iterrows(), total=len(man), desc="segment"):
        rel = r["image_path"]
        stem = Path(rel).stem
        src = data_root / rel
        rgb = load_rgb(src)
        mask = segmenter.predict_mask(rgb)
        status = "ok"
        source = "deeplabv3"
        frac = animal_area_fraction(mask)

        trimap_path = trimap_root / f"{stem}.png"
        trimap_iou = None
        if trimap_path.exists():
            gt = load_trimap(trimap_path)
            # o trimap pode diferir em tamanho raro; ajustar
            if gt.shape != mask.shape:
                gt_img = Image.fromarray(gt.astype(np.uint8) * 255, mode="L").resize(
                    rgb.size, Image.Resampling.NEAREST
                )
                gt = np.asarray(gt_img) > 127
            trimap_iou = iou_bool(mask, gt)

        if (not mask.any()) or frac < min_animal_area_fraction:
            if use_trimap_fallback and trimap_path.exists():
                mask = load_trimap(trimap_path)
                if mask.shape != (rgb.size[1], rgb.size[0]):
                    mask = (
                        np.asarray(
                            Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize(
                                rgb.size, Image.Resampling.NEAREST
                            )
                        )
                        > 127
                    )
                frac = animal_area_fraction(mask)
                source = "trimap_fallback"
                status = "fallback"
                if (not mask.any()) or frac < min_animal_area_fraction:
                    status = "excluded"
            else:
                status = "excluded"

        eligible = status in ("ok", "fallback") and mask.any() and frac >= min_animal_area_fraction
        composed = None
        mask_lb = None
        if eligible:
            composed = letterbox_white(compose_on_white(rgb, mask), resolution)
            mask_lb = letterbox_mask(mask, resolution)
            save_png(composed, img_out / f"{stem}.png")
            Image.fromarray((mask_lb.astype(np.uint8) * 255), mode="L").save(
                mask_out / f"{stem}.png"
            )

        rows.append(
            {
                "id": r["id"],
                "image_path": rel,
                "breed": r["breed"],
                "species": r["species"],
                "split": r["split"],
                "sha256_src": r.get("sha256", ""),
                "eligible": bool(eligible),
                "animal_area_fraction": frac,
                "seg_status": status,
                "mask_source": source if eligible or status == "fallback" else source,
                "trimap_iou": trimap_iou,
                "out_image": f"images/{stem}.png" if eligible else "",
                "out_mask": f"masks/{stem}.png" if eligible else "",
                "native_w": rgb.size[0],
                "native_h": rgb.size[1],
            }
        )

    df = pd.DataFrame(rows)
    write_csv(df, out_dir / "manifest.csv")

    # qualidade por raça/split
    q = (
        df.groupby(["split", "breed"])
        .agg(
            n=("id", "count"),
            eligible=("eligible", "sum"),
            mean_frac=("animal_area_fraction", "mean"),
            mean_iou=("trimap_iou", "mean"),
        )
        .reset_index()
    )
    write_csv(q, out_dir / "quality_by_breed_split.csv")

    cfg = {
        "resolution": resolution,
        "min_animal_area_fraction": min_animal_area_fraction,
        "use_trimap_fallback": use_trimap_fallback,
        "score_thresh": score_thresh,
        "segmenter": "deeplabv3_resnet50_coco",
        "weights": segmenter.weights_name,
        "coco_classes": {"cat": COCO_CAT, "dog": COCO_DOG},
        "eligibility": "animal_area_fraction before letterbox; no color/brightness",
        "n_total": int(len(df)),
        "n_eligible": int(df["eligible"].sum()),
    }
    save_yaml(out_dir / "config.yaml", cfg)

    report = [
        "# Qualidade de segmentação",
        "",
        f"- Total: {len(df)}; elegíveis: {int(df['eligible'].sum())}",
        f"- Limiar min_animal_area_fraction: {min_animal_area_fraction}",
        f"- Fallback trimap: {use_trimap_fallback}",
        f"- Excluídos: {int((~df['eligible']).sum())}",
        "",
        "Elegibilidade baseada só em fração de área de máscara (pre-resize).",
    ]
    (out_dir / "quality_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df
