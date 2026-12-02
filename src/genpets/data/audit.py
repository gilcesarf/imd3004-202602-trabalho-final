"""Auditoria de dados originais (somente leitura)."""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from genpets.common.io_rgb import load_rgb
from genpets.data.manifests import read_split_csv, sha256_file, stable_id, write_csv


def _basename_from_legacy(line: str) -> str:
    return Path(line.strip()).name


def run_audit(data_root: Path, out_dir: Path) -> dict[str, Any]:
    """Audita CSVs e imagens sem modificar originais. Escreve em out_dir."""
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = data_root / "images"

    rows: list[dict[str, Any]] = []
    missing_on_disk: list[dict[str, str]] = []
    path_to_splits: dict[str, list[str]] = collections.defaultdict(list)

    for split in ("train", "val", "test"):
        csv_path = data_root / f"{split}.csv"
        df = read_split_csv(csv_path)
        for _, r in df.iterrows():
            rel = str(r["image_path"]).replace("\\", "/")
            path_to_splits[rel].append(split)
            fp = data_root / rel
            entry: dict[str, Any] = {
                "id": stable_id(rel),
                "image_path": rel,
                "breed": r["breed"],
                "species": r["species"],
                "split": split,
                "exists": fp.exists(),
                "sha256": "",
                "width": None,
                "height": None,
                "mode_after_rgb": "",
                "flags": "",
            }
            if not fp.exists():
                missing_on_disk.append({"split": split, "image_path": rel})
                rows.append(entry)
                continue
            digest = sha256_file(fp)
            entry["sha256"] = digest
            try:
                with Image.open(fp) as raw:
                    entry["flags"] = f"orig_mode={raw.mode}"
                img = load_rgb(fp)
                entry["width"], entry["height"] = img.size
                entry["mode_after_rgb"] = img.mode
            except Exception as exc:  # noqa: BLE001
                entry["flags"] = f"read_error:{exc}"
            rows.append(entry)

    manifest = pd.DataFrame(rows)

    # Duplicados por contenido
    hash_groups = (
        manifest[manifest["sha256"] != ""]
        .groupby("sha256")
        .agg(
            n=("id", "count"),
            paths=("image_path", lambda s: sorted(set(s))),
            splits=("split", lambda s: sorted(set(s))),
        )
        .reset_index()
    )
    dup_content = hash_groups[hash_groups["n"] > 1].copy()
    if len(dup_content):
        dup_content["paths"] = dup_content["paths"].apply(lambda x: "|".join(x))
        dup_content["splits"] = dup_content["splits"].apply(lambda x: "|".join(x))
        write_csv(dup_content, out_dir / "duplicate_hashes.csv")
    else:
        write_csv(
            pd.DataFrame(columns=["sha256", "n", "paths", "splits"]),
            out_dir / "duplicate_hashes.csv",
        )

    cross_path = {p: splits for p, splits in path_to_splits.items() if len(set(splits)) > 1}

    disk = {f"images/{p.name}" for p in images_dir.glob("*.jpg")}
    csv_union = set(path_to_splits)
    in_csv_not_disk = sorted(csv_union - disk)
    in_disk_not_csv = sorted(disk - csv_union)

    # Listas legacy
    missing_list_path = data_root / "missing-list.txt"
    missing_bbox_path = data_root / "missing-bounding-boxes.txt"
    missing_list = [
        _basename_from_legacy(l)
        for l in missing_list_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    missing_bbox = [
        _basename_from_legacy(l)
        for l in missing_bbox_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    ml_present = sum(1 for n in missing_list if (images_dir / n).exists())
    mb_present = sum(1 for n in missing_bbox if (images_dir / n).exists())

    # kfold
    kfold = set(read_split_csv(data_root / "kfold_train_val.csv")["image_path"])
    tv = set()
    for split in ("train", "val"):
        tv |= set(read_split_csv(data_root / f"{split}.csv")["image_path"])

    counts = (
        manifest.groupby(["split", "breed"]).size().unstack(fill_value=0).to_dict()
    )
    split_counts = manifest["split"].value_counts().to_dict()

    write_csv(manifest.sort_values(["split", "breed", "image_path"]), out_dir / "manifest.csv")

    report_lines = [
        "# Auditoria de dados (somente leitura)",
        "",
        f"- Linhas no manifesto: {len(manifest)}",
        f"- Contagens por split: {split_counts}",
        f"- Missing on disk: {len(missing_on_disk)}",
        f"- Paths em múltiplos splits: {len(cross_path)}",
        f"- CSV union: {len(csv_union)}; disco JPG: {len(disk)}",
        f"- No CSV e não no disco: {len(in_csv_not_disk)}; no disco e não no CSV: {len(in_disk_not_csv)}",
        f"- Duplicados por SHA256 (grupos): {len(dup_content)}",
        f"- kfold == train∪val: {kfold == tv} (kfold={len(kfold)}, tv={len(tv)})",
        f"- missing-list.txt: {len(missing_list)} entradas, {ml_present} presentes em images/",
        f"- missing-bounding-boxes.txt: {len(missing_bbox)} entradas, {mb_present} presentes",
        "",
        "Os originais em data/images e CSVs não foram modificados.",
    ]
    (out_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary = {
        "n_manifest": len(manifest),
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "missing_on_disk": len(missing_on_disk),
        "cross_path_overlap": len(cross_path),
        "duplicate_hash_groups": int(len(dup_content)),
        "kfold_eq_train_val": kfold == tv,
        "breed_counts": {str(k): v for k, v in counts.items()},
    }
    return summary
