#!/usr/bin/env python3
"""Etapa 2: segmentacion, composicion y elegibilidad por fraccion de area."""

from __future__ import annotations

import argparse

from genpets.common.paths import data_dir
from genpets.data.segment import build_segmented_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--audit-manifest", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--resolution", type=int, default=128)
    p.add_argument("--min-area", type=float, default=0.02)
    p.add_argument("--trimap-fallback", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    audit = args.audit_manifest or str(data_dir() / "audit_v1" / "manifest.csv")
    out = args.out or str(data_dir() / f"segmentado_{args.resolution}_v1")
    df = build_segmented_dataset(
        audit_manifest=audit,
        out_dir=out,
        resolution=args.resolution,
        min_animal_area_fraction=args.min_area,
        use_trimap_fallback=args.trimap_fallback,
        limit=args.limit,
        device=args.device,
    )
    print(f"elegibles={int(df['eligible'].sum())}/{len(df)} -> {out}")


if __name__ == "__main__":
    main()
