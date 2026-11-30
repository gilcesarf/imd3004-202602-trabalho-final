"""Helpers de manifiestos CSV."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


def stable_id(relative_path: str) -> str:
    """ID estable derivado del path relativo normalizado."""
    norm = relative_path.replace("\\", "/").lstrip("./")
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def read_split_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = {"image_path", "breed", "species"}
    if set(df.columns) != expected and not expected.issubset(set(df.columns)):
        raise ValueError(f"Columnas inesperadas en {path}: {list(df.columns)}")
    return df[list(expected)].copy()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
