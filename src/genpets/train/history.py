"""Historial de entrenamiento con deduplicacion por epoca."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


class TrainingHistory:
    """Registra metricas por epoca; al retomar, sobrescribe la epoca repetida."""

    def __init__(self):
        self.rows: dict[int, dict[str, Any]] = {}

    def log(self, epoch: int, metrics: dict[str, Any]) -> None:
        row = {"epoch": int(epoch), **metrics}
        self.rows[int(epoch)] = row

    def to_frame(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame()
        df = pd.DataFrame([self.rows[k] for k in sorted(self.rows)])
        return df.sort_values("epoch").reset_index(drop=True)

    def save_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_csv(path, index=False)

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for k in sorted(self.rows):
                f.write(json.dumps(self.rows[k], ensure_ascii=False) + "\n")

    @classmethod
    def load_csv(cls, path: Path) -> "TrainingHistory":
        h = cls()
        if not path.exists():
            return h
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            d = r.to_dict()
            epoch = int(d.pop("epoch"))
            h.log(epoch, d)
        return h

    def state_dict(self) -> dict[str, Any]:
        return {"rows": self.rows}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        raw = state.get("rows", {})
        self.rows = {int(k): v for k, v in raw.items()}
