"""Parada controlada do treino via arquivo sentinela.

Uso:
  touch runs/fashion_mnist/STOP          # pede parada (Fashion)
  touch runs/STOP                        # default generico
  GENPETS_STOP_FILE=caminho/STOP ...

O loop de treino consulta a sentinela ao fim de cada epoca (apos salvar last.pt).
O processo em execucao so obedece apos carregar este modulo (nova invocacao).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from genpets.common.paths import runs_dir

# Codigo de saida para pipeline shell (set -e interrompe os proximos passos)
EXIT_STOPPED = 2


def default_stop_path() -> Path:
    env = os.environ.get("GENPETS_STOP_FILE", "").strip()
    if env:
        return Path(env)
    return runs_dir() / "STOP"


def candidate_stop_paths() -> list[Path]:
    """Caminhos consultados (qualquer um ativo pede parada)."""
    paths: list[Path] = []
    env = os.environ.get("GENPETS_STOP_FILE", "").strip()
    if env:
        paths.append(Path(env))
    paths.append(runs_dir() / "fashion_mnist" / "STOP")
    paths.append(runs_dir() / "STOP")
    # dedup preservando ordem
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        key = str(p.resolve()) if p.exists() else str(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def stop_requested(stop_path: Path | None = None) -> bool:
    if stop_path is not None:
        return Path(stop_path).is_file()
    return any(p.is_file() for p in candidate_stop_paths())


def active_stop_path() -> Path | None:
    for p in candidate_stop_paths():
        if p.is_file():
            return p
    return None


def request_stop(stop_path: Path | None = None, reason: str = "manual") -> Path:
    """Cria a sentinela STOP (nao mata processos)."""
    path = Path(stop_path) if stop_path is not None else default_stop_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reason": reason,
        "requested_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def clear_stop(stop_path: Path | None = None) -> bool:
    """Remove sentinela(s). Se path None, remove todas as candidatas existentes."""
    if stop_path is not None:
        path = Path(stop_path)
        if path.is_file():
            path.unlink()
            return True
        return False
    removed = False
    for p in candidate_stop_paths():
        if p.is_file():
            p.unlink()
            removed = True
    return removed


def write_pipeline_state(state_dir: Path, **fields: Any) -> Path:
    """Escreve estado legivel para retomar (nao altera checkpoints)."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    out = state_dir / "pipeline_state.json"
    data = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "stop_file": str(active_stop_path() or default_stop_path()),
        **fields,
    }
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def abort_if_stop_requested(stage: str) -> None:
    """Encerra o processo com EXIT_STOPPED se houver sentinela."""
    if not stop_requested():
        return
    path = active_stop_path()
    print(
        f"[{stage}] Parada pedida pela sentinela {path}. "
        f"Encerrando com codigo {EXIT_STOPPED} (nao executa este passo).",
        flush=True,
    )
    raise SystemExit(EXIT_STOPPED)
