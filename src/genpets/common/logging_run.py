"""Manifesto de ejecucion y utilidades de logging."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def build_run_manifest(
    *,
    repo: Path,
    run_id: str,
    config: dict[str, Any],
    data_manifest_hash: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import genpets

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(repo),
        "python": sys.version,
        "platform": platform.platform(),
        "genpets_version": genpets.__version__,
        "data_manifest_hash": data_manifest_hash,
        "config": config,
    }
    if extra:
        manifest.update(extra)
    return manifest


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
