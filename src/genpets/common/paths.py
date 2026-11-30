"""Resolucion de rutas relativas a la raiz del repositorio."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Devuelve la raiz del repositorio (padre de src/)."""
    return Path(__file__).resolve().parents[3]


def data_dir() -> Path:
    return repo_root() / "data"


def assets_dir() -> Path:
    return repo_root() / "assets"


def runs_dir() -> Path:
    return repo_root() / "runs"


def configs_dir() -> Path:
    return repo_root() / "configs"
