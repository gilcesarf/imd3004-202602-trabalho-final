#!/usr/bin/env python3
"""Etapa 1: auditoria de dados originais (somente leitura)."""

from __future__ import annotations

import argparse
import json

from genpets.common.paths import data_dir, repo_root
from genpets.data.audit import run_audit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None, help="Diretório de saída (padrão: data/audit_v1)")
    args = p.parse_args()
    out = args.out or str(data_dir() / "audit_v1")
    summary = run_audit(data_dir(), out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Escrito em {out} (raiz do repositório: {repo_root()})")


if __name__ == "__main__":
    main()
