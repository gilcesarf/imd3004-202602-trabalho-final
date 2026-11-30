#!/usr/bin/env bash
# Cria .venv/, instala requirements.txt e o pacote local genpets em modo editable.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      ver="$("$candidate" -c 'import sys; print("%d.%d"%sys.version_info[:2])')"
      major="${ver%%.*}"
      minor="${ver#*.}"
      if [[ "$major" -eq 3 && "$minor" -ge 11 && "$minor" -lt 14 ]]; then
        PYTHON_BIN="$candidate"
        break
      fi
    fi
  done
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "Erro: e necessario Python 3.11–3.13 (validado: 3.12). Defina PYTHON_BIN." >&2
  exit 1
fi

echo "Usando interpretador: $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv .venv
fi

.venv/bin/python3 -m pip install --upgrade pip setuptools wheel
.venv/bin/python3 -m pip install -r requirements.txt
.venv/bin/python3 -m pip install -e .

echo "Ambiente pronto. Exemplo: .venv/bin/python3 -c 'import genpets; print(genpets.__version__)'"
