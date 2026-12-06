#!/usr/bin/env bash
# Genera la curva de entrenamiento de una familia y un bloque.
#
# Uso:
#   ./plot_curva_familia.sh <familia> <bloque> [teste|treino]
#
# El split por defecto es teste.
# treino usa el Fréchet de validación del checkpoint, calculado durante el entrenamiento.
# No hay Fréchet del split de train en los runs Fashion.
#
# Ejemplos:
#   ./plot_curva_familia.sh ae 2
#   ./plot_curva_familia.sh flow_ms 2 teste
#   ./plot_curva_familia.sh vae 3 treino
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python3"
if [[ ! -x "$PY" ]]; then
  echo "Error: falta .venv. Ejecute antes: ./setup_env.sh" >&2
  exit 1
fi

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Uso: $0 <familia> <bloque> [teste|treino]" >&2
  echo "Familias: ae vae cgan ddpm_unet flow_ms" >&2
  exit 2
fi

FAM="$1"
BLOCK="$2"
SPLIT="${3:-teste}"

"$PY" scripts/plot_curva_familia.py --family "$FAM" --block "$BLOCK" --split "$SPLIT"
