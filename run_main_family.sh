#!/usr/bin/env bash
# Executa a rodada main Fashion por família (e opcionalmente por bloco).
#
# Uso:
#   ./run_main_family.sh ae
#   ./run_main_family.sh ddpm_unet --block 0
#   ./run_main_family.sh cgan --block 0 --block 1
#   BLOCKS=2 ./run_main_family.sh vae          # só blocos 0..1
#   ./run_main_family.sh flow_ms --clear-stop
#
# Config: CONFIG=configs/experiment_fashion.yaml (default)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python3"
if [[ ! -x "$PY" ]]; then
  echo "Erro: falta .venv. Execute antes: ./setup_env.sh" >&2
  exit 1
fi

if [[ $# -lt 1 ]]; then
  echo "Uso: $0 <familia> [--block N ...] [--blocks N] [--clear-stop] [--device mps]" >&2
  echo "Famílias: ae vae cgan ddpm_unet flow_ms" >&2
  exit 2
fi

FAM="$1"
shift

CONFIG="${CONFIG:-configs/experiment_fashion.yaml}"
export GENPETS_STOP_FILE="${GENPETS_STOP_FILE:-$ROOT/runs/fashion_mnist/STOP}"

EXTRA=()
if [[ -n "${BLOCKS:-}" ]]; then
  EXTRA+=(--blocks "$BLOCKS")
fi

echo "==> main family=${FAM} config=${CONFIG} $*"
# Bash 3.2 + set -u: "${EXTRA[@]}" falha se o array estiver vazio
cmd=("$PY" scripts/07_main_round.py --config "$CONFIG" --families "$FAM")
if ((${#EXTRA[@]})); then
  cmd+=("${EXTRA[@]}")
fi
cmd+=("$@")
exec "${cmd[@]}"
