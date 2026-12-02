#!/usr/bin/env bash
# Executa o pipeline experimental (passos 2–9): segmentação 128 -> Friedman.
# Requisitos: .venv pronto (./setup_env.sh) e runs legado já movidos/renomeados.
#
# Retomar a partir de um passo:
#   START_AT=5 ./run_pipeline.sh          # piloto (também: pilot|4)
#   START_AT=7 ./run_pipeline.sh          # main
# Valores: 2|segment  3|classifier  5|pilot|4  6|freeze  7|main  8|eval  9|friedman
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python3"
if [[ ! -x "$PY" ]]; then
  echo "Erro: falta .venv. Execute antes: ./setup_env.sh" >&2
  exit 1
fi

RESOLUTION="${RESOLUTION:-128}"
EPOCHS="${EPOCHS:-100}"
BLOCKS="${BLOCKS:-5}"
MIN_AREA="${MIN_AREA:-0.02}"
DATASET="data/segmentado_${RESOLUTION}_v1"
FAMILIES="${FAMILIES:-cgan,ae,vae,ddpm,flow}"
START_AT_RAW="${START_AT:-2}"
export GENPETS_STOP_FILE="${GENPETS_STOP_FILE:-$ROOT/runs/STOP}"

request_stop_sentinel() {
  mkdir -p "$(dirname "$GENPETS_STOP_FILE")"
  if [[ ! -f "$GENPETS_STOP_FILE" ]]; then
    printf '%s\n' '{"reason":"signal","requested_at":"'"$(date -u +%Y-%m-%dT%H:%M:%SZ)"'"}' >"$GENPETS_STOP_FILE"
  fi
  echo "" >&2
  echo "==> Parada solicitada: $GENPETS_STOP_FILE" >&2
}

trap 'request_stop_sentinel' INT TERM

run_py() {
  set +e
  "$PY" "$@"
  local rc=$?
  set -e
  if [[ "$rc" -eq 2 ]]; then
    echo "==> Pipeline interrompido (STOP): $GENPETS_STOP_FILE" >&2
    exit 2
  fi
  if [[ "$rc" -ne 0 ]]; then
    exit "$rc"
  fi
}

normalize_start() {
  local v
  v="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    2|segment|seg) echo 2 ;;
    3|classifier|clf) echo 3 ;;
    4|5|pilot) echo 5 ;;
    6|freeze) echo 6 ;;
    7|main) echo 7 ;;
    8|eval) echo 8 ;;
    9|friedman|stats) echo 9 ;;
    *)
      echo "START_AT invalido: $1 (use 2|3|5|6|7|8|9 ou segment|classifier|pilot|freeze|main|eval|friedman)" >&2
      exit 1
      ;;
  esac
}

START_AT="$(normalize_start "$START_AT_RAW")"

should_run() {
  local step="$1"
  [[ "$START_AT" -le "$step" ]]
}

echo "==> Device: $($PY -c 'from genpets.common.device import resolve_device; print(resolve_device())')"
echo "==> Protocolo: resolution=${RESOLUTION} epochs=${EPOCHS} blocks=${BLOCKS} families=${FAMILIES}"
echo "==> START_AT=${START_AT} (pedido: ${START_AT_RAW})"
echo "==> STOP file: ${GENPETS_STOP_FILE}"

if should_run 2; then
  echo ""
  echo "=== [2] Segmentacao ${RESOLUTION}px -> ${DATASET} ==="
  run_py scripts/02_segment.py \
    --trimap-fallback \
    --min-area "$MIN_AREA" \
    --resolution "$RESOLUTION"
else
  echo ""
  echo "=== [2] Segmentacao — omitido (START_AT=${START_AT}) ==="
fi

if should_run 3; then
  echo ""
  echo "=== [3] Preparar classificador (val) ==="
  run_py scripts/03_prepare_classifier.py --dataset "$DATASET"
else
  echo ""
  echo "=== [3] Classificador — omitido (START_AT=${START_AT}) ==="
fi

if should_run 5; then
  echo ""
  echo "=== [5] Piloto (${EPOCHS} epocas, ${RESOLUTION}px) ==="
  run_py scripts/05_pilot.py --epochs "$EPOCHS" --resolution "$RESOLUTION" --families "$FAMILIES"
else
  echo ""
  echo "=== [5] Piloto — omitido (START_AT=${START_AT}) ==="
fi

if should_run 6; then
  echo ""
  echo "=== [6] Congelar protocolo (experiment.yaml) ==="
  run_py scripts/06_freeze_protocol.py \
    --blocks "$BLOCKS" \
    --epochs "$EPOCHS" \
    --resolution "$RESOLUTION" \
    --families "$FAMILIES"
else
  echo ""
  echo "=== [6] Freeze — omitido (START_AT=${START_AT}) ==="
fi

if should_run 7; then
  echo ""
  echo "=== [7] Rodada principal (${BLOCKS} blocos) ==="
  run_py scripts/07_main_round.py
else
  echo ""
  echo "=== [7] Main — omitido (START_AT=${START_AT}) ==="
fi

if should_run 8; then
  echo ""
  echo "=== [8] Avaliacao final (teste) ==="
  run_py scripts/08_eval_final.py
else
  echo ""
  echo "=== [8] Eval — omitido (START_AT=${START_AT}) ==="
fi

if should_run 9; then
  echo ""
  echo "=== [9] Friedman + Nemenyi ==="
  run_py scripts/09_friedman.py
else
  echo ""
  echo "=== [9] Friedman — omitido (START_AT=${START_AT}) ==="
fi

echo ""
echo "Pipeline concluido (desde START_AT=${START_AT})."
echo "  dataset:  ${DATASET}"
echo "  protocolo: configs/experiment.yaml"
echo "  piloto:    runs/pilot/"
echo "  main:      runs/main/"
echo "  eval:      runs/eval_final/"
echo "  stats:     runs/stats/"
