#!/usr/bin/env bash
# Pipeline Fashion-MNIST (passos prepare -> Friedman).
# Não altera o pipeline de pets (run_pipeline.sh).
#
# Retomar:
#   START_AT=5 ./run_pipeline_fashion.sh
# Valores: 2|prepare  3|classifier  5|pilot  6|freeze  7|main  8|eval  9|friedman
#
# Parada controlada (não mata no meio da época):
#   .venv/bin/python3 scripts/request_stop.py --path runs/fashion_mnist/STOP
#   # ou: touch runs/fashion_mnist/STOP
#   # Ctrl+C neste shell também cria a sentinela (o Python atual só obedece
#   # se já carregou stopctl; após retomar com código novo, respeita STOP).
# Limpar sentinela antes de retomar:
#   .venv/bin/python3 scripts/request_stop.py --path runs/fashion_mnist/STOP --clear
#   # ou piloto/main com --clear-stop
#
# Famílias (piloto):
#   FAMILIES=cgan,ae,vae ./run_pipeline_fashion.sh
# Variante DDPM U-Net (T=1000, não pisa runs/.../pilot/ddpm):
#   FAMILIES=ddpm_unet START_AT=5 EPOCHS=50 ./run_pipeline_fashion.sh
#   # ou: .venv/bin/python3 scripts/05_pilot.py --families ddpm_unet --epochs 50 --dataset data/fashion_mnist_v1
# Variante Flow multi-scale (não pisa pilot/flow):
#   .venv/bin/python3 scripts/05_pilot.py --families flow_ms --epochs 50 --dataset data/fashion_mnist_v1
# Ablação máscaras (mesmo modelo; run dir separado; validar antes):
#   .venv/bin/python3 scripts/validate_flow_ms_masks.py
#   .venv/bin/python3 scripts/05_pilot.py --families flow_ms_masks --epochs 5 --dataset data/fashion_mnist_v1 --clear-stop
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python3"
if [[ ! -x "$PY" ]]; then
  echo "Erro: falta .venv. Execute antes: ./setup_env.sh" >&2
  exit 1
fi

RESOLUTION="${RESOLUTION:-32}"
EPOCHS="${EPOCHS:-100}"
BLOCKS="${BLOCKS:-5}"
DATASET="${DATASET:-data/fashion_mnist_v1}"
CLF_EPOCHS="${CLF_EPOCHS:-10}"
FAMILIES="${FAMILIES:-ae,vae,cgan,ddpm_unet,flow_ms}"
START_AT_RAW="${START_AT:-2}"
export GENPETS_STOP_FILE="${GENPETS_STOP_FILE:-$ROOT/runs/fashion_mnist/STOP}"

request_stop_sentinel() {
  mkdir -p "$(dirname "$GENPETS_STOP_FILE")"
  # Não sobrescreve razão se já existir
  if [[ ! -f "$GENPETS_STOP_FILE" ]]; then
    printf '%s\n' '{"reason":"signal","requested_at":"'"$(date -u +%Y-%m-%dT%H:%M:%SZ)"'"}' >"$GENPETS_STOP_FILE"
  fi
  echo "" >&2
  echo "==> Parada solicitada via sentinela: $GENPETS_STOP_FILE" >&2
  echo "    O treino salva a época atual e encerra (código novo). Retome com START_AT e --clear-stop." >&2
}

trap 'request_stop_sentinel' INT TERM

normalize_start() {
  local v
  v="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    2|prepare|prep|segment) echo 2 ;;
    3|classifier|clf) echo 3 ;;
    4|5|pilot) echo 5 ;;
    6|freeze) echo 6 ;;
    7|main) echo 7 ;;
    8|eval) echo 8 ;;
    9|friedman|stats) echo 9 ;;
    *)
      echo "START_AT invalido: $1" >&2
      exit 1
      ;;
  esac
}

START_AT="$(normalize_start "$START_AT_RAW")"

should_run() {
  local step="$1"
  [[ "$START_AT" -le "$step" ]]
}

guard_not_stopped() {
  local step_name="$1"
  if [[ -f "$GENPETS_STOP_FILE" ]] || [[ -f "$ROOT/runs/STOP" ]]; then
    echo "==> STOP ativo antes de [${step_name}]. Pipeline Fashion nao avanca." >&2
    echo "    Limpe com: .venv/bin/python3 scripts/request_stop.py --clear" >&2
    exit 2
  fi
}

run_py() {
  # Propaga exit 2 (STOP) sem continuar o pipeline
  set +e
  "$PY" "$@"
  local rc=$?
  set -e
  if [[ "$rc" -eq 2 ]]; then
    echo "==> Pipeline Fashion interrompido (STOP). Sentinela: $GENPETS_STOP_FILE" >&2
    exit 2
  fi
  if [[ "$rc" -ne 0 ]]; then
    exit "$rc"
  fi
}

echo "==> Device: $($PY -c 'from genpets.common.device import resolve_device; print(resolve_device())')"
echo "==> Fashion: resolution=${RESOLUTION} epochs=${EPOCHS} blocks=${BLOCKS} families=${FAMILIES}"
echo "==> START_AT=${START_AT} dataset=${DATASET}"
echo "==> STOP file: ${GENPETS_STOP_FILE}"

if should_run 2; then
  echo ""
  echo "=== [2] Preparar Fashion-MNIST -> ${DATASET} ==="
  run_py scripts/02b_prepare_fashion.py --out "$DATASET"
else
  echo ""
  echo "=== [2] Prepare — omitido (START_AT=${START_AT}) ==="
fi

if should_run 3; then
  echo ""
  echo "=== [3] Classificador Fashion (val) ==="
  run_py scripts/03c_train_fashion_classifier.py --dataset "$DATASET" --epochs "$CLF_EPOCHS"
else
  echo ""
  echo "=== [3] Classificador — omitido (START_AT=${START_AT}) ==="
fi

if should_run 5; then
  echo ""
  echo "=== [5] Piloto Fashion (${EPOCHS} epocas, ${RESOLUTION}px) ==="
  run_py scripts/05_pilot.py \
    --epochs "$EPOCHS" \
    --resolution "$RESOLUTION" \
    --dataset "$DATASET" \
    --families "$FAMILIES"
else
  echo ""
  echo "=== [5] Piloto — omitido (START_AT=${START_AT}) ==="
fi

if should_run 6; then
  guard_not_stopped "6 freeze"
  echo ""
  echo "=== [6] Congelar protocolo Fashion ==="
  run_py scripts/06_freeze_protocol.py \
    --dataset "$DATASET" \
    --blocks "$BLOCKS" \
    --epochs "$EPOCHS" \
    --resolution "$RESOLUTION" \
    --families "$FAMILIES" \
    --out configs/experiment_fashion.yaml
else
  echo ""
  echo "=== [6] Freeze — omitido (START_AT=${START_AT}) ==="
fi

if should_run 7; then
  guard_not_stopped "7 main"
  echo ""
  echo "=== [7] Rodada principal Fashion (${BLOCKS} blocos) ==="
  run_py scripts/07_main_round.py --config configs/experiment_fashion.yaml
else
  echo ""
  echo "=== [7] Main — omitido (START_AT=${START_AT}) ==="
fi

if should_run 8; then
  guard_not_stopped "8 eval"
  echo ""
  echo "=== [8] Avaliacao final Fashion (teste) ==="
  run_py scripts/08_eval_final.py --config configs/experiment_fashion.yaml
else
  echo ""
  echo "=== [8] Eval — omitido (START_AT=${START_AT}) ==="
fi

if should_run 9; then
  guard_not_stopped "9 friedman"
  echo ""
  echo "=== [9] Friedman + Nemenyi (Fashion) ==="
  run_py scripts/09_friedman.py \
    --metrics-csv runs/fashion_mnist/eval_final/metrics_by_block_model.csv \
    --value-col frechet_fashion_clf \
    --out runs/fashion_mnist/stats
else
  echo ""
  echo "=== [9] Friedman — omitido (START_AT=${START_AT}) ==="
fi

echo ""
echo "Pipeline Fashion concluido (desde START_AT=${START_AT})."
echo "  dataset:   ${DATASET}"
echo "  protocolo: configs/experiment_fashion.yaml"
echo "  piloto:    runs/fashion_mnist/pilot/"
echo "  main:      runs/fashion_mnist/main/"
echo "  eval:      runs/fashion_mnist/eval_final/"
echo "  stats:     runs/fashion_mnist/stats/"
