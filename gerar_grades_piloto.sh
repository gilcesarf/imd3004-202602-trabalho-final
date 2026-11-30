#!/usr/bin/env bash
# Gera grades + metricas dos checkpoints do piloto Fashion.
# Uso:
#   ./gen_pilot_grids.sh              # familias com best.pt
#   ./gen_pilot_grids.sh ae cgan ddpm # subset
#   FAMILIES=ae,vae ./gen_pilot_grids.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python3"
DATASET="${DATASET:-data/fashion_mnist_v1}"
SPLIT="${SPLIT:-val}"
N_PER="${N_PER_BREED:-4}"
OUT_ROOT="${OUT_ROOT:-runs/fashion_mnist/pilot_eval}"
PILOT="${PILOT_DIR:-runs/fashion_mnist/pilot}"

if [[ $# -gt 0 ]]; then
  FAMILIES=("$@")
elif [[ -n "${FAMILIES:-}" ]]; then
  IFS=',' read -r -a FAMILIES <<< "$FAMILIES"
else
  FAMILIES=(cgan ae vae ddpm ddpm_unet flow flow_ms)
fi

for fam in "${FAMILIES[@]}"; do
  ckpt="${PILOT}/${fam}/best.pt"
  if [[ ! -f "$ckpt" ]]; then
    ckpt="${PILOT}/${fam}/last.pt"
  fi
  if [[ ! -f "$ckpt" ]]; then
    echo "==> skip ${fam}: sem best.pt/last.pt (ainda treinando?)"
    continue
  fi
  out="${OUT_ROOT}/${fam}"
  echo "==> ${fam} ckpt=${ckpt} -> ${out}"
  "$PY" scripts/05_generate_eval.py \
    --family "$fam" \
    --ckpt "$ckpt" \
    --dataset "$DATASET" \
    --resolution 32 \
    --split-ref "$SPLIT" \
    --n-per-breed "$N_PER" \
    --out "$out"
done

echo "Pronto. Grades em ${OUT_ROOT}/<familia>/grid_*.png"