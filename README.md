# IMD3004 — Trabajo final (generacion condicional de pets)

Pipeline en Python 3 (sin Jupyter) para generar imagenes de perros/gatos condicionadas por raza, con fondo blanco, y comparar familias generativas.

**Python validado:** 3.12.x (soportado: 3.11–3.13).

## Setup

```bash
./setup_env.sh
.venv/bin/python3 -c "import genpets; print(genpets.__version__)"
```

`setup_env.sh` crea `.venv/`, instala `requirements.txt` y el paquete local con `pip install -e .` (no hace falta `PYTHONPATH`).

## Datos

- Originales en `data/` (**solo lectura**).
- Auditoria: `data/audit_v1/`
- Dataset segmentado: `data/segmentado_128_v1/` (protocolo atual; legado `segmentado_64_v1/` pode existir)
- Device default: **MPS** (fallback CUDA/CPU) via `genpets.common.device.resolve_device`
- Protocolo: 128 px, 100 épocas, 5 blocos — ver `configs/experiment.yaml`

## Comandos tipicos

```bash
.venv/bin/python3 scripts/01_audit.py
.venv/bin/python3 scripts/02_segment.py --trimap-fallback --min-area 0.02 --resolution 128
.venv/bin/python3 scripts/03_prepare_classifier.py --dataset data/segmentado_128_v1
.venv/bin/python3 scripts/04_train.py --family ae --epochs 100 --resolution 128 --seed 0
.venv/bin/python3 scripts/04b_test_resume.py --family ae --epochs 3
.venv/bin/python3 scripts/05_pilot.py --epochs 100 --resolution 128
.venv/bin/python3 scripts/06_freeze_protocol.py --blocks 5 --epochs 100 --resolution 128
.venv/bin/python3 scripts/07_main_round.py
.venv/bin/python3 scripts/08_eval_final.py
.venv/bin/python3 scripts/09_friedman.py
.venv/bin/python3 scripts/plot_curves.py --history runs/pilot/ae/history.csv --out runs/pilot/ae/curves.png
.venv/bin/python3 scripts/00_smoke_checkout.py
```

## Documentacion

- `docs/REFERENCIAS.md` — origen del codigo adaptado
- `docs/ASSETS.md` — trimaps/pesos e integridad
- `configs/experiment.yaml` — protocolo congelado (tras piloto)
- `Plano-Trabalho-Final-IMD3004-202602.md` — plan pedagogico

## Nota sobre Frechet / FID

La rutina principal usa Inception-v3 con pesos de **clasificacion** de torchvision. Se reporta como **variante interna de la distancia de Frechet**, no como FID canonico de literatura.
