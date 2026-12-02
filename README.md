# IMD3004 — Trabajo final (generacion condicional de pets)

Pipeline en Python 3 (sin Jupyter) para generar imagenes de perros/gatos condicionadas por raza, con fondo blanco, y comparar familias generativas. Incluye Fashion-MNIST como **segundo dataset** (pipeline aparte).

**Python validado:** 3.12.x (soportado: 3.11–3.13).

## Setup

```bash
./setup_env.sh
.venv/bin/python3 -c "import genpets; print(genpets.__version__)"
```

`setup_env.sh` crea `.venv/`, instala `requirements.txt` y el paquete local con `pip install -e .` (no hace falta `PYTHONPATH`).

## Datos (pets)

- Originales en `data/` (**solo lectura**).
- Auditoria: `data/audit_v1/`
- Dataset segmentado: `data/segmentado_128_v1/` (protocolo atual; legado `segmentado_64_v1/` pode existir)
- Device default: **MPS** (fallback CUDA/CPU) via `genpets.common.device.resolve_device`
- Protocolo: 128 px, 100 épocas, 5 blocos — ver `configs/experiment.yaml`

## Comandos tipicos (pets)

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
./run_pipeline.sh
```

## Fashion-MNIST (segundo dataset)

- Resumo para revisão: [`RESULTADOS_FASHION.md`](RESULTADOS_FASHION.md)
- Grades do piloto v2: [`index.html`](runs/fashion_mnist/pilot_v2_eval/index.html) (local) · [`README.md`](runs/fashion_mnist/pilot_v2_eval/README.md) (GitHub)
- Raw: `data/fashion_mnist_raw/` (oficial torchvision, solo lectura tras download)
- Preparado: `data/fashion_mnist_v1/` (pad 28→32, RGB por replicacion, val estratificada; **sin** segmentacion)
- Runs: `runs/fashion_mnist/...` (no mezcla artefactos de pets)
- Protocolo: `configs/experiment_fashion.yaml`
- Clasificador: `assets/weights/fashion_classifier_frozen.pt`
- Metricas: `frechet_fashion_clf`, `precision_fashion_clf`, `recall_fashion_clf`, …

**Estudio definitivo:** ejecutar el pipeline completo localmente:

```bash
./run_pipeline_fashion.sh
```

### Parada controlada (treino)

Apos salvar `last.pt`, o loop encerra se existir a sentinela (nao mata no meio da epoca).

```bash
# pedir parada (Fashion)
.venv/bin/python3 scripts/request_stop.py --path runs/fashion_mnist/STOP

# limpar e retomar
.venv/bin/python3 scripts/request_stop.py --path runs/fashion_mnist/STOP --clear
EPOCHS=50 START_AT=5 ./run_pipeline_fashion.sh
# opcional: FAMILIES=cgan,ae,vae START_AT=5 ./run_pipeline_fashion.sh
```

Obs.: o processo **ja em execucao** so obedece depois de carregar o codigo novo (retoma). Ctrl+C no `run_pipeline_*.sh` tambem cria a sentinela.

Comandos unitarios (ejemplo / smoke):

```bash
.venv/bin/python3 scripts/02b_prepare_fashion.py
.venv/bin/python3 scripts/03c_train_fashion_classifier.py --epochs 2
.venv/bin/python3 scripts/04_train.py --family ae --dataset data/fashion_mnist_v1 --resolution 32 --epochs 2 --seed 0
.venv/bin/python3 scripts/04b_test_resume.py --family ae --dataset data/fashion_mnist_v1 --epochs 2
.venv/bin/python3 scripts/05_generate_eval.py --family ae --ckpt runs/fashion_mnist/train/ae/seed0/best.pt --dataset data/fashion_mnist_v1 --resolution 32 --n-per-breed 4
```

## Documentacion

- `RESULTADOS_FASHION.md` — protocolo Fashion, hipótese, piloto v2 e link das grades
- `runs/fashion_mnist/pilot_v2_eval/index.html` — grades + métricas do piloto v2
- `docs/REFERENCIAS.md` — origen del codigo adaptado
- `docs/ASSETS.md` — trimaps/pesos e integridad
- `configs/experiment.yaml` — protocolo pets congelado
- `configs/experiment_fashion.yaml` — protocolo Fashion
- `Plano-Trabalho-Final-IMD3004-202602.md` — plan pedagogico
- `RESULTADOS.md` — resultados do eixo pets

## Nota sobre Frechet / FID

- **Pets:** Inception-v3 (clasificacion torchvision) → **variante interna** de Frechet (no FID canonico).
- **Fashion:** features del `FashionCNN` congelado → `frechet_fashion_clf` / PRDC `*_fashion_clf`.
