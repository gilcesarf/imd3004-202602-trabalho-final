# IMD3004 — Trabalho final (geração condicional de pets)

Pipeline em Python 3 (sem Jupyter) para gerar imagens de cães/gatos condicionadas por raça, com fundo branco, e comparar famílias generativas. Inclui Fashion-MNIST como **segundo dataset** (pipeline separado).

**Python validado:** 3.12.x (suportado: 3.11–3.13).

## Configuração

```bash
./setup_env.sh
.venv/bin/python3 -c "import genpets; print(genpets.__version__)"
```

`setup_env.sh` cria `.venv/`, instala `requirements.txt` e o pacote local com `pip install -e .` (não é necessário `PYTHONPATH`).

## Dados (pets)

- Originais em `data/` (**somente leitura**).
- Auditoria: `data/audit_v1/`
- Dataset segmentado: `data/segmentado_128_v1/` (protocolo atual; o legado `segmentado_64_v1/` pode existir)
- Dispositivo padrão: **MPS** (fallback CUDA/CPU) via `genpets.common.device.resolve_device`
- Protocolo: 128 px, 100 épocas, 5 blocos — ver `configs/experiment.yaml`

## Comandos típicos (pets)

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
- Bruto: `data/fashion_mnist_raw/` (oficial torchvision, somente leitura após o download)
- Preparado: `data/fashion_mnist_v1/` (pad 28→32, RGB por replicação, val estratificada; **sem** segmentação)
- Runs: `runs/fashion_mnist/...` (não mistura artefatos de pets)
- Protocolo: `configs/experiment_fashion.yaml`
- Classificador: `assets/weights/fashion_classifier_frozen.pt`
- Métricas: `frechet_fashion_clf`, `precision_fashion_clf`, `recall_fashion_clf`, …

**Estudo definitivo:** executar o pipeline completo localmente:

```bash
./run_pipeline_fashion.sh
```

### Curvas de entrenamiento por familia y bloque

El gráfico usa `history.csv` y `summary.json` de `runs/fashion_mnist/main/block_XX/<familia>/`. El panel derecho es el Fréchet de validación de las épocas candidatas. La línea roja marca la época del checkpoint elegido.

El título incluye familia, bloque y el puesto del bloque en esa familia. El puesto usa Fréchet: menor es mejor.

- `teste` (por defecto): Fréchet de test del checkpoint en `runs/fashion_mnist/eval_final/`.
- `treino`: Fréchet de validación del checkpoint, `best_metric` de `summary.json`. Los runs no calcularon Fréchet sobre el split de train.

```bash
./plot_curva_familia.sh ae 2
./plot_curva_familia.sh flow_ms 2 teste
./plot_curva_familia.sh vae 3 treino
.venv/bin/python3 scripts/plot_curva_familia.py --family ddpm_unet --block 1 --split teste
```

Salida por defecto:

- teste: `relatorio_figuras_v2/curvas_<familia>_bloco<N>.png`
- treino: `relatorio_figuras_v2/curvas_<familia>_bloco<N>_treino.png`

### Parada controlada (treino)

Após salvar `last.pt`, o loop encerra se existir a sentinela (não mata no meio da época).

```bash
# pedir parada (Fashion)
.venv/bin/python3 scripts/request_stop.py --path runs/fashion_mnist/STOP

# limpar e retomar
.venv/bin/python3 scripts/request_stop.py --path runs/fashion_mnist/STOP --clear
EPOCHS=50 START_AT=5 ./run_pipeline_fashion.sh
# opcional: FAMILIES=cgan,ae,vae START_AT=5 ./run_pipeline_fashion.sh
```

Obs.: o processo **já em execução** só obedece depois de carregar o código novo (retoma). Ctrl+C no `run_pipeline_*.sh` também cria a sentinela.

Comandos unitários (exemplo / smoke):

```bash
.venv/bin/python3 scripts/02b_prepare_fashion.py
.venv/bin/python3 scripts/03c_train_fashion_classifier.py --epochs 2
.venv/bin/python3 scripts/04_train.py --family ae --dataset data/fashion_mnist_v1 --resolution 32 --epochs 2 --seed 0
.venv/bin/python3 scripts/04b_test_resume.py --family ae --dataset data/fashion_mnist_v1 --epochs 2
.venv/bin/python3 scripts/05_generate_eval.py --family ae --ckpt runs/fashion_mnist/train/ae/seed0/best.pt --dataset data/fashion_mnist_v1 --resolution 32 --n-per-breed 4
```

## Documentação

- `RESULTADOS_FASHION.md` — protocolo Fashion, hipótese, piloto v2 e link das grades
- `runs/fashion_mnist/pilot_v2_eval/index.html` — grades + métricas do piloto v2
- `docs/REFERENCIAS.md` — origem do código adaptado
- `docs/ASSETS.md` — trimaps/pesos e integridade
- `configs/experiment.yaml` — protocolo pets congelado
- `configs/experiment_fashion.yaml` — protocolo Fashion
- `Plano-Trabalho-Final-IMD3004-202602.md` — plano pedagógico
- `RESULTADOS.md` — resultados do eixo pets

## Nota sobre Fréchet / FID

- **Pets:** Inception-v3 (classificação torchvision) → **variante interna** de Fréchet (não é FID canônico).
- **Fashion:** features do `FashionCNN` congelado → `frechet_fashion_clf` / PRDC `*_fashion_clf`.
