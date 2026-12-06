# Resultados Fashion-MNIST — IMD3004 (trabalho final)

Documento para revisão rápida do eixo **Fashion** (protocolo, hipótese, piloto v2 e próximos passos).  
Eixo pets (128×128) permanece em [`RESULTADOS.md`](RESULTADOS.md).

## Curvas de entrenamiento

```bash
./plot_curva_familia.sh <familia> <bloque> [teste|treino]
```

Por defecto el puesto del título usa el Fréchet de test. `treino` usa el Fréchet de validación del checkpoint elegido. Menor Fréchet es mejor. Detalle en [`README.md`](README.md).

## Como abrir as grades do piloto

**Página principal (resumo + grades por classe):**

- Local (zoom ao clicar): [`runs/fashion_mnist/pilot_v2_eval/index.html`](runs/fashion_mnist/pilot_v2_eval/index.html)
- GitHub (Markdown): [`runs/fashion_mnist/pilot_v2_eval/README.md`](runs/fashion_mnist/pilot_v2_eval/README.md)

No clone local:

```bash
open runs/fashion_mnist/pilot_v2_eval/index.html   # macOS
# ou abrir o arquivo no navegador a partir da pasta do repo
```

Cada grade: **1 real + até 4 geradas** por classe. Legenda no HTML/README explica Fréchet, `adh_acc`, precisão de variedades (P) e revocação de variedades (R).

---

## Pergunta experimental e hipótese

**Pergunta.** Sob o mesmo protocolo de dados e avaliação no Fashion-MNIST (32×32, 10 classes), como as famílias generativas condicionadas a classe diferem em fidelidade (Fréchet / precisão de variedades), cobertura (revocação de variedades), aderência à classe pedida e custo de treino/amostragem?

**Hipótese nula (rodada principal, após congelar).** Nos postos da métrica principal (`frechet_fashion_clf`, ↓) ao longo dos blocos, **não há diferença sistemática entre as famílias** (Friedman, α = 0,05). Se rejeitar H₀ → pós-teste de Nemenyi entre pares.

Métricas secundárias (descritivas no protocolo principal): `adh_acc` / F1 de aderência e **MPR** — precisão e revocação de variedades (*manifold precision and recall*; aula 06 / lab 4; k=5; Kynkäänniemi et al. 2019 via pacote `prdc`) nas mesmas features do FashionCNN.

Desenho estatístico alinhado a [`Plano-Trabalho-Final-IMD3004-202602.md`](Plano-Trabalho-Final-IMD3004-202602.md) §6.

---

## Protocolo Fashion

### Dados e preprocessamento

| Item | Valor |
|---|---|
| Dataset preparado | `data/fashion_mnist_v1/` |
| Resolução | 32×32 (pad 28→32) |
| Canais | cinza replicado → RGB |
| Normalização | \([-1, 1]\) |
| Segmentação | não (diferente do eixo pets) |
| Splits | train / val estratificada; **test reservado** à eval final |

Preparação: `scripts/02b_prepare_fashion.py`.

### Classificador e métricas generativas

| Item | Valor |
|---|---|
| Checkpoint | [`assets/weights/fashion_classifier_frozen.pt`](assets/weights/fashion_classifier_frozen.pt) |
| Features | `FashionCNN.forward_features` (`proj`, dim 128) |
| Fréchet ↓ | `frechet_fashion_clf` |
| Precisão de variedades ↑ (P) | MPR / fidelidade; `precision_fashion_clf`, `nearest_k=5` |
| Revocação de variedades ↑ (R) | MPR / cobertura; `recall_fashion_clf`, mesmo k e extrator |
| Aderência | classe pedida vs predita pelo FashionCNN nas fakes |

### Famílias na comparação Fashion

`ae`, `vae`, `cgan`, `ddpm_unet`, `flow_ms`  
(EBM fora; `ddpm` legado / `flow` simples fora da matriz principal Fashion.)

### Protocolo da rodada principal (congelável)

Arquivo: [`configs/experiment_fashion.yaml`](configs/experiment_fashion.yaml)  
`protocol_id`: **`fashion_main_v1`**

| Parâmetro | Valor |
|---|---|
| Blocos | 5 |
| Device | MPS |
| Batch / lr | 32 / 2e-4 |
| N_f (épocas) | ae 35 · vae 50 · cgan 40 · ddpm_unet 20 · flow_ms 10 |
| Seleção de checkpoint | menor `frechet_fashion_clf` em val; tie-break `adh` F1 macro, depois época mais antiga |
| Eval final | split **test**, `n_per_breed_eval=20` |
| Orquestração | `./run_pipeline_fashion.sh` · por família: `./run_main_family.sh <fam> --block N` |

`gen_eval_per_family` (épocas 0-based com Frechet durante o treino) está no YAML.

---

## Piloto v2 (`fashion_pilot_v2`) — executado

Objetivo: validar correções (flow_ms, DDPM val, prior AE, cGAN projection), orçamentos e seleção por Frechet **antes** da matriz de 5 blocos.

| Item | Valor |
|---|---|
| Protocolo | `fashion_pilot_v2` |
| Device | MPS |
| Seleção | Frechet FashionCNN em **val** |
| Checkpoints versionados | `runs/fashion_mnist/pilot_v2/<fam>/best.pt` |
| Históricos / curvas | `history.csv`, `curves.png`, `frechet_curve.png` |
| Eval pós-treino | `scripts/05_generate_eval.py` → `pilot_v2_eval/` |

### Orçamento do piloto (por família)

| Família | Épocas | Seed | Tempo ≈ | best_epoch (treino) | best Frechet (treino) |
|---|---:|---:|---:|---:|---:|
| ae | 30 | 2026006078 | 71 min | 5 | 13.00 |
| vae | 30 | 2026006079 | 52 min | 29 | 24.15 |
| cgan | 20 | 2026006080 | 42 min | 19 | 15.42 |
| ddpm_unet | 10 | 2026006081 | 44 min | 9 | 7.89 |
| flow_ms | 15 | 2026006082 | 142 min | 14 | 43.46 |

### Eval no split **val** (40 fakes = 4/classe)

Números de [`pilot_v2_eval/*/metrics.json`](runs/fashion_mnist/pilot_v2_eval/) (mesma fonte do HTML):

| Família | Fréchet ↓ | adh_acc | Precisão de variedades (P) | Revocação de variedades (R) |
|---|---:|---:|---:|---:|
| **ddpm_unet** | **9.34** | 0.825 | 0.950 | **0.998** |
| ae | 12.51 | 0.875 | **0.975** | 0.960 |
| cgan | 15.42 | **1.000** | 0.900 | 0.854 |
| vae | 20.59 | 0.825 | 0.900 | 0.917 |
| flow_ms | 48.66 | 0.575 | 0.925 | 0.718 |

Ordem aproximada (só Frechet): **ddpm_unet ≺ ae ≺ cgan ≺ vae ≪ flow_ms**.

Leitura rápida para o revisor:

- **ddpm_unet** — melhor Frechet e revocação de variedades quase saturada neste eval pequeno.
- **ae** — forte precisão de variedades / adh; best cedo (época 5) no piloto.
- **cgan** — aderência perfeita neste n; revocação de variedades menor (possível baixa diversidade / modo).
- **flow_ms** — ainda o pior Frechet/adh após correções de máscara; amostragem cara.
- Eval com **n_fake=40** vs **6000** reais de val: Fréchet e MPR são **comparativos internos**, não estimativas estáveis para paper.

**Artefato visual:** [`runs/fashion_mnist/pilot_v2_eval/index.html`](runs/fashion_mnist/pilot_v2_eval/index.html)

---

## O que já está no repositório (reuso sem retreino)

- FashionCNN congelado + SHA256 em `docs/ASSETS.md`
- `best.pt` das 5 famílias do piloto v2
- Curvas PNG + históricos leves em `pilot_v2/`
- Grades, `metrics.json` e HTML em `pilot_v2_eval/`
- Código/scripts/config Fashion (`src/`, `scripts/05_pilot.py`, `07_main_round.py`, `run_main_family.sh`, …)

Dataset: regenerar com `02b_prepare_fashion.py` (não versionado).

---

## Status e próximos passos

| Etapa | Status |
|---|---|
| Preparação Fashion + classificador | feito |
| Piloto v2 + eval/HTML | **feito** (este doc) |
| Freeze `fashion_main_v1` | YAML pronto; confirmar N_f após piloto |
| Main 5 blocos | a executar (`run_main_family.sh` / pipeline) |
| Eval final (test) + Friedman/Nemenyi | pendente |

---

## Referências úteis

| Recurso | Caminho |
|---|---|
| Protocolo main | [`configs/experiment_fashion.yaml`](configs/experiment_fashion.yaml) |
| Plano / H₀ | [`Plano-Trabalho-Final-IMD3004-202602.md`](Plano-Trabalho-Final-IMD3004-202602.md) |
| Origem do código | [`docs/REFERENCIAS.md`](docs/REFERENCIAS.md) |
| Resultados pets | [`RESULTADOS.md`](RESULTADOS.md) |
| Grades piloto v2 (local) | [`runs/fashion_mnist/pilot_v2_eval/index.html`](runs/fashion_mnist/pilot_v2_eval/index.html) |
| Grades piloto v2 (GitHub) | [`runs/fashion_mnist/pilot_v2_eval/README.md`](runs/fashion_mnist/pilot_v2_eval/README.md) |
