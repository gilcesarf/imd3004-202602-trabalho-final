# Resultados — IMD3004 trabalho final (128×128)

> Eixo **Fashion-MNIST** (piloto v2, protocolo e grades): [`RESULTADOS_FASHION.md`](RESULTADOS_FASHION.md) · HTML: [`runs/fashion_mnist/pilot_v2_eval/index.html`](runs/fashion_mnist/pilot_v2_eval/index.html).

Geração condicional de cães/gatos por raça (fundo branco). Protocolo congelado em [`configs/experiment.yaml`](configs/experiment.yaml): **128 px**, **100 épocas**, **5 blocos**, device **MPS**.

## Resumo

| Item | Valor |
|---|---|
| Dataset | [`data/segmentado_128_v1/`](data/segmentado_128_v1/) — 128×128, 1997/2000 elegíveis |
| Famílias | cGAN, AE+prior, VAE, DDPM, RealNVP (**EBM fora**) |
| Device | MPS · batch 32 · lr 2e-4 · 20 gerados/raça na eval |
| Matriz principal | 5 blocos × 5 famílias · **25/25 OK** (sem falhas) |
| Métrica principal | Variante interna de Fréchet (Inception-v3 torchvision) |
| Melhor posto médio (↓ Fréchet) | **AE** (rank 1,0 em todos os blocos) |
| Ordem dos postos | AE ≺ cGAN ≺ VAE ≺ DDPM ≺ Flow |
| Friedman | χ² = 20,0 · p ≈ 4,99×10⁻⁴ · **rejeita H₀** (α=0,05) |
| Nemenyi (CD≈2,73) | AE ≠ DDPM, AE ≠ Flow; cGAN ≠ Flow |

A variante Fréchet deve ser lida junto com aderência, precisão e revocação. Com ~300 reais de teste e 20 sintéticos/raça, a aderência permanece baixa (~chance em 10 classes).

## Dados

- Auditoria: [`data/audit_v1/report.md`](data/audit_v1/report.md) · [`manifest.csv`](data/audit_v1/manifest.csv) · [`duplicate_hashes.csv`](data/audit_v1/duplicate_hashes.csv)
- Segmentação: [`data/segmentado_128_v1/config.yaml`](data/segmentado_128_v1/config.yaml) · [`quality_report.md`](data/segmentado_128_v1/quality_report.md) · [`quality_by_breed_split.csv`](data/segmentado_128_v1/quality_by_breed_split.csv)
- Limiar: `min_animal_area_fraction=0,02` · fallback trimap ativo · status: 1002 ok / 995 fallback / 3 excluídos

## Classificador de aderência

Pesos IMD1114 convertidos e reaproveitados (`reuse_weights`). Decisão pela **val**; teste só na etapa 8.

| Split | Acc raça | F1 macro | Acc espécie | Artefato |
|---|---:|---:|---:|---|
| Val (segmentado 128) | 0,820 | 0,821 | 0,997 | [`decision_val.json`](runs/classifier/decision_val.json) |
| Teste (segmentado 128) | 0,803 | 0,804 | 0,983 | [`classifier_test.json`](runs/eval_final/classifier_test.json) |

Checkpoint: [`assets/weights/classifier_frozen.pt`](assets/weights/classifier_frozen.pt)

## Pilotos (100 épocas, MPS)

| Família | Tempo (s) | best_metric (treino) | Curva |
|---|---:|---:|---|
| cGAN | 499 | 2,60 | ![cgan](runs/pilot/cgan/curves.png) |
| AE | 374 | 0,057 | ![ae](runs/pilot/ae/curves.png) |
| VAE | 321 | 0,172 | ![vae](runs/pilot/vae/curves.png) |
| DDPM | 630 | 0,303 | ![ddpm](runs/pilot/ddpm/curves.png) |
| Flow | 711 | −71663 (NLL) | ![flow](runs/pilot/flow/curves.png) |

Resumo: [`runs/pilot/pilot_summary.json`](runs/pilot/pilot_summary.json)

## Avaliação final (teste)

Tabela completa: [`runs/eval_final/metrics_by_block_model.csv`](runs/eval_final/metrics_by_block_model.csv) · síntese [`summary.json`](runs/eval_final/summary.json)

Referência real de teste: 300 elegíveis. Gerados: **20 por raça** (200 por modelo/bloco).

### Médias ± desvio (5 blocos)

| Modelo | Fréchet ↓ | Precisão | Revocação | Aderência (acc) | Aderência F1 |
|---|---:|---:|---:|---:|---:|
| **ae** | **257,1 ± 2,4** | **0,457** | 0,003 | 0,112 | 0,079 |
| cgan | 292,7 ± 9,3 | 0,238 | 0,000 | 0,076 | 0,041 |
| vae | 331,7 ± 4,8 | 0,018 | 0,000 | 0,100 | 0,018 |
| ddpm | 391,4 ± 7,0 | 0,000 | 0,000 | 0,110 | 0,062 |
| flow | 430,9 ± 7,9 | 0,000 | 0,000 | 0,100 | 0,018 |

### Por bloco

| Bloco | Modelo | Fréchet ↓ | Precisão | Revocação | Aderência (acc) |
|---:|---|---:|---:|---:|---:|
| 0 | **ae** | **254,6** | 0,470 | 0,003 | 0,135 |
| 0 | cgan | 292,4 | 0,285 | 0,000 | 0,130 |
| 0 | vae | 328,6 | 0,025 | 0,000 | 0,100 |
| 0 | ddpm | 395,9 | 0,000 | 0,000 | 0,095 |
| 0 | flow | 422,4 | 0,000 | 0,000 | 0,100 |
| 1 | **ae** | **260,8** | 0,400 | 0,000 | 0,090 |
| 1 | cgan | 295,5 | 0,185 | 0,000 | 0,020 |
| 1 | vae | 336,3 | 0,010 | 0,000 | 0,100 |
| 1 | ddpm | 388,7 | 0,000 | 0,000 | 0,115 |
| 1 | flow | 431,7 | 0,000 | 0,000 | 0,100 |
| 2 | **ae** | **255,4** | 0,455 | 0,003 | 0,105 |
| 2 | cgan | 277,7 | 0,265 | 0,000 | 0,110 |
| 2 | vae | 328,0 | 0,035 | 0,000 | 0,100 |
| 2 | ddpm | 386,1 | 0,000 | 0,000 | 0,105 |
| 2 | flow | 442,0 | 0,000 | 0,000 | 0,100 |
| 3 | **ae** | **258,0** | 0,430 | 0,003 | 0,125 |
| 3 | cgan | 294,3 | 0,280 | 0,000 | 0,060 |
| 3 | vae | 328,0 | 0,020 | 0,000 | 0,100 |
| 3 | ddpm | 401,3 | 0,000 | 0,000 | 0,125 |
| 3 | flow | 424,3 | 0,000 | 0,000 | 0,100 |
| 4 | **ae** | **256,8** | 0,530 | 0,003 | 0,105 |
| 4 | cgan | 303,3 | 0,175 | 0,000 | 0,060 |
| 4 | vae | 337,4 | 0,000 | 0,000 | 0,100 |
| 4 | ddpm | 385,2 | 0,000 | 0,000 | 0,110 |
| 4 | flow | 434,1 | 0,000 | 0,000 | 0,100 |

### Grades (bloco 0) — 1 real + gerados

**AE (melhor Fréchet)**

| Bengal | Siamese | beagle | boxer |
|---|---|---|---|
| ![Bengal](runs/eval_final/block_00/ae/grid_Bengal.png) | ![Siamese](runs/eval_final/block_00/ae/grid_Siamese.png) | ![beagle](runs/eval_final/block_00/ae/grid_beagle.png) | ![boxer](runs/eval_final/block_00/ae/grid_boxer.png) |

**cGAN**

| Bengal | Siamese | beagle | boxer |
|---|---|---|---|
| ![Bengal](runs/eval_final/block_00/cgan/grid_Bengal.png) | ![Siamese](runs/eval_final/block_00/cgan/grid_Siamese.png) | ![beagle](runs/eval_final/block_00/cgan/grid_beagle.png) | ![boxer](runs/eval_final/block_00/cgan/grid_boxer.png) |

**VAE · DDPM · Flow** (mesmo bloco): [`block_00/vae/`](runs/eval_final/block_00/vae/) · [`ddpm/`](runs/eval_final/block_00/ddpm/) · [`flow/`](runs/eval_final/block_00/flow/)

### Curvas de treino (bloco 0)

| cGAN | AE | VAE | DDPM | Flow |
|---|---|---|---|---|
| ![c](runs/eval_final/block_00/cgan/curves.png) | ![a](runs/eval_final/block_00/ae/curves.png) | ![v](runs/eval_final/block_00/vae/curves.png) | ![d](runs/eval_final/block_00/ddpm/curves.png) | ![f](runs/eval_final/block_00/flow/curves.png) |

## Friedman / Nemenyi

![postos médios](runs/stats/mean_ranks.png)

- Detalhe: [`runs/stats/friedman_nemenyi.json`](runs/stats/friedman_nemenyi.json)
- Postos médios (ordem do JSON: ae, cgan, ddpm, flow, vae): **1,0 · 2,0 · 4,0 · 5,0 · 3,0**
- Ranking idêntico nos 5 blocos → ranking estável sob Fréchet interno
- Pares com diferença ≥ CD (Nemenyi): **AE–DDPM**, **AE–Flow**, **cGAN–Flow**
- VAE não se separa estatisticamente de AE/cGAN sob o CD usado; DDPM/Flow ficam no pior extremo

## Leitura crítica

1. **AE** domina Fréchet e precisão do classificador de aderência; a revocação perto de zero indica que as amostras ainda cobrem pouco o suporte real (modo colapso parcial / blur).
2. **cGAN** é o segundo melhor em Fréchet; aderência oscila e permanece baixa.
3. **VAE** perde a liderança vista na rodada exploratória 64×64 / 1 época; com 100 épocas o AE condicional + prior por raça fecha melhor a distribuição Inception.
4. **DDPM** e **Flow** ficam longe em Fréchet; com timesteps/camadas conservadores do protocolo, 128 px permanece desafiador.
5. Classificador de aderência em imagens **reais** segmentadas está forte (F1≈0,80–0,82); a baixa aderência nos gerados é falha dos geradores, não do juiz.

## Outros artefatos

| Artefato | Caminho |
|---|---|
| Protocolo congelado | [`configs/experiment.yaml`](configs/experiment.yaml) |
| Reserva do teste | [`configs/TEST_RESERVED.md`](configs/TEST_RESERVED.md) |
| Status da matriz | [`runs/main/matrix_status.json`](runs/main/matrix_status.json) |
| Referências de código | [`docs/REFERENCIAS.md`](docs/REFERENCIAS.md) |
| Assets / checksums | [`docs/ASSETS.md`](docs/ASSETS.md) |
| Plano pedagógico | [`Plano-Trabalho-Final-IMD3004-202602.md`](Plano-Trabalho-Final-IMD3004-202602.md) |
| README / comandos | [`README.md`](README.md) |
| Rodada legado 64/1ép | `runs/*_64_1ep_legado/` |

## Limitações

1. Fréchet = variante interna (pesos de classificação torchvision), não FID canônico da literatura.
2. Amostra real de teste ~300; N sintético = 20/raça — melhor que a rodada exploratória, ainda limitado.
3. Aderência e revocação baixas: imagens geradas pouco reconhecíveis por raça.
4. EBM não entrou na matriz (material da disciplina pendente).
5. Hyperparâmetros compartilhados (lr, batch, 100 épocas) não são ótimos por família.
