# Diagnóstico AE + prior por raça (128×128 / bloco 0)

Investigação isolada em `investigacoes/ae/`. O restante do repositório foi tratado como somente leitura.

## Comandos de reprodução

```bash
cd /Users/gilcesarf/git/repositories/imd/imd3004-202602-trabalho-final
# estado inicial: investigacoes/ae/git_estado_inicial.txt
.venv/bin/python3 investigacoes/ae/run_diagnostico.py
# equivalente:
cd investigacoes/ae && ../../.venv/bin/python3 run_diagnostico.py
```

Configuração: [`config.yaml`](config.yaml) · seleção: [`selection_ids.json`](selection_ids.json) · metadados do ckpt: [`out/checkpoint_recovered.json`](out/checkpoint_recovered.json)

## 1. Execução recuperada

| Campo | Valor | Confiança |
|---|---|---|
| Checkpoint avaliado | `runs/main/block_00/ae/best.pt` | confirmado |
| Família | `ae` (`ConditionalAE`) | confirmado |
| Seed de treino | `921510790` | confirmado (no ckpt) |
| `image_size` / `latent_dim` | 128 / 64 | confirmado (`config` + `prior_mean` 10×64) |
| Batch / lr / epochs (protocolo) | 32 / 2e-4 / 100 | confirmado (`config` do ckpt + `experiment.yaml`) |
| Device do treino | MPS | confirmado (`summary.json`) |
| Dataset | `data/segmentado_128_v1` | confirmado |
| Raças | `BREED_NAMES` em `genpets.data.dataset` (10) | confirmado |
| Entrada | RGB/`255` → **[-1, 1]**; resize bilinear só se ≠128 | confirmado (`SegmentedPetDataset`) |
| Saída do decoder | `Tanh` → [-1, 1]; display `(x+1)/2` clamp (sem min–max por imagem) | confirmado |
| Prior | buffers `prior_mean` / `prior_std` por raça; `prior_fitted: true` | confirmado |
| Stats do prior | ‖mean‖̄≈3,30 · std̄≈9,97 (min≈6,57 max≈15,07) | confirmado |

### Pontos não totalmente confirmáveis

1. **Época dos pesos vs metadados.** O ckpt guarda `epoch=21`, `global_step=968`, `best_metric≈0,055`. O `summary.json` do mesmo run reporta `epochs=100` e `global_step=4400`. Em `train/loop.py`, após o treino, `fit_empirical_prior` recalcula o prior no modelo em memória e **sobrescreve** `best.pt`/`last.pt` com `model.state_dict()` atual, preservando metadados do `best` carregado. Em disco, `best.pt` ≡ `last.pt`. **Não dá para afirmar, só pelo arquivo, se os pesos coincidem com o mínimo de val da época 21 ou com o estado do fim do treino**; o código sugere overwrite pelos pesos finais + prior.
2. **Prior “do best” vs “do last”.** O prior foi ajustado no estado do modelo no momento do `fit_empirical_prior` (após o loop). Se os pesos finais diferem dos de val-best, o prior corresponde a esse estado final, não necessariamente ao encoder da época 21.

## 2. Comparação principal (grades)

Seed de seleção: **20261129** · 2 IDs/raça em train e em val (40 no total) · mistura `ok`/`fallback` quando disponível.

Colunas: original → entrada AE (denorm) → reconstrução (z do encoder + raça correta) → geração independente do prior da raça.

Grades: `out/grids/compare_{train|val}_{breed}.png`  
Painéis máscara/composto: `out/aux_masks/`

### Exemplos identificados

**Entrada boa, reconstrução já borrada (treino)** — Siamese `50bd7d8396286645` / `fdbcf94eff4ec766`  
[`out/grids/compare_train_Siamese.png`](out/grids/compare_train_Siamese.png)  
O composto em disco preserva silhueta e fundo branco limpo. A reconstrução mantém blob de cor/pose grossa, mas perde olhos, orelhas e contorno nítido. A coluna do prior vira mancha amorfa.

**Entrada fragmentada (preparação)** — beagle train `ff0d6a3781e83c27` (`seg_status=ok`)  
[`out/grids/compare_train_beagle.png`](out/grids/compare_train_beagle.png) · [`out/aux_masks/train_beagle_ff0d6a3781e83c27.png`](out/aux_masks/train_beagle_ff0d6a3781e83c27.png)  
O original mostra o cão inteiro; o composto/máscara em disco retêm só um fragmento (dorso). Aqui o animal **já chega cortado** à entrada do AE — defeito de segmentação/composição, não do DataLoader (entrada denorm = composto).

**Validação com entrada limpa, reconstrução pior** — Bengal val / boxer val  
[`out/grids/compare_val_Bengal.png`](out/grids/compare_val_Bengal.png) · [`out/grids/compare_val_boxer.png`](out/grids/compare_val_boxer.png)  
Mesmo padrão: entrada nítida → reconstrução em borrão → prior ainda mais genérico.

## 3. Quantificação da reconstrução

Todos os elegíveis train (1397) + val (300). MAE em RGB [0,1] entre entrada e reconstrução.

| Split | MAE full | MAE animal | MAE fundo | Fração animal |
|---|---:|---:|---:|---:|
| train | 0,021 | 0,080 | 0,004 | 0,244 |
| val | 0,048 | 0,172 | 0,014 | 0,235 |

- O fundo branco domina o MAE full (daí valores baixos enganosos).
- No animal, o erro é **~4×** o global em train e **~3,5×** em val.
- Val piora de forma clara no animal (mediana ≈0,17 vs ≈0,08 em train).
- Por origem de máscara: `trimap_fallback` tem fração animal média menor (0,20 vs 0,28 `deeplabv3`) e MAE animal um pouco maior.

CSVs: [`out/metrics_per_image.csv`](out/metrics_per_image.csv) · [`out/metrics_summary.csv`](out/metrics_summary.csv) · [`out/metrics_overall_by_split.csv`](out/metrics_overall_by_split.csv) · figura [`out/figures/mae_full_vs_animal.png`](out/figures/mae_full_vs_animal.png)

## 4. Respostas objetivas

### O animal já chega pequeno, cortado ou fragmentado à entrada?

**Às vezes sim.** Casos como beagle `ff0d6a3781e83c27` e vários com `animal_frac_mask_aligned` ≲ 0,02 (ex.: boxers em fallback) mostram fragmentação ou animal minúsculo no composto. Em muitos outros (Siamese, Bengal val) a entrada é silhueta completa e nítida. O DataLoader **não** introduz borrão adicional: a coluna “Entrada AE” replica o composto em disco.

### O AE preserva contorno, cabeça, orelhas e patas ao reconstruir?

**Não de forma adequada**, nem em treino. Em entradas boas, a reconstrução preserva apenas uma mancha de cor/pose; detalhes anatômicos desaparecem. Em validação o borrão e o MAE animal são piores.

### A deterioração aparece já na reconstrução ou principalmente no prior?

**Já na reconstrução.** O prior agrava: gera blobs tipicamente mais genéricos e repetidos por raça, sem anatomia. Ou seja, o decoder + gargalo latente já não restituem alta frequência; amostrar o prior empurra ainda para fora do manifold útil.

### Qual experimento isolado justifica em seguida?

Como **mesmo as reconstruções de treino são ruins**, o próximo passo justificado é o **teste de memorização com 16 imagens** (overfit deliberado num subconjunto minúsculo):  
- se nessas 16 a reconstrução ficar nítida → capacidade do AE + otimização ok; o problema é capacidade/regularização no dataset completo (e em paralelo limpar entradas fragmentadas);  
- se mesmo memorizando 16 continuar borrado → arquitetura/latent_dim/função de perda insuficientes para 128×128.

Análise fina do prior fica **em segundo plano** até o encoder/decoder demonstrar reconstrução aceitável.

## 5. Isolamento Git

- Estado inicial: [`git_estado_inicial.txt`](git_estado_inicial.txt) (HEAD `ff08029`, working tree limpa antes desta pasta).
- Ao concluir: apenas `investigacoes/` aparece como não rastreado; **nenhuma alteração em arquivos fora de `investigacoes/ae/`**.

## Entregáveis

| Item | Caminho |
|---|---|
| Script | `run_diagnostico.py` |
| Config | `config.yaml` |
| IDs | `selection_ids.json` |
| Grades | `out/grids/` |
| Aux máscaras | `out/aux_masks/` |
| Métricas | `out/metrics_*.csv` |
| Log | `out/logs/diagnostico.log` |
| Relatório | `RELATORIO.md` |
