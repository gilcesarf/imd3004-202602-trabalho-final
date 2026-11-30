# Ablação: fundo original (A) vs fundo branco (B) — memorização 16 imagens

## Pergunta

Mantendo o **mesmo animal**, o **mesmo enquadramento** e o **mesmo orçamento de treino**, substituir o fundo original por branco melhora a capacidade do AE de reconstruir o animal?

## Comando de reprodução

```bash
cd /Users/gilcesarf/git/repositories/imd/imd3004-202602-trabalho-final
.venv/bin/python3 investigacoes/ae/ablacao_segmentacao_16/run_ablacao.py
```

Config: [`config.yaml`](config.yaml) · IDs: [`ids_seleccionados.csv`](ids_seleccionados.csv)

## Isolamento

- Estado Git inicial: [`git_estado_inicial.txt`](git_estado_inicial.txt)
- Escrita restrita a `investigacoes/ae/ablacao_segmentacao_16/`
- Diagnóstico AE anterior, pipeline, datasets e resultados oficiais: somente leitura
- Após a execução: apenas `investigacoes/` como não rastreado no `git status`

## Configuração efetiva (rodada 128)

Reutiliza `ConditionalAE` local:

| Item | Valor |
|---|---|
| Arquitetura | ConvEncoder + CondConvDecoder, `Tanh` |
| `image_size` | 128 |
| `latent_dim` | 64 |
| Condicionamento | embedding de raça no decoder |
| Normalização | RGB/`255` → [-1, 1] |
| Loss | `mse_loss(recon, x)` na **imagem inteira** |
| Otimizador | Adam, `lr=2e-4` (como `train/loop.py` para AE) |
| Inicialização | uma só; cópia idêntica em A e B (`out/checkpoints/init.pt`) |
| Batch | 16 = os mesmos IDs, mesma ordem, sem augmentation |
| Orçamento | **4400** updates por braço |
| Prior | **fora** deste teste |
| Seed seleção/treino | 20261130 |

## Seleção das 16 imagens

Critérios: só `train` elegível; 10 raças; 8 cat + 8 dog; 8 `ok` + 8 `fallback`; fração letterbox ≥ 0,25; rejeição se >8% dos pixels da máscara forem “buracos” brancos em B.

| id | breed | species | seg_status | frac_lb |
|---|---|---|---|---:|
| 39f9d2efdca8a155 | Bengal | cat | ok | 0,675 |
| 18a8361fd271d758 | Birman | cat | ok | 0,781 |
| 4933e8d551f202fd | Egyptian_Mau | cat | ok | 0,571 |
| 209f71efc262518a | Ragdoll | cat | ok | 0,613 |
| 66920a2a9c006ec2 | Ragdoll | cat | ok | 0,561 |
| b9930aaaafdbeecd | Ragdoll | cat | ok | 0,585 |
| 383c80a9fce2b13b | Siamese | cat | ok | 0,613 |
| b09ec0a6d78cfdab | Siamese | cat | ok | 0,652 |
| 440f90d48cd514a6 | american_bulldog | dog | fallback | 0,543 |
| 3d445dff45325a91 | basset_hound | dog | fallback | 0,587 |
| b6daae2a13a5083d | basset_hound | dog | fallback | 0,850 |
| 91a9411279e9ef0c | beagle | dog | fallback | 0,614 |
| ff54eac26fc19017 | beagle | dog | fallback | 0,497 |
| 26e023bb466e70a2 | boxer | dog | fallback | 0,889 |
| 52e4a3bd3cea3978 | boxer | dog | fallback | 0,652 |
| 5e9c5c3eb3367ef1 | english_cocker_spaniel | dog | fallback | 0,487 |

Grade pré-treino: [`out/grids/pretrain_pares_AB.png`](out/grids/pretrain_pares_AB.png)

## Construção A/B (mesmo enquadramento)

- **A:** `letterbox_white(foto_original, 128)` — mesmo letterbox do pipeline (`bilinear` + pad branco).
- **B:** se `trimap_fallback`, `letterbox_white(compose_on_white(rgb, trimap))`; se `deeplabv3`, composto 128 já salvo em `segmentado_128_v1` (sem reexecutar DeepLab).
- **Máscara:** a mesma letterbox para A e B; MAE animal usa exatamente essa máscara nos dois braços.
- Sem recorte/recentralização do animal.

Checagens registradas em `ids_seleccionados.csv`:

- `fg_mae_a_vs_b` máx ≈ 0,0049 (FG quase idêntico em A e B)
- `b_vs_composed_disk_mae` = 0 no braço B vs composto do diagnóstico (quando aplicável)
- `animal_pixels` idêntico por construção (máscara compartilhada)

Diferença vs diagnóstico AE: o diagnóstico lia só o composto B; aqui o braço A aplica o **mesmo letterbox** à foto completa. Não há mudança de pose/escala entre A e B.

## Resultados (métrica principal = MAE animal)

Curvas: [`out/curves/mae_animal_por_paso.png`](out/curves/mae_animal_por_paso.png) · [`out/curves/delta_animal_por_paso.png`](out/curves/delta_animal_por_paso.png)

`delta_animal = MAE_animal_B − MAE_animal_A` (negativo favorece B / segmentação).

| Passo | MAE animal A | MAE animal B | delta médio |
|---:|---:|---:|---:|
| 0 | 0,235 | 0,234 | −0,0009 |
| 100 | 0,078 | 0,088 | +0,0091 |
| 500 | 0,027 | 0,029 | +0,0021 |
| 1000 | 0,020 | 0,021 | +0,0012 |
| 2000 | 0,014 | 0,015 | +0,0005 |
| **4400** | **0,0094** | **0,0106** | **+0,0012** |

No passo **4400**:

- média delta ≈ **+0,00119**
- mediana delta ≈ **+0,00123**
- **16/16** IDs com menor erro em **A** (fundo original)
- 0 IDs com B melhor

CSVs: [`out/metrics_by_step.csv`](out/metrics_by_step.csv) · [`out/metrics_per_image_step.csv`](out/metrics_per_image_step.csv) · [`out/summary_step_4400.json`](out/summary_step_4400.json)

### Grades de reconstrução

[`out/grids/recon_step_00000.png`](out/grids/recon_step_00000.png) … [`out/grids/recon_step_04400.png`](out/grids/recon_step_04400.png)

Em 4400 ambos os braços **memorizam bem** (olhos, orelhas, contorno reconhecíveis). O MAE animal favorece A de forma pequena e consistente. Visualmente, B às vezes parece ter silhueta mais “limpa” contra o branco (menos sangramento de fundo), mas isso **não** se traduz em menor erro nos pixels do animal — e a loss treina a imagem inteira, onde B ganha no fundo trivial (MAE fundo B ≪ A).

Exemplo de tensão MAE vs nitidez percebida: `5e9c5c3eb3367ef1` (english_cocker) e `b6daae2a13a5083d` (basset) — reconstruções B visualmente nítidas, porém `delta_animal` ainda positivo (A melhor no MAE).

## Resposta direta

**Nessas 16 imagens, remover o cenário não melhorou a reconstrução do animal.**  
O efeito é **ligeiramente desfavorável a B** (fundo branco): em 4400 passos, A vence nos 16 IDs, com delta médio ≈ +0,001. Na prática, sob memorização, os dois braços convergem para erros baixos e parecidos; a segmentação **não** acelera de forma útil o aprendizado do animal (em step 100 A já está à frente) nem melhora o erro final no animal.

## Delimitação

- Teste de **memorização** (16 imagens de treino, 1 inicialização).
- Máscaras filtradas para preservar o animal; **não** mede o impacto das falhas graves de segmentação do dataset completo.
- **Não** mede generalização nem geração pelo prior.
- Pipeline e resultados oficiais preservados.

## Artefatos

| Item | Caminho |
|---|---|
| Script | `run_ablacao.py` |
| Pares A/B/máscaras | `data/{A,B,masks}/` |
| Checkpoints | `out/checkpoints/{init,A,B}/` |
| Grades / curvas | `out/grids/`, `out/curves/` |
| Log | `out/logs/ablacao.log` |
