# Comparação de gerações independentes — rodada oficial 128×128

Objetivo do trabalho: **gerar imagens independentes** de cães/gatos **reconhecíveis** e **coerentes com a raça**. Esta pasta usa apenas artefatos já existentes (`runs/eval_final/`); não houve retreino nem nova amostragem.

## 1. Encerramento da linha do AE (diagnóstico + ablação)

O AE conseguiu **memorizar** as 16 imagens da ablação com ambos os fundos (MAE animal ≈ **0,0094** com fundo original e ≈ **0,0106** com fundo branco). No diagnóstico do treino completo (bloco 0), as **reconstruções de validação** já perdiam detalhes anatômicos, e a **geração pelo prior** deteriorava ainda mais (blobs). A ablação de memorização **não permite** concluir qual fundo favorece a geração. **Essa linha encerra aqui, sem novo treino.**

## 2. Amostras da rodada oficial

| Campo | Valor |
|---|---|
| Origem | `runs/eval_final/block_00/{ae,cgan,vae,ddpm,flow}/` |
| Bloco | **block_00** (mesmo para todos) |
| Resolução | **128×128** |
| Arquiteturas | AE (+ prior por raça), cGAN, VAE, DDPM, RealNVP/flow |
| Raças | 10 (`BREED_NAMES`) |
| Geradas na eval | **20 por raça** (200 por modelo) via `model.generate` |
| Artefato visual salvo | `grid_{raça}.png` = **1 real + 4 primeiras geradas** |
| PNGs individuais das 20 | **não salvos** (lacuna) |

AE/VAE: gerações por amostragem do latente/prior (não são reconstruções). Reconstruções pertencem só a `investigacoes/ae/`.

Script de montagem: [`montar_grades.py`](montar_grades.py) · manifesto: [`manifesto_amostras.csv`](manifesto_amostras.csv) · meta: [`meta_fontes.json`](meta_fontes.json)

**Regra determinística:** células **1–4** de cada grid oficial (índice 0 = real de referência, descartado). 10 raças × 5 modelos × 4 amostras = 200 células; **0 ausentes**.

## 3. Grades comparativas

Uma grade por raça, uma linha por modelo (`ae`, `cgan`, `vae`, `ddpm`, `flow`), quatro colunas `gen[0]…gen[3]`:

- [`grids/compare_Bengal.png`](grids/compare_Bengal.png)
- [`grids/compare_Birman.png`](grids/compare_Birman.png)
- [`grids/compare_Egyptian_Mau.png`](grids/compare_Egyptian_Mau.png)
- [`grids/compare_Ragdoll.png`](grids/compare_Ragdoll.png)
- [`grids/compare_Siamese.png`](grids/compare_Siamese.png)
- [`grids/compare_american_bulldog.png`](grids/compare_american_bulldog.png)
- [`grids/compare_basset_hound.png`](grids/compare_basset_hound.png)
- [`grids/compare_beagle.png`](grids/compare_beagle.png)
- [`grids/compare_boxer.png`](grids/compare_boxer.png)
- [`grids/compare_english_cocker_spaniel.png`](grids/compare_english_cocker_spaniel.png)

Crops: `crops/block_00_{modelo}_{raça}_gen{i}.png`.

## 4. Leitura visual × métricas

Inspeção das grades PNG (Bengal, Siamese, beagle, boxer e demais no mesmo padrão).

### Por modelo

| Modelo | Parece animal? | Cão≠gato? | Traços de raça? | Variedade entre amostras? |
|---|---|---|---|---|
| **ae** | Não — manchas marrons/pretas borradas | Não | Só paleta vaga (ex. Bengal `gen[0–3]`) | Baixa; blobs semelhantes |
| **cgan** | Não — massa central granulada | Não | Não | Muito baixa (quase cópias) |
| **vae** | Não — neblina gaussiana | Não | Não | Baixa |
| **ddpm** | Não — ruído fino (static) | Não | Não | Nula na prática |
| **flow** | Não — ruído colorido | Não | Não | Nula na prática |

Exemplos concretos:

- **Bengal / ae / gen[0]:** blob vertical marrom-preto sem cabeça/orelhas; cor lembrando Bengal, forma não.
- **Siamese / cgan / gen[0–3]:** quatro manchas quase idênticas — colapso de modo visual.
- **beagle / vae / gen[2–3]:** sombreado circular sem anatomia.
- **boxer / ddpm e flow / gen[*]:** quadro inteiro de ruído; impossível falar em raça.

### Métricas oficiais (contexto)

Nome da distância: **variante interna de Fréchet** (`genpets.eval.fid.InternalFrechetInceptionV3`, Inception-v3 torchvision classificação — **não** FID canônico).

Médias em 5 blocos (`metrics_by_block_model.csv`):

| Modelo | Fréchet ↓ | Precisão | Revocação | Aderência acc |
|---|---:|---:|---:|---:|
| ae | **257** | **0,46** | ≈0,003 | 0,11 |
| cgan | 293 | 0,24 | 0 | 0,08 |
| vae | 332 | 0,02 | 0 | 0,10 |
| ddpm | 391 | 0 | 0 | 0,11 |
| flow | 431 | 0 | 0 | 0,10 |

Amostra: **20 geradas/raça** nas métricas; **4/raça** nas grades visuais. Referência real de teste ≈300.

**Confronto:** o AE lidera Fréchet/precisão, mas a aderência (~0,11) é próxima do acaso em 10 classes, e a inspeção visual **não** encontra animais reconhecíveis em nenhum modelo. Aderências pontuais altas (ex. VAE/Flow em Ragdoll = 1,0 no bloco 0) são inconsistentes com a imagem e sugerem colapso + viés do classificador, não qualidade perceptual. **Métrica e olho divergem:** AE é “menos pior” em Fréchet, porém **igualmente inadequado** para o objetivo de geração reconhecível.

## 5. Decisão

**Nenhuma arquitetura merece ser declarada vencedora** com base nas gerações atuais: as cinco produzem imagens **igualmente irreconhecíveis** como cão/gato/raça. Os resultados oficiais são **insuficientes** para escolher uma campeã perceptual.

### Um único experimento proposto (não executado — aguardar sua avaliação)

**Regenerar e inspecionar as 20 amostras/raça** a partir dos checkpoints oficiais de **AE** e **cGAN** do `block_00` (sem retreinar), salvar PNG individuais e montar painéis 4×5 por raça, com checklist humano: “parece animal / espécie / raça”.

- **Dúvida que resolve:** a vantagem do AE em Fréchet/precisão sobre o cGAN aparece em alguma fração mínima de amostras reconhecíveis quando se olha o conjunto completo (20), ou as duas falham por completo também nesse painel maior?
- **Por que só esses dois:** são os únicos com estrutura espacial não-ruído nas grades e os melhores em Fréchet; DDPM/Flow já são ruído puro; VAE é blur extremo.
- **Não executado nesta etapa.**

## Isolamento

- Material novo só em `investigacoes/comparacao_geracoes/`
- Pipeline, dados, checkpoints, `RESULTADOS.*` e `investigacoes/ae/**` preservados
- Git: apenas árvore `investigacoes/` como não rastreada
