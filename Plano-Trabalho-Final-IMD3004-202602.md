# Trabalho final de IA Generativa — IMD3004-202602

## Objetivo e pergunta experimental

Estender o trabalho final de Aprendizado Profundo (IMD1114-202601) para **gerar imagens novas de cães e gatos, condicionadas à raça, com fundo branco**. Dada uma raça solicitada, o gerador deve produzir um animal plausível, reconhecível como daquela raça e com variação entre amostras.

**Pergunta experimental.** Sob o mesmo protocolo de dados e avaliação, como as arquiteturas estudadas diferem em fidelidade (Fréchet / precisão de variedades), cobertura (revocação de variedades), aderência à raça solicitada e custo computacional?

O trabalho anterior usou um subconjunto do Oxford-IIIT Pet, aumento de dados no treino e uma ResNet50 multitarefa para classificar raça e espécie. O dataset já foi copiado para o projeto novo. O inventário registrado em `metadata.txt` lista **2.000 imagens JPEG, 200 por raça**, em `data/images/`. As escolhas indicadas como propostas devem ser congeladas após o piloto e antes da avaliação final.

## Ambiente e responsabilidade pela implementação

O **Cursor** é responsável pelo desenvolvimento no repositório `/Users/gilcesarf/git/repositories/imd/imd3004-202602-trabalho-final/`. Ele terá acesso aos diretórios deste trabalho e dos trabalhos anteriores. Deve partir dos dados já copiados e consultar o `metadata.txt` na raiz quando precisar do inventário de referência. O repositório anterior, em `/Users/gilcesarf/git/repositories/imd/imd1114-202601-trabalho-final/`, pode ser consultado para confirmar a origem de um arquivo, localizar anotações de segmentação ou inspecionar a implementação do classificador caso seu reaproveitamento seja considerado. Implementar o pipeline no projeto novo e manter os dados copiados como fonte de entrada.

**Repositório da disciplina.** Antes de implementar cada etapa, o Cursor deve consultar `/Users/gilcesarf/git/repositories/imd/imd3004-202602/` e seus subdiretórios. O repositório reúne notebooks com implementações de modelos generativos, rotinas de avaliação, geração de gráficos, aulas e material de apoio. Usar os notebooks pertinentes como referência para as arquiteturas, o cálculo das métricas e a produção das figuras. Reaproveitar ou adaptar os trechos compatíveis com o condicionamento por raça, o dataset segmentado e o protocolo experimental. Registrar no projeto novo os caminhos dos notebooks e materiais efetivamente consultados, bem como as adaptações relevantes.

### Ambiente virtual e execução

- Executar auditoria, preparação de dados, treinamento, retomada, geração, avaliação, análise estatística e produção de gráficos por scripts ou módulos Python, com `python3` no ambiente virtual do projeto. Os notebooks Jupyter são fontes de consulta. Nenhuma etapa do pipeline deve depender de executar um notebook ou instalar Jupyter.
- Criar `requirements.txt` na raiz, com as dependências do pipeline e as versões usadas na execução. Documentar no README a versão de Python 3 validada no projeto e os comandos para executar cada etapa.
- Criar `setup_env.sh` na raiz. O script deve criar `.venv/` com `python3 -m venv` e instalar as dependências de `requirements.txt` com o Python desse ambiente. Após a configuração, os comandos do pipeline devem funcionar com `.venv/bin/python3`, inclusive sem ativação manual do ambiente.

### Independência dos repositórios de referência

Copiar ou adaptar o código reaproveitado para módulos deste projeto e registrar a origem e as adaptações em `docs/REFERENCIAS.md`. Durante a execução, usar imports locais e caminhos resolvidos no projeto ou definidos pela configuração. O pipeline deve funcionar sem imports, links simbólicos ou caminhos que dependam dos repositórios da disciplina ou do trabalho anterior. Se pesos, trimaps ou outros insumos de referência forem necessários, disponibilizá-los localmente ou documentar uma forma reproduzível de obtê-los, com origem, versão e verificação de integridade.

**Critério de aceite do ambiente.** Em um checkout limpo, com os insumos documentados e os repositórios de referência indisponíveis, executar `setup_env.sh` e rodar um teste curto de preparação dos dados, treino, geração, avaliação e produção de gráficos usando o Python de `.venv/`.

## 1. Preparação dos dados

### Preservação dos dados originais

**Os arquivos já copiados para `data/` são originais e devem ser tratados como somente leitura.** O pipeline deve preservar o conteúdo e a localização de `data/images/`, dos CSVs e das listas legadas. A auditoria deve ler esses arquivos sem sobrescrever, mover ou excluir nenhum deles.

**Cada dataset preparado deve ser gravado em um novo subdiretório de `data/`**, por exemplo, `data/segmentado_64_v1/`. Gravar nesse subdiretório as imagens processadas, máscaras, manifestos e eventuais CSVs derivados. Os manifestos devem vincular cada saída à imagem original e à partição usada. Se houver correção de partição ou mudança de processamento, gerar uma nova versão em outro subdiretório de `data/`.

### Estrutura já disponível

| Caminho relativo à raiz | Conteúdo e uso |
|---|---|
| `metadata.txt` | Registro da árvore de `data/` e das primeiras linhas dos CSVs e listas. Serve para consulta. A auditoria usa os próprios arquivos. |
| `data/images/` | Fotos JPEG originais. O inventário lista `american_bulldog`, `basset_hound`, `beagle`, `Bengal`, `Birman`, `boxer`, `Egyptian_Mau`, `english_cocker_spaniel`, `Ragdoll` e `Siamese`. |
| `data/train.csv`, `data/val.csv`, `data/test.csv` | Partições copiadas. Os CSVs têm as colunas `image_path,breed,species`. Resolver os caminhos como `images/Siamese_128.jpg` a partir de `data/` e preservar a grafia dos rótulos. |
| `data/kfold_train_val.csv` | CSV legado com o mesmo esquema. Conferir seu conteúdo se for necessário usá-lo. A comparação principal usa os três CSVs de partição. |
| `data/missing-bounding-boxes.txt`, `data/missing-list.txt` | Listas legadas com caminhos sob `notebooks/dataset_final/images/`. Se forem relevantes para segmentação ou auditoria, conferir o significado no projeto anterior e cruzar pelo nome da imagem. A presença em uma lista, por si só, não determina exclusão. |

1. **Validar a cópia e as partições.** Usar os três CSVs copiados como ponto de partida. Verificar se os caminhos existem e são legíveis, se os rótulos são consistentes e se há imagens repetidas dentro ou entre partições, inclusive por hash. Conferir a união dos CSVs contra `data/images/` e contabilizar os exemplos por raça e partição. A apresentação relata uma divisão estratificada de 70%/15%/15%. Confirmar as contagens nos CSVs completos antes de adotá-las como definitivas. Criar um manifesto com ID estável derivado do caminho relativo, raça, espécie, partição, hash e dimensões. Se a auditoria encontrar inconsistências, registrar as ocorrências e salvar eventuais correções de partição somente nos arquivos do dataset derivado. Vincular imagens segmentadas, redimensionadas ou aumentadas ao mesmo ID e à mesma partição. Usar treino para ajuste de pesos, validação para pilotos e seleção de checkpoints e teste para avaliação final.

2. **Segmentar o animal.** Aplicar um modelo pré-treinado de segmentação, com pesos congelados. No piloto, examinar uma amostra estratificada do treino com oclusões, pelos finos, animais pequenos e múltiplos animais. Se usar um modelo por prompts, definir como caixa ou ponto será obtido sem depender de escolhas diferentes por imagem ou por gerador. Fixar pesos, versão, regra de seleção da instância, limiar e política para falhas. Casos ambíguos podem ser revisados de acordo com a mesma regra em todas as partições. Registrar correções e exclusões por raça e split. Se houver trimaps correspondentes no inventário, podem servir para verificar máscaras no piloto.
3. **Compor e redimensionar.** Corrigir orientação, converter a RGB e compor o primeiro plano sobre branco puro. Preservar proporção com preenchimento branco e aplicar a mesma regra de enquadramento a todos os animais. Guardar originais, máscaras e imagens compostas, preferencialmente em PNG. Proposta inicial de resolução comum de **64 × 64**, sujeita à inspeção de detalhes de raça e a um teste de capacidade. Se o piloto indicar outra resolução, selecionar uma resolução única para a comparação principal. Permitir normalização interna por arquitetura e padronizar a conversão de volta para RGB na avaliação. Preservar a saída direta dos geradores para medir vazamento de cor no fundo e outros artefatos.
4. **Controlar qualidade e vazamento.** Examinar perdas de orelhas, patas e caudas, halos, restos de cenário e escala do animal. Auditar amostras e taxas de falha por raça. Aplicar aumento de dados somente ao treino, se adotado, e definir uma política comum que preserve o fundo branco. Validação e teste usam imagens reais segmentadas, sem aumentos aleatórios. A versão final do manifesto registra a procedência de cada imagem, máscara e transformação.

**Saída.** Dataset derivado versionado em um novo subdiretório de `data/`, configuração de segmentação, manifesto por partição e relatório de qualidade das máscaras.

## 2. Arquiteturas candidatas

Todos os candidatos generativos recebem o mesmo ID de raça e usam as mesmas partições. A espécie pode ser recuperada do mapeamento raça–espécie. A comparação mede as implementações selecionadas sob o orçamento informado.

| Família | Implementação proposta | Treino e geração |
|---|---|---|
| GAN condicional | Gerador e discriminador convolucionais condicionados por embedding de raça. Começar pela cGAN dos materiais 04 e 05. | O discriminador recebe imagem e raça. Na geração, fornecer ruído e raça ao gerador. Monitorar colapso de modos. WGAN-GP condicional é candidata de piloto se houver instabilidade. |
| Autoencoder tradicional | Autoencoder convolucional determinístico, com decoder condicionado por raça. | Treinar por reconstrução. Para participar da comparação de geração, ajustar um prior empírico por raça usando apenas os códigos do treino, por exemplo uma gaussiana diagonal regularizada em latente compacto. Amostrar desse prior e decodificar. Identificar o candidato como **AE + prior empírico**. A reconstrução pura é um diagnóstico e não entra no ranking de geração. |
| VAE condicional | Encoder e decoder convolucionais com condicionamento explícito. | Otimizar a ELBO condicional, acompanhando reconstrução e KL. Gerar com amostras do prior e a raça desejada. Verificar colapso posterior e perda de detalhes. |
| DDPM condicional | U-Net com embeddings de timestep e raça, seguindo as aulas 12 e 13. | Treinar para prever ruído em timesteps amostrados. Inicializar de ruído gaussiano e executar a cadeia reversa condicionada. Fixar a agenda de ruído, o número de passos e a regra de amostragem antes do teste. |
| Fluxo normalizante condicional | RealNVP com acoplamentos afins e condicionamento inserido nas redes de escala e translação. | Usar dequantização uniforme para converter pixels discretos em entradas contínuas. Treinar por máxima verossimilhança com o log-determinante. Gerar pela transformação inversa a partir da distribuição-base e da raça. |
| Modelo baseado em energia | Candidato a especificar após a aula. | Reservar a interface de geração por raça. A aula deve orientar a definição da energia, objetivo de treino e método de amostragem. Só entra na matriz comparativa se houver implementação e repetições completas sob o protocolo congelado. |

Fazer um piloto por família usando treino e validação. Verificar geração para todas as raças, consumo de memória, tempo por etapa e sensibilidade a hiperparâmetros. Definir de antemão um limite de ajuste e computação por família, registrar parâmetros, atualizações e horas efetivas e congelar uma configuração por família para a rodada principal. Documentar candidatos inviáveis e seus motivos. Para comparação de eficiência, registrar também custo de amostragem com lotes e dispositivo declarados.

## 3. Métricas comparativas

Os dois materiais de **Avaliação de Qualidade em Modelos Generativos** orientam as medidas de distribuição, a avaliação por verossimilhança e o diagnóstico de memorização. A aderência à raça complementa essas medidas para responder à tarefa condicional.

| Medida | Papel no experimento | Procedimento |
|---|---|---|
| FID global ↓ | Métrica principal proposta para ordenar qualidade de distribuição. | Comparar imagens reais e geradas em features de Inception-v3, com o mesmo pré-processamento, extrator, referência, contagem e composição por raça para todos os candidatos. Calcular por execução. |
| Precisão de variedades ↑ (P) | Fidelidade; componente do **MPR** (*manifold precision and recall*; aula 06 / lab 4). | Medir a fração das amostras geradas cobertas pela variedade das amostras reais em espaço de características, com vizinhança definida conforme a aula 06 parte 2 (k fixo e comum entre modelos). |
| Revocação de variedades ↑ (R) | Cobertura; componente do **MPR**. | Medir a fração das amostras reais cobertas pela variedade das geradas. Usar exatamente o mesmo extrator e a mesma política de vizinhança entre modelos. |
| Aderência à raça ↑ | Avaliar se o condicionamento funciona. | Comparar a raça pedida à classe prevista por um classificador congelado. Reportar taxa por raça, média macro e matriz raça solicitada × raça prevista. Medir também aderência por espécie. |
| Inception Score ↑ | Diagnóstico secundário. | Se houver amostras suficientes, reportar com protocolo fixo. Usa as classes do extrator e não compara diretamente com as imagens reais. |
| Verossimilhança ou ELBO | Diagnóstico da família. | Reportar NLL ou bits/dim no fluxo, com convenções registradas, e ELBO no VAE quando disponível. Apresentar esses valores junto às curvas próprias da arquitetura. |
| Vizinhos mais próximos | Diagnóstico de memorização. | Procurar amostras reais próximas no treino e no teste, em features e com inspeção visual. Mostrar consultas, distâncias e os vizinhos em painéis. Complementar com detecção de duplicatas. |

**Referência real e tamanho amostral.** Se os CSVs copiados confirmarem o split relatado na apresentação, serão aproximadamente 300 originais de teste e 30 por raça, antes de exclusões. Congelar o manifesto real e o número gerado por raça, iguais entre modelos. Fixar a contagem sintética considerando a resolução e o custo do DDPM. Gerar mais amostras reduz parte da variabilidade sintética, mas a referência continua pequena. O FID global será uma comparação interna sob um protocolo fixo e está sujeito a viés de amostra finita e covariância de posto limitado. Registrar a dimensão das features e verificações numéricas. Usar uma comparação real–real entre conjuntos disjuntos como referência de escala, com tamanhos explícitos, sem tratá-la como limite para o gerador. Com cerca de 30 reais por classe, priorizar aderência e painéis por raça. Se calcular FID por raça, apresentá-lo como exploratório.

**Classificador de referência.** A ResNet50 multitarefa anterior é candidata a reaproveitamento como arquitetura. Se houver interesse em reaproveitar os pesos antigos, o Cursor deve verificar quais imagens participaram do ajuste e da seleção daquele classificador, inclusive se foi usado o CSV de k-fold, e confirmar a separação em relação ao teste deste projeto. Avaliar o classificador em imagens reais segmentadas, com acurácia, F1 macro e matriz de confusão. Se houver sobreposição com o teste ou queda relevante de desempenho na validação segmentada, treinar ou ajustar em imagens reais do treino e selecionar em validação. Congelar antes de receber resultados sintéticos e medir o desempenho real no teste final. Aderência automática é uma aproximação e pode refletir erros do classificador. Reportar esses erros junto às confusões dos geradores e inspecionar exemplos representativos. Qualquer extração de features com esse classificador será uma análise de sensibilidade identificada como distância em features de domínio. O FID principal mantém a Inception-v3.

**Critério de conclusão.** Ordenar pelo FID global e interpretar esse ranking em conjunto com aderência e MPR (precisão e revocação de variedades). Caso o líder em FID apresente aderência baixa ou perda de cobertura (revocação de variedades baixa), explicitar o compromisso. Uma conclusão de melhor gerador condicional exige também evidência de que as raças pedidas aparecem nas amostras. Manter as medidas separadas, com direção e unidade documentadas.

## 4. Treinamento, reprodutibilidade e retomada

- **Manifesto da execução.** Registrar commit, hash do manifesto de dados, configuração, versões de bibliotecas e pesos externos, dispositivo, precisão, batch size, orçamento, seeds de treino e avaliação e identificador da execução. Fixar seeds de Python, NumPy e framework, incluindo workers e sampler. Registrar operações e dispositivos sem garantia de determinismo.
- **Checkpoint para retomada.** Salvar estado de pesos, otimizadores, schedulers, precisão mista, EMA quando usada, época, passo global, estado do sampler ou ordem de lotes, geradores aleatórios, histórico persistido e melhor checkpoint. Para GAN, incluir gerador, discriminador e ambos os otimizadores. Para AE, guardar o prior quando ajustado. A estratégia mais simples é retomar de fronteiras de época e repetir a época incompleta desde o checkpoint anterior. Salvar por passo somente se for possível restaurar também a posição de dados e o estado aleatório.
- **Persistência e validação.** Escrever checkpoints de forma atômica, manter o último checkpoint válido separado do melhor checkpoint e salvar estado em intervalo definido. Em interrupção controlada, gravar em um ponto consistente. Na retomada, verificar compatibilidade de configuração e dataset e consolidar logs pelo passo global. Testar em execução curta a retomada após interrupção manual e após encerramento abrupto. Comparar com execução contínua sob o mesmo ambiente e registrar eventuais diferenças.
- **Curvas de treino e validação.** Registrar reconstrução para AE, reconstrução/KL/ELBO para VAE, erro de predição de ruído para DDPM, NLL para fluxo e perdas do gerador e discriminador para GAN. Fixar protocolo de ruído e timestep de validação no DDPM. Para GAN, acompanhar também FID, MPR (precisão e revocação de variedades) e grades geradas periodicamente na validação, pois as perdas adversariais isoladas não medem qualidade. Acrescentar os diagnósticos próprios do EBM após definição.
- **Seleção do checkpoint.** Definir cadência comum de avaliação generativa e regra de seleção em validação antes da rodada final. Proposta inicial de menor FID de validação entre checkpoints elegíveis, com desempate pela aderência. Usar um conjunto fixo de seeds e condições para grades de progresso. Manter o teste reservado até congelar configuração, checkpoints e avaliação.
- **Interpretar ajuste.** Divergência entre treino e validação acompanhada de piora amostral ou vizinhos quase idênticos ao treino indica possível sobreajuste. Desempenho ruim em ambos e amostras pouco plausíveis sugerem subajuste. Alta precisão de variedades com baixa revocação de variedades e grades repetitivas sugerem cobertura limitada ou colapso de modos. Comparar perdas dentro da família e qualidade amostral entre famílias.

## 5. Avaliação final e visualizações

1. Para cada família e repetição de treino, gerar uma quantidade predefinida por raça, com seeds de geração registradas à parte. Guardar todas as amostras válidas do protocolo e contabilizar falhas de geração. Fixar grade visual por seed e raça antes de examinar os resultados.
2. Calcular métricas com uma única rotina, referência real comum e extratores congelados. Preservar métricas por execução e por raça quando aplicável. Reportar tendência central e dispersão entre treinos. Subamostragens ou novas gerações usando o mesmo checkpoint podem medir sensibilidade da métrica, sem aumentar o número de repetições de treino.
3. Produzir grades real × gerado por raça, curvas de treino e validação por família, gráficos de distribuição de FID entre execuções, precisão de variedades × revocação de variedades (MPR), mapa de aderência por raça, matrizes de confusão e painéis dos vizinhos mais próximos. Apresentar tabela de tempo de treino, memória quando mensurável, tempo por imagem e tamanho do modelo. Usar o mesmo dispositivo para comparar custos sempre que viável.
4. Preservar a correspondência entre imagem, modelo, checkpoint, raça solicitada e seed. Marcar montagens selecionadas para ilustrar falhas separadamente das grades fixas.

## 6. Friedman e pós-teste de Nemenyi

**Unidade experimental.** Cada bloco é um índice de repetição com um treino completo de cada configuração congelada. Predefinir a lista de blocos. Cada par bloco–modelo tem uma seed de treino derivada e registrada. Todos usam o mesmo manifesto, protocolo e, dentro do bloco, a mesma lista de raças e sementes de avaliação, com amostradores próprios de cada família. A matriz tem uma linha por bloco e uma coluna por modelo, com **um FID global por célula**. Imagens, épocas, raças e reamostragens do mesmo checkpoint não contam como blocos adicionais. O alvo da inferência é a variabilidade entre execuções neste conjunto de dados fixo.

**Número de blocos.** Proposta de planejar dez repetições completas como ponto de partida, condicionada ao orçamento e à variabilidade medida no piloto. Fixar o número antes da avaliação de teste. Se o orçamento não comportar o desenho, documentar a baixa potência e tratar a inferência como exploratória. Não preencher células ausentes com imputação. Prever uma política comum de retomada e repetição de falhas e registrar exclusões e blocos incompletos.

1. Aplicar Friedman à matriz completa da métrica principal, com postos dentro de cada bloco e postos médios nos empates. A hipótese nula é ausência de diferença sistemática entre os postos das configurações. Adotar nível de 5% como proposta. Para poucos blocos, preferir p-valor por permutação dos rótulos dentro de cada bloco sob a hipótese de permutabilidade, registrando o método, quantidade de permutações e seed quando houver Monte Carlo.
2. Se Friedman rejeitar a hipótese nula, aplicar o pós-teste de **Nemenyi** para comparações entre todos os pares. Entregar postos médios, diferenças de postos, matriz de p-valores ou diferença crítica, e diagrama correspondente quando informativo. Indicar o caráter aproximado do pós-teste com poucos blocos.
3. Junto aos postos, mostrar diferenças pareadas em FID e a dispersão entre execuções. Distinguir diferença estatística de relevância prática. Sem rejeição do teste global, reportar a ausência de evidência suficiente de diferença sob o desenho, sem concluir equivalência.
4. Manter aderência, MPR (precisão e revocação de variedades) e recortes por raça como análises descritivas no protocolo principal. Os testes de duas amostras da aula 06 parte 2 têm outra pergunta, sobre distribuições de imagens, enquanto Friedman compara postos de configurações ao longo dos blocos.

Referência do desenho de comparação por postos: [Demšar, Statistical Comparisons of Classifiers over Multiple Data Sets, JMLR, 2006](https://www.jmlr.org/beta/papers/v7/demsar06a.html). Aqui os blocos são repetições pareadas em um dataset fixo.

## 7. Dados e artefatos para a análise final

| Artefato | Conteúdo necessário |
|---|---|
| Manifestos e auditoria | IDs, rótulos, splits, hashes, máscaras, transformações, exclusões e contagens. |
| Configurações e checkpoints | Identificação de cada execução, seeds, ambiente, último checkpoint retomável e checkpoint selecionado. |
| Logs e amostras | Curvas por passo ou época, tempo, memória quando disponível, imagens geradas e metadados por imagem. |
| Tabelas de avaliação | Uma linha por modelo e bloco para a métrica principal. Tabelas adicionais para métricas secundárias, raça, referência real, tamanho amostral e configuração do extrator. |
| Análise estatística | Matriz usada no teste, postos por bloco, estatística e p-valor de Friedman, resultado de Nemenyi quando aplicável e diferenças pareadas. |
| Figuras e síntese | Curvas, visualizações de amostras e confusões, evidências de fidelidade (precisão de variedades), cobertura (revocação de variedades), aderência, custo e limitações. |

**Ordem de execução.** Validar os arquivos copiados em `data/` → validar segmentação e resolução → rodar pilotos de treino, avaliação e retomada → fechar arquiteturas, orçamento e protocolo estatístico → executar repetições → avaliar checkpoints congelados → consolidar resultados e limitações.

## Materiais de referência

- `/Users/gilcesarf/git/repositories/imd/imd3004-202602/` e seus subdiretórios — referência para o Cursor consultar notebooks, aulas e materiais de apoio durante a implementação.

- `metadata.txt` — inventário das imagens copiadas, esquema dos CSVs, caminhos relativos e listas legadas.

- `Apresentacao-Deep-Learning.pdf` — origem do dataset, recorte experimental, partições relatadas e classificador de referência.
- `04._GANs_1.pdf` e `05._GANs_2.pdf` — treino adversarial, GAN condicional e WGAN-GP.
- `10._AEs.pdf` e `11._VAEs.pdf` — reconstrução, espaço latente, inferência variacional e ELBO.
- `12._DDPM_1.pdf` e `13._DDPM_2.pdf` — difusão direta, processo reverso, objetivo de treino, amostragem e U-Net.
- `15._NFs.pdf` — transformações invertíveis, mudança de variáveis e RealNVP.
- `06._Avaliao_de_Qualidade_em_Modelos_Generativos_1.pdf` e `06._Avaliao_de_Qualidade_em_Modelos_Generativos_2.pdf` — verossimilhança, IS, FID, precisão e revocação de variedades, limitações dos extratores e diagnóstico de memorização.
