# Frozen-Feature Clustering

[English](README.md) · **Português**

[![CI](https://github.com/Giuliohbb/frozen-feature-clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/Giuliohbb/frozen-feature-clustering/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Representação, redução de dimensionalidade ou algoritmo? O que determina a qualidade do clustering sobre features congeladas de modelos pré-treinados, e dá para escolher uma boa configuração sem rótulos?**

> **Status:** a grade completa foi executada e analisada ([resultados](docs/results.md), em inglês). Trabalho final da disciplina *Aprendizado de Máquina Não Supervisionado* da Universidade Federal de Goiás (UFG), nov–dez de 2026.

## Motivação

O clustering de imagens deixou de aprender representação e grupos ao mesmo tempo e passou a agrupar as **features congeladas** de modelos pré-treinados, com o k-means sobre essas features como baseline padrão [1, 2]. Na prática, quem faz clustering toma três decisões: a **representação**, se e como **reduzir a dimensionalidade**, e o **algoritmo de clustering**. Os artigos costumam reportar a melhor combinação *medida com os rótulos*. Num problema não supervisionado de verdade, não há rótulos para fazer essa escolha. Este projeto mede quanto cada decisão pesa e testa se métricas internas, que não usam rótulos, conseguem fazer a escolha por nós.

## Perguntas de pesquisa

As hipóteses foram fixadas na proposta, antes de a grade rodar.

| | Pergunta | Hipótese |
|---|---|---|
| **RQ1** | Quanto da variação na qualidade do clustering é explicado pela representação, pela redução e pelo algoritmo? | A representação explica mais variância do ARI que o algoritmo. |
| **RQ2** | As métricas internas (Silhouette, Davies-Bouldin, Calinski-Harabasz) ordenam as configurações de forma consistente com as externas (ARI, NMI, ACC)? | Sim dentro de uma representação; não entre representações, porque os índices internos dependem da geometria do espaço onde são calculados. |
| **RQ3** | Aplicar UMAP antes do clustering ajuda? Para quais algoritmos? | O ganho de ARI com UMAP é maior para o HDBSCAN que para o k-means [3]. |

## Desenho experimental

Uma grade fatorial completa, com **1.280 execuções** no total:

| Fator | Níveis |
|---|---|
| Conjunto de rótulos | CIFAR-10 (10), CIFAR-100 (20 superclasses e 100 classes), STL-10 (10). Partições oficiais de teste. |
| Representação | Pixels crus (32×32, piso) · ResNet-50 supervisionada no ImageNet (referência, viu rótulos) · DINOv2 ViT-B/14 (autossupervisionado) · CLIP ViT-B/16 (imagem e texto) |
| Redução | Nenhuma · PCA (50) · UMAP (10 dimensões, `n_neighbors` ∈ {15, 50}, inicialização espectral) |
| Algoritmo | k-means · GMM (covariância diagonal) · Ward aglomerativo · HDBSCAN (descobre o k) |
| Seeds | 5 por célula |

**Métricas.** Externas: ARI (principal, corrigida pelo acaso), NMI e acurácia com casamento húngaro. Internas: Silhouette, Davies-Bouldin e Calinski-Harabasz, calculadas no espaço onde o clustering rodou. No HDBSCAN, o ruído conta como um grupo próprio nas métricas externas, e a cobertura (fração de pontos com grupo) é reportada à parte.

**Análises.**
- (A1) Fração da variância do ARI (η²) explicada por cada fator e interação, a partir de uma decomposição de somas de quadrados do fatorial.
- (A2) Kendall τ entre as ordenações interna e externa, mais o *regret* de escolher por uma métrica interna (ARI do melhor menos ARI do escolhido).
- (A3) Variação do ARI causada por cada redução, por algoritmo, com teste de Wilcoxon pareado (HDBSCAN contra k-means).

Cada análise é repetida sem os níveis extremos (pixels crus, HDBSCAN) como checagem de sensibilidade.

A proposta completa está em [`docs/proposal-pt.md`](docs/proposal-pt.md).

## Resultados

Texto completo com tabelas e figuras (em inglês): **[`docs/results.md`](docs/results.md)**.

![ARI médio de cada configuração](docs/results/figures/fig_ari_heatmaps.png)

- **RQ1, condicional.** Com todas as execuções, a representação explica 56–68% da variância do ARI, contra 12–25% do algoritmo e 3–7% da redução. Mas o fator dominante depende dos níveis comparados. Sem os pixels, o algoritmo passa à frente da representação em três dos quatro conjuntos, porque o HDBSCAN sem UMAP desaba. Sem pixels e sem HDBSCAN, o algoritmo explica no máximo 3%. No STL-10, onde todos os modelos pré-treinados já são bons, a redução (39%) explica mais que a representação (24%).
- **RQ2, parcialmente confirmada.** Sem o HDBSCAN, a correlação com o ARI é moderada (τ global de 0,33 a 0,56), mas escolher pela Silhouette perde no máximo 0,07 de ARI em relação à melhor configuração, contra 0,21–0,37 de uma escolha às cegas. O τ dentro de uma representação supera o global em 8 de 12 casos, mas isso quase não afeta a escolha. A falha real é o HDBSCAN: as métricas internas ignoram o ruído e não sabem julgar o número de grupos que ele escolhe. No mesmo espaço, a Silhouette o escolhe em 77% dos casos, com regret de 0,30–0,34, pior que escolher às cegas.
- **RQ3, confirmada com ressalva.** O UMAP aumenta o ARI do HDBSCAN em +0,27 em média, contra +0,05 do k-means. O HDBSCAN ganha mais em 15/16 (UMAP15) e 16/16 (UMAP50) pares de conjunto × representação (Wilcoxon p ≤ 2 × 10⁻⁴). Parte disso é efeito piso: sem redução, o HDBSCAN agrupa só 21% dos pontos. Medido pela fração do que faltava até o ARI máximo, a vantagem cai para 40% contra 14–17% (p ≈ 0,08). PCA para 50 dimensões não ajuda nenhum algoritmo.

Melhor ARI médio por conjunto: CIFAR-10 0,90, CIFAR-100 (20) 0,49, CIFAR-100 (100) 0,65, STL-10 0,96, todos com DINOv2 + UMAP. A tabela congelada de resultados ([`docs/results/grid_runs.parquet`](docs/results/grid_runs.parquet)) reproduz as análises:

```bash
uv run ffc analyze -c configs/grid.yaml --runs docs/results/grid_runs.parquet
```

## Como rodar

Requer [uv](https://docs.astral.sh/uv/) e Python 3.11+.

```bash
git clone https://github.com/Giuliohbb/frozen-feature-clustering.git
cd frozen-feature-clustering

make setup       # dependências principais e de desenvolvimento (só CPU, sem torch)
make check       # lint, checagem de tipos e testes

make setup-gpu   # adiciona torch, torchvision e transformers para extrair features
make smoke       # execução completa em miniatura: CIFAR-10, pixels + DINOv2, 3 mil imagens, 1 seed

make extract     # baixa os conjuntos e guarda em cache as features de todos os encoders (GPU)
make run         # roda a grade completa sobre as features em cache (pode ser retomada)
uv run ffc report -c configs/grid.yaml    # checagem de integridade e tabela-resumo
uv run ffc analyze -c configs/grid.yaml   # análises A1-A3 e figuras -> reports/grid/summary.md
```

O `ffc analyze` se recusa a gerar o relatório de uma grade incompleta (execuções faltando ou com falha), a menos que se passe `--allow-incomplete`; nesse caso, o relatório é marcado como provisório.

Vai rodar num cluster Slurm? Veja [`cluster/lab150/README.md`](cluster/lab150/README.md) (em inglês) para os scripts de job que rodam dentro de um container PyTorch com um venv isolado.

## Como funciona

```
imagens ──► encoder (congelado) ──► cache/<source>/features_<encoder>.npy
                                            │  normalização L2
                                            ▼
                         redução (none | PCA | UMAP)   ◄── uma vez por (source, encoder, redução, seed)
                                            │
                                            ▼
                    clustering (k-means | GMM | Ward | HDBSCAN) ──► métricas ──► results/<exp>/runs.jsonl
```

- **Duas etapas, dois conjuntos de dependências.** A extração de features precisa de torch e de uma GPU; tudo depois dela lê arquivos `.npy` e roda em CPU com scikit-learn e umap-learn. A CI testa a segunda etapa de ponta a ponta com features sintéticas.
- **Retomável e resistente a falhas.** Cada execução acrescenta uma linha JSON (id, métricas, tempos, versões das bibliotecas, e o job do Slurm, a máquina e o processo que a escreveram) a um arquivo exclusivo daquele processo. Rodar de novo pula os ids já concluídos, então a grade sobrevive a interrupções e pode ser estendida sem recomputar nada. Uma célula com falha é registrada como erro em vez de interromper a grade, e o leitor tolera linhas cortadas e escritores duplicados (as duas coisas aconteceram no cluster).
- **Guiado por configuração.** A grade inteira é um arquivo YAML ([`configs/grid.yaml`](configs/grid.yaml)). Adicionar um encoder, uma redução ou um algoritmo significa registrar uma função.

## Estrutura do repositório

```
cluster/lab150/     scripts de job do Slurm para o cluster LAB150 (UFG/CEIA)
configs/            grades do experimento (completa e smoke)
docs/               proposta, texto dos resultados, tabela congelada e figuras
src/ffc/
  config.py         leitura do YAML e expansão da grade
  data.py           registro e carregamento dos conjuntos (partições de teste)
  features.py       encoders congelados e a etapa de extração
  store.py          cache de features e rótulos em disco
  reduce.py         none | PCA | UMAP
  cluster.py        k-means | GMM | Ward | HDBSCAN
  metrics.py        métricas externas e internas
  runner.py         execução retomável da grade
  results.py        arquivos de resultado, deduplicação, relatório de integridade
  analysis.py       A1 decomposição da variância, A2 interna contra externa, A3 efeito da redução
  figures.py        figuras do relatório
  report.py         `ffc analyze`: tabelas, figuras e resumo em Markdown
  cli.py            `ffc extract | run | report | analyze`
tests/              testes unitários e de ponta a ponta (CPU, dados sintéticos)
```

## Reprodutibilidade

- Seeds fixas em todas as etapas aleatórias (solver da PCA, UMAP, k-means, GMM). O UMAP com seed roda em uma única thread, de propósito.
- Só partições oficiais de teste; os rótulos nunca entram na etapa de clustering.
- As versões das bibliotecas ficam registradas em cada linha de resultado; as dependências estão travadas no `uv.lock`.
- Conjuntos de dados, features e arquivos brutos de resultado nunca são versionados (veja o `.gitignore`). A tabela deduplicada por trás dos números publicados é: [`docs/results/grid_runs.parquet`](docs/results/grid_runs.parquet).

## Roteiro

- [x] Pipeline, grade de configuração, métricas, testes e CI
- [x] Extração de features para todos os encoders (RTX 4090)
- [x] Grade completa (1.280 execuções) no cluster LAB150
- [x] Análises A1–A3 e figuras (`ffc analyze`), com checagens de sensibilidade
- [x] Análise da grade real ([resultados](docs/results.md))
- [ ] Texto em formato de artigo e apresentação

## Referências principais

1. Adaloglou et al. *Exploring the Limits of Deep Image Clustering using Pretrained Models.* BMVC 2023.
2. Gadetsky, Jiang, Brbić. *Let Go of Your Labels with Unsupervised Transfer.* ICML 2024.
3. Herrmann et al. *Enhancing cluster analysis via topological manifold learning.* Data Mining and Knowledge Discovery 38, 2024.
4. Kobak, Linderman. *Initialization is critical for preserving global data structure in both t-SNE and UMAP.* Nature Biotechnology 39, 2021.
5. Lause, Berens, Kobak. *The art of seeing the elephant in the room: 2D embeddings of single-cell data do make sense.* PLoS Computational Biology 20, 2024.

Lista completa de referências na [proposta](docs/proposal-pt.md#referências).

## Licença

[MIT](LICENSE) © 2026 Giulio Henrique Borges Basso
