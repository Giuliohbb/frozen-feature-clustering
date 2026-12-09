# Frozen-Feature Clustering

**English** · [Português](README.pt-BR.md)

[![CI](https://github.com/Giuliohbb/frozen-feature-clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/Giuliohbb/frozen-feature-clustering/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Representation, dimensionality reduction or algorithm? What drives clustering quality on frozen pretrained features, and can we pick a good configuration without labels?**

> **Status:** the full grid has been run and analysed ([results](docs/results.md)); the paper-style write-up is in progress. Final project for *Unsupervised Machine Learning* at the Universidade Federal de Goiás (UFG), Nov–Dec 2026.

## Motivation

Image clustering has moved from learning representations and clusters jointly to clustering the **frozen features** of pretrained models, with k-means on top of those features as the standard baseline [1, 2]. In practice, whoever clusters data makes three choices: the **representation**, whether and how to **reduce dimensionality**, and the **clustering algorithm**. Papers usually report the best combination *as measured with labels*. In a real unsupervised problem there are no labels to make that choice. This project measures how much each choice matters and tests whether label-free (internal) metrics can make it for us.

## Research questions

| | Question | Hypothesis |
|---|---|---|
| **RQ1** | How much of the variation in clustering quality is explained by representation, reduction and algorithm? | Representation explains more ARI variance than the algorithm. |
| **RQ2** | Do internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz) rank configurations consistently with external ones (ARI, NMI, ACC)? | Yes within a representation; no across representations, because internal indices depend on the geometry of the space they are computed in. |
| **RQ3** | Does UMAP before clustering help, and for which algorithms? | The ARI gain from UMAP is larger for HDBSCAN than for k-means [3]. |

## Experimental design

A full factorial grid, **1,280 runs** in total:

| Factor | Levels |
|---|---|
| Label set | CIFAR-10 (10), CIFAR-100 (20 superclasses and 100 classes), STL-10 (10). Official test splits. |
| Representation | Raw pixels (32×32, lower bound) · ResNet-50 supervised on ImageNet (reference, saw labels) · DINOv2 ViT-B/14 (self-supervised) · CLIP ViT-B/16 (image-text) |
| Reduction | None · PCA (50) · UMAP (10-d, `n_neighbors` ∈ {15, 50}, spectral init) |
| Algorithm | k-means · GMM (diagonal) · Ward agglomerative · HDBSCAN (infers k) |
| Seeds | 5 per cell |

**Metrics.** External: ARI (primary, chance-corrected), NMI, Hungarian accuracy. Internal: Silhouette, Davies-Bouldin, Calinski-Harabasz, computed in the space where clustering ran. For HDBSCAN, noise is its own group in external metrics and coverage is reported separately.

**Analyses.**
- (A1) Share of ARI variance (η²) per factor and interaction, from a sum-of-squares decomposition of the factorial.
- (A2) Kendall's τ between internal and external rankings, plus the *regret* of choosing by an internal metric.
- (A3) ARI change from each reduction per algorithm, with a paired Wilcoxon test (HDBSCAN vs k-means).

Each analysis is repeated without the extreme levels (raw pixels, HDBSCAN) as a sensitivity check.

The full proposal (in Portuguese) is in [`docs/proposal-pt.md`](docs/proposal-pt.md).

## Results

Full write-up with tables and figures: **[`docs/results.md`](docs/results.md)**.

![Mean ARI for every configuration](docs/results/figures/fig_ari_heatmaps.png)

- **RQ1, supported with a caveat.** The representation explains 56–68% of ARI variance, against 12–25% for the algorithm and 3–7% for the reduction. Without raw pixels and HDBSCAN, the algorithm drops to ≤ 3%. On STL-10, where all pretrained models are already good, the reduction (39%) explains more than the representation (24%).
- **RQ2, not supported as stated.** Among k-means, GMM and Ward, every internal metric picks a configuration within 0.07 ARI of the best, versus 0.21–0.37 for a blind pick, *across* representations too. The real failure mode is HDBSCAN: internal metrics ignore its noise points and often prefer it, losing up to 0.30 ARI.
- **RQ3, supported.** UMAP raises HDBSCAN's ARI by +0.27 on average, against +0.05 for k-means. HDBSCAN gains more in 15/16 (UMAP15) and 16/16 (UMAP50) dataset × representation pairs (Wilcoxon p ≤ 2 × 10⁻⁴). PCA to 50 dimensions helps no algorithm.

Best mean ARI per dataset: CIFAR-10 0.90, CIFAR-100 (20) 0.49, CIFAR-100 (100) 0.65, STL-10 0.96, all with DINOv2 + UMAP. The frozen results table ([`docs/results/grid_runs.parquet`](docs/results/grid_runs.parquet)) reproduces every number:

```bash
uv run ffc analyze -c configs/grid.yaml --runs docs/results/grid_runs.parquet
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
git clone https://github.com/Giuliohbb/frozen-feature-clustering.git
cd frozen-feature-clustering

make setup       # core + dev dependencies (CPU only, no torch)
make check       # lint, type check, tests

make setup-gpu   # adds torch, torchvision and transformers for feature extraction
make smoke       # small end-to-end run: CIFAR-10, pixels + DINOv2, 3k images, 1 seed

make extract     # download datasets, cache features for all encoders (GPU)
make run         # run the full grid on cached features (resumable)
uv run ffc report -c configs/grid.yaml    # integrity check + quick summary table
uv run ffc analyze -c configs/grid.yaml   # analyses A1-A3, figures -> reports/grid/summary.md
```

`ffc analyze` refuses to report on an incomplete grid (missing or failed runs) unless
`--allow-incomplete` is passed, in which case the report is marked provisional.

Running on a Slurm cluster? See [`cluster/lab150/README.md`](cluster/lab150/README.md) for job scripts that run inside a PyTorch container with an isolated venv.

## How it works

```
images ──► encoder (frozen) ──► cache/<source>/features_<encoder>.npy
                                        │  L2-normalize
                                        ▼
                     reduce (none | PCA | UMAP)   ◄── once per (source, encoder, reducer, seed)
                                        │
                                        ▼
                cluster (k-means | GMM | Ward | HDBSCAN) ──► metrics ──► results/<exp>/runs.jsonl
```

- **Two stages, two dependency sets.** Feature extraction needs torch and a GPU; everything after it reads `.npy` files and runs on CPU with scikit-learn and umap-learn. CI tests the second stage end to end on synthetic features.
- **Resumable and crash-safe.** Every run appends one JSON line (id, metrics, timings, library versions, and the Slurm job, host and process that wrote it) to a file owned by that process. Re-running skips finished ids, so the grid survives interruptions and can be extended without recomputation. A failing cell is recorded as an error instead of stopping the grid, and the reader tolerates torn lines and duplicate writers (both happened on the cluster).
- **Config-driven.** The whole grid is a YAML file ([`configs/grid.yaml`](configs/grid.yaml)). Adding an encoder, reducer or clusterer means registering one function.

## Repository layout

```
cluster/lab150/     Slurm job scripts for the UFG/CEIA LAB150 cluster
configs/            experiment grids (full and smoke)
docs/               proposal, results write-up, frozen results table and figures
src/ffc/
  config.py         YAML loading and grid expansion
  data.py           dataset registry and loaders (test splits)
  features.py       frozen encoders and the extraction stage
  store.py          on-disk feature/label cache
  reduce.py         none | PCA | UMAP
  cluster.py        k-means | GMM | Ward | HDBSCAN
  metrics.py        external and internal metrics
  runner.py         resumable grid execution
  results.py        result files, deduplication, integrity report
  analysis.py       A1 variance decomposition, A2 internal vs external, A3 reducer effect
  figures.py        report figures
  report.py         `ffc analyze`: tables, figures, Markdown summary
  cli.py            `ffc extract | run | report | analyze`
tests/              unit and end-to-end tests (CPU, synthetic data)
```

## Reproducibility

- Fixed seeds for every stochastic step (PCA solver, UMAP, k-means, GMM). Seeded UMAP runs single-threaded by design.
- Official test splits only; labels never touch the clustering stage.
- Library versions are recorded in every result row; dependencies are locked in `uv.lock`.
- Datasets, features and raw result files are never committed (see `.gitignore`). The deduplicated results table behind the published numbers is: [`docs/results/grid_runs.parquet`](docs/results/grid_runs.parquet).

## Roadmap

- [x] Pipeline, configuration grid, metrics, tests and CI
- [x] Feature extraction for all encoders (RTX 4090)
- [x] Full grid (1,280 runs) on the LAB150 cluster
- [x] Analyses A1–A3 and figures (`ffc analyze`), with sensitivity checks
- [x] Analysis of the real grid ([results](docs/results.md))
- [ ] Paper-style write-up and presentation

## Key references

1. Adaloglou et al. *Exploring the Limits of Deep Image Clustering using Pretrained Models.* BMVC 2023.
2. Gadetsky, Jiang, Brbić. *Let Go of Your Labels with Unsupervised Transfer.* ICML 2024.
3. Herrmann et al. *Enhancing cluster analysis via topological manifold learning.* Data Mining and Knowledge Discovery 38, 2024.
4. Kobak, Linderman. *Initialization is critical for preserving global data structure in both t-SNE and UMAP.* Nature Biotechnology 39, 2021.
5. Lause, Berens, Kobak. *The art of seeing the elephant in the room: 2D embeddings of single-cell data do make sense.* PLoS Computational Biology 20, 2024.

Full reference list in the [proposal](docs/proposal-pt.md#referências).

## License

[MIT](LICENSE) © 2026 Giulio Henrique Borges Basso
