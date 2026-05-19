# Contrastive FUSE

**Fast and Featureless Node Representation Learning with Partial Pairwise Supervision**

*Sujan Chakraborty · Saptarshi Bej*  
School of Data Science, Indian Institute of Science Education and Research (IISER) Thiruvananthapuram

---

## Overview

**Contrastive FUSE** is a fast, scalable framework for node representation learning in graphs where:
- Node features are **absent or unreliable**
- Supervision is available only as **partial pairwise labels** (pairs of nodes known to be similar or dissimilar)

Rather than relying on deep encoders or data augmentation, Contrastive FUSE directly optimizes a unified spectral objective that combines:
1. A **modularity-inspired structural term** — capturing community-level graph organization
2. A **signed, normalized contrastive Laplacian** — enforcing pairwise similarity/dissimilarity constraints

This yields discriminative node embeddings through efficient iterative gradient ascent, making it suitable for million-edge graphs.

---

## Why Contrastive FUSE?

Many real-world graphs are featureless by nature: protein–protein interaction networks, drug–target interaction graphs, implicit-feedback recommendation systems, and privacy-constrained social or healthcare networks all require structure-only learning. Existing contrastive graph learning methods (DGI, GRACE, SGCL, etc.) rely on node features and/or augmentation strategies that are ill-defined in this setting and incur high computational cost.

Contrastive FUSE addresses this gap with:
- **No node features required** — learning purely from graph structure and pairwise constraints
- **No deep encoders or augmentations** — simple, interpretable iterative updates
- **Scalability** — O((|E| + P)k) per iteration, tractable on OGBN-Products (2.4M nodes, 62M edges)
- **Strong performance** — competitive or superior to state-of-the-art on 7 benchmark datasets

---

## Method

### Objective

The Contrastive FUSE objective is:

```
J(S) = Tr(S⊤ B̃ S) − λ Tr(S⊤ Lc S)
```

where:
- `S ∈ ℝⁿˣᵏ` is the node embedding matrix
- `B̃ = A − d1⊤ / 2m` is the approximated modularity matrix
- `Lc = I − Dc^{-1/2} Y Dc^{-1/2}` is the signed contrastive Laplacian
- `Y ∈ {-1, 0, +1}ⁿˣⁿ` encodes pairwise supervision (+1 same class, -1 different class)
- `λ > 0` controls the strength of contrastive supervision

### Algorithm

```
Input:  Adjacency matrix A, degree vector d, pairwise label matrix Y,
        embedding dim k, learning rate η, contrastive weight λ, iterations T
Output: Node embedding matrix S ∈ ℝⁿˣᵏ

1.  Construct B̃ ← A − d1⊤ / 2m
2.  Construct Lc ← I − Dc^{-1/2} Y Dc^{-1/2}
3.  Initialize S with random unit-norm rows
4.  for t = 1 to T:
        Gmod ← B̃ S                         # structural gradient
        Gcon ← −Lc S                        # contrastive gradient
        G    ← Gmod + λ Gcon               # combined gradient
        S̃    ← S + η G                     # ascent step
        Si   ← S̃i / ‖S̃i‖₂  ∀i            # row-wise projection
5.  return S
```

### Adaptive Scaling

To ensure stability across varying numbers of pairs and graph densities:

```
p* = max(0.25, 5000 / P)       # pair scaling
d* = 1 / √d̄                    # density scaling

η = η_scaled · p* · d*
λ = λ_scaled · p* / d*
```

Default scaled parameters: `η_scaled = 1e5`, `λ_scaled = 0.75` (medium-scale); `η_scaled = 1e6`, `λ_scaled = 0.5` (OGBN-ArXiv/Products).

---

## Results Summary

### Classification Performance (Medium-Scale Datasets)

Averaged across Cora, CiteSeer, PubMed, WikiCS, Amazon Photo (best or 2nd-best in **bold**):

| Embedding | Logistic Acc | GAT Acc | GCN Acc | GraphSAGE Acc |
|-----------|:---:|:---:|:---:|:---:|
| **ContFUSE** | **0.505** | **0.762** | **0.751** | **0.758** |
| DeepWalk | 0.498 | 0.759 | 0.749 | 0.739 |
| Node2Vec | 0.496 | 0.756 | 0.747 | 0.732 |
| GRACE | 0.499 | 0.586 | 0.591 | 0.597 |
| SGCL | 0.499 | 0.620 | 0.618 | 0.618 |
| VGAE | 0.499 | 0.729 | 0.723 | 0.703 |
| MVGRL | 0.502 | 0.523 | 0.518 | 0.516 |

### Runtime Comparison (Medium-Scale)

| Embedding | Runtime (s) |
|-----------|:-----------:|
| **ContFUSE** | **14.16 ± 0.29** |
| DGI | 8.39 ± 0.22 |
| CCA-SSG | 24.12 ± 0.09 |
| COLES | 46.51 ± 0.69 |
| VGAE | 95.62 ± 2.44 |
| SGCL | 91.05 ± 0.62 |
| GRACE | 309.25 ± 4.87 |
| MVGRL | 9822.58 ± 49.78 |

### Scalability (OGBN-ArXiv)

ContFUSE is **~13–14× faster** than DeepWalk and Node2Vec with only a 3–4% accuracy trade-off. Several baselines (COLES, MVGRL, GRACE, SGCL) fail due to memory constraints.

### Gradient Approximation (Cora)

| Pairs | Exact Acc | Approx Acc | Speedup |
|-------|:---------:|:----------:|:-------:|
| 50K | 0.8055 | 0.8041 | **37.6×** |
| 100K | 0.7986 | 0.8003 | **39.5×** |
| 500K | 0.7998 | 0.8009 | **23.2×** |

Cosine similarity between exact and approximate gradients at initialization: **0.995**

---

## Repository Structure

```
ContrastiveFUSE/
├── ContrastiveFUSE           # Main YAML configuration / source
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── Experiments/              # Main classification experiments
│   ├── ContrastiveFUSE.py    # Python source (load first)
│   └── *.ipynb               # Jupyter notebooks (run sequentially)
├── Ablation_study/           # Ablation: modularity-only (λ=0) baseline
│   ├── *.py                  # Source files (small–medium datasets + ArXiv)
│   └── *.ipynb
├── Scalability_analysis/     # OGBN-ArXiv and OGBN-Products experiments
│   ├── *.py                  # Source files (ArXiv + Products)
│   └── *.ipynb
├── Sensitivity_analysis/     # Hyperparameter sensitivity experiments
│   ├── *.py                  # Source files (small–medium + ArXiv)
│   └── *.ipynb
├── Noise_Sensitivity_Analysis/   # Label-flip noise robustness study
├── Exact_vs_Approximate_Gradient_Analysis/  # Gradient comparison (Cora)
└── Additional_Baselines/     # Extra baseline comparisons
```

---

## Installation

### Requirements

```bash
pip install -r requirements.txt
```

Key dependencies include PyTorch, PyTorch Geometric, scikit-learn, NumPy, SciPy, and Jupyter. See `requirements.txt` for the exact versions.

### Environment

Python 3.8+ is recommended. A conda environment is suggested for reproducibility:

```bash
conda create -n contrastivefuse python=3.9
conda activate contrastivefuse
pip install -r requirements.txt
jupyter notebook
```

---

## Reproducing Results


Follow the instructions below for each experiment type. **In every case, load the Python source file before running the notebook.**

### 1. Main Classification Experiments

Reproduces Table 2 (medium-scale) and Table 3 (OGBN-ArXiv): accuracy and Macro-F1 across Logistic Regression, GCN, GAT, and GraphSAGE classifiers for varying numbers of contrastive pairs (50K, 100K, 500K).

```
Experiments/
  └── Load ContrastiveFUSE.py first, then run .ipynb sequentially
```

### 2. Ablation Study

Reproduces Tables 7–8: performance of the modularity-only variant (λ = 0) vs. the full Contrastive FUSE model on medium-scale datasets and OGBN-ArXiv.

```
Ablation_study/
  └── Load the small-to-medium .py source, then the ArXiv .py source
      Run corresponding .ipynb files sequentially
```

### 3. Scalability Analysis

Reproduces Tables 4–5 and 14: runtime comparisons on medium-scale datasets, OGBN-ArXiv, and OGBN-Products.

```
Scalability_analysis/
  └── Load the ArXiv .py source, then the Products .py source
      Run corresponding .ipynb files sequentially
```

### 4. Sensitivity Analysis

Reproduces Table 9 (a)–(c): hyperparameter sensitivity across pair counts (50K / 100K / 500K) for all datasets including OGBN-ArXiv.

```
Sensitivity_analysis/
  └── Load the small-to-medium .py source, then the ArXiv .py source
      Run corresponding .ipynb files sequentially
```

### 5. Noise Sensitivity Study

Reproduces Tables 10–13: accuracy under label-flip noise (0%–40%) on Cora (50K, 100K, 500K pairs) and OGBN-ArXiv.

```
Noise_Sensitivity_Analysis/
  └── Run the corresponding .ipynb files sequentially
```

### 6. Exact vs. Approximate Gradient Analysis

Reproduces Table 15: speed–quality trade-off between the exact and approximate modularity gradients on Cora, along with the cosine similarity validation.

```
Exact_vs_Approximate_Gradient_Analysis/
  └── Run the corresponding .ipynb files sequentially
```

---

## Datasets

| Dataset | Nodes | Edges | Classes |
|---------|------:|------:|:-------:|
| Cora | 2,708 | 5,429 | 7 |
| CiteSeer | 3,327 | 9,104 | 6 |
| PubMed | 19,717 | 44,338 | 3 |
| WikiCS | 11,701 | 216,123 | 10 |
| Amazon Photo | 7,487 | 119,043 | 8 |
| OGBN-ArXiv | 169,343 | 1,166,243 | 40 |
| OGBN-Products | 2,449,029 | 61,859,140 | 47 |

Cora, CiteSeer, PubMed, WikiCS, and Amazon Photo are downloaded automatically via PyTorch Geometric. OGBN-ArXiv and OGBN-Products are downloaded via the OGB package.

---

## Pairwise Supervision Protocol

Contrastive pairs are constructed from node class labels:

- **Positive pairs** `P⁺`: node pairs `(i, j)` with the same class label (`yᵢⱼ = +1`)
- **Negative pairs** `P⁻`: node pairs `(i, j)` with different class labels (`yᵢⱼ = −1`)
- **Balanced sampling**: `|P⁺| ≈ |P⁻| ≈ P/2`
- Pairs are sampled **uniformly at random** (with replacement for small classes)
- Pair labels are derived **solely from node labels**, not from structural proximity

Experiments use P ∈ {50,000; 100,000; 500,000} pairs. Results are averaged over 5 runs with a fixed random seed.

---

## Theoretical Guarantees

The paper provides three formal results:

1. **Theorem 1 (L-Smoothness)**: The Contrastive FUSE objective is L-smooth with Lipschitz constant `L = 2‖B̃ − λLc‖₂`, guaranteeing convergence of projected gradient ascent.

2. **Theorem 2 (Directional Stability)**: The cosine similarity between the exact and approximate modularity gradients is bounded as:
   ```
   cos(G_true, G_approx) ≥ 1 − O(1/√m + n/(‖d‖₂√m))
   ```
   This is positive for all sufficiently large m, establishing that the approximation preserves the optimization direction.

3. **Theorem 3 (Edge Lower Bound)**: A sufficient condition on the number of edges `m` under which the directional stability bound is nonnegative, satisfied with wide margin by all benchmark datasets (required `mmin` is in the hundreds, actual graphs have 10³–10⁶ edges).

---

## Time Complexity

Per-iteration complexity: **O((|E| + P) · k)**

Over T iterations: **O(T · (|E| + P) · k)**

where `|E|` = number of edges, `P` = number of labeled pairs, `k` = embedding dimension, `T` = number of iterations.

---

## Contact

- **Sujan Chakraborty** — sujan24@iisertvm.ac.in  
- **Saptarshi Bej** (Corresponding) — sbej7042@iisertvm.ac.in  
School of Data Science, IISER Thiruvananthapuram, Kerala 695551, India
