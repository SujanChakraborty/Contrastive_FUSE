"""
benchmark_analysis_extensions.py
---------------------------------
Three self-contained analysis functions extending benchmarking_contrastive_utils.

Usage:
    from benchmarking_contrastive_utils_v4_other_baselines import *
    from benchmark_analysis_extensions import (
        run_noise_sensitivity_study,
        run_embedding_isolation_study,
        run_modularity_gradient_comparison,
    )

All functions follow the same conventions as the main pipeline:
  - accept a dataset_name string or pre-loaded ds/pyg/G objects
  - return a pandas DataFrame of results
  - save CSVs under benchmark_results/
"""

import os
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from benchmarking_contrastive_utils_v4_other_baselines import *

# ============================================================
# 1.  NOISE SENSITIVITY STUDY
# ============================================================

def flip_pair_labels(pairs: np.ndarray, flip_fraction: float, seed: int = 42) -> np.ndarray:
    """
    Randomly flip a fraction of contrastive pair labels (+1 → -1 or -1 → +1).

    Args:
        pairs         : np.ndarray (P, 3) columns = [node_i, node_j, label]
        flip_fraction : fraction in [0, 1) of pairs whose label is flipped
        seed          : random seed for reproducibility

    Returns:
        Noisy copy of pairs array (original array is NOT modified).
    """
    rng = np.random.RandomState(seed)
    noisy = pairs.copy()
    n_flip = int(flip_fraction * len(noisy))
    flip_idx = rng.choice(len(noisy), size=n_flip, replace=False)
    noisy[flip_idx, 2] = -noisy[flip_idx, 2]   # flip +1 ↔ -1
    return noisy


def run_noise_sensitivity_study(
    dataset_name: str,
    embedding_methods: list = None,
    flip_fractions: list = None,
    n_pairs: int = 5000,
    emb_dim: int = 64,
    seed: int = 42,
    device: str = "cpu",
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Noise sensitivity study: measure how embedding quality degrades as pair
    labels are progressively corrupted by random flipping.

    Strategy
    --------
    - Generate a clean train/test pair split once (same split for every noise level).
    - For each (embedding_method, flip_fraction):
        1. Flip `flip_fraction` of *training* pair labels.
        2. Train the embedding on the noisy training pairs.
        3. Evaluate via logistic regression on the *clean* test pairs.
    - Test pairs are never corrupted so we measure embedding quality, not
      tolerance to noisy labels at inference time.

    Args:
        dataset_name      : name accepted by load_dataset()
        embedding_methods : list of method names; defaults to ['fuse', 'deepwalk', 'node2vec']
        flip_fractions    : noise levels; defaults to [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
        n_pairs           : total contrastive pairs to generate
        emb_dim           : embedding dimension
        seed              : master random seed
        device            : 'cpu' or 'cuda'
        verbose           : print progress

    Returns:
        DataFrame with columns:
            dataset, embedding_method, flip_fraction,
            accuracy, f1, runtime_sec
    """
    set_all_seeds(seed)

    if embedding_methods is None:
        embedding_methods = ['fuse', 'deepwalk', 'node2vec']
    if flip_fractions is None:
        flip_fractions = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]

    # --- Load dataset once ---
    ds = load_dataset(dataset_name, seed=seed)
    G, labels, pyg = ds["G"], ds["labels"], ds["pyg"]
    n = len(labels)

    # --- Generate a single clean pair split ---
    pairs_clean = generate_contrastive_pairs(labels, n_pairs=n_pairs, seed=seed, balanced=True)
    train_pairs_clean, test_pairs_clean = split_pairs(pairs_clean, test_size=0.3, seed=seed)

    if verbose:
        print(f"\n[Noise Study] Dataset={dataset_name} | n_pairs={n_pairs} | "
              f"train={len(train_pairs_clean)} | test={len(test_pairs_clean)}")
        print(f"  Embedding methods : {embedding_methods}")
        print(f"  Flip fractions    : {flip_fractions}\n")

    records = []

    for emb_name in embedding_methods:
        for flip_frac in flip_fractions:
            set_all_seeds(seed)

            # --- Corrupt only the training pairs ---
            train_noisy = flip_pair_labels(train_pairs_clean, flip_fraction=flip_frac, seed=seed)

            n_flipped = int(flip_frac * len(train_pairs_clean))
            if verbose:
                print(f"  [{emb_name}] flip_fraction={flip_frac:.2f} "
                      f"(~{n_flipped} labels flipped)")

            start = time.time()
            try:
                # Build embedding with noisy supervision where applicable
                if emb_name.lower() in ('fuse', 'c_fuse', 'contrastive_fuse'):
                    E = contrastive_fuse_embedding(G, train_noisy, k=emb_dim, seed=seed)
                elif emb_name.lower() == 'deepwalk':
                    E = deepwalk_embedding(G, k=emb_dim, seed=seed)
                elif emb_name.lower() == 'node2vec':
                    E = node2vec_embedding(G, k=emb_dim, seed=seed)
                elif emb_name.lower() == 'vgae':
                    E = vgae_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)
                elif emb_name.lower() == 'dgi':
                    E = dgi_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)
                elif emb_name.lower() == 'grace':
                    E = grace_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)
                elif emb_name.lower() == 'random':
                    E = random_embedding(n, k=emb_dim, seed=seed)
                else:
                    raise ValueError(f"Unknown embedding: {emb_name}")

                runtime = time.time() - start

                # --- Evaluate on clean test pairs ---
                gnn_res = evaluate_contrastive_gnn(
                    E,
                    pyg,
                    train_pairs=train_noisy,
                    test_pairs=test_pairs_clean,
                    classifiers=["gcn"],
                    seed=seed,
                    device=device,
                )
                
                perf = gnn_res["gcn"]

                records.append({
                    "dataset": dataset_name,
                    "embedding_method": emb_name,
                    "flip_fraction": flip_frac,
                    "n_flipped": n_flipped,
                    "accuracy": perf["accuracy"],
                    "f1": perf["f1"],
                    "runtime_sec": runtime,
                    "error": None,
                })

                if verbose:
                    print(f"    accuracy={perf['accuracy']:.4f}  f1={perf['f1']:.4f}  "
                          f"time={runtime:.1f}s")

            except Exception as exc:
                records.append({
                    "dataset": dataset_name,
                    "embedding_method": emb_name,
                    "flip_fraction": flip_frac,
                    "n_flipped": n_flipped,
                    "accuracy": None,
                    "f1": None,
                    "runtime_sec": None,
                    "error": str(exc),
                })
                if verbose:
                    print(f"    FAILED: {exc}")

    df = pd.DataFrame(records)
    os.makedirs("benchmark_results", exist_ok=True)
    out_path = f"benchmark_results/noise_sensitivity_{dataset_name}_seed{seed}.csv"
    df.to_csv(out_path, index=False)

    if verbose:
        print(f"\n[Noise Study] Results saved → {out_path}")
        _print_noise_summary(df)

    return df


def _print_noise_summary(df: pd.DataFrame):
    """Print a compact pivot of noise sensitivity results."""
    print("\nNoise Sensitivity Summary (accuracy by method × flip_fraction):")
    valid = df[df["error"].isna() & df["accuracy"].notna()]
    if valid.empty:
        print("  No valid results.")
        return
    pivot = valid.pivot_table(
        index="embedding_method",
        columns="flip_fraction",
        values="accuracy",
        aggfunc="mean",
    )
    print(pivot.round(4).to_string())


# ============================================================
# 2.  EMBEDDING ISOLATION STUDY
# ============================================================

def _make_pair_features(E: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """
    Construct pairwise feature vectors from node embeddings.
    Returns [E[i] || E[j]] for each pair (i, j, *).
    """
    i_idx = pairs[:, 0].astype(int)
    j_idx = pairs[:, 1].astype(int)
    return np.hstack([E[i_idx], E[j_idx]])


def evaluate_linear_probe(
    E: np.ndarray,
    train_pairs: np.ndarray,
    test_pairs: np.ndarray,
    seed: int = 42,
) -> dict:
    """
    Linear (logistic regression) probe — no graph structure, no GNN.
    Treats concatenated pair embeddings as fixed features.
    """
    set_all_seeds(seed)
    X_tr = _make_pair_features(E, train_pairs)
    y_tr = (train_pairs[:, 2] == 1).astype(int)
    X_te = _make_pair_features(E, test_pairs)
    y_te = (test_pairs[:, 2] == 1).astype(int)

    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    return {
        "accuracy": float(accuracy_score(y_te, preds)),
        "f1": float(f1_score(y_te, preds)),
    }


def evaluate_mlp_probe(
    E: np.ndarray,
    train_pairs: np.ndarray,
    test_pairs: np.ndarray,
    hidden_layer_sizes: tuple = (256, 128),
    seed: int = 42,
) -> dict:
    """
    Non-linear MLP probe — deeper head, still no graph structure.
    Isolates whether a richer readout improves things without GNN refinement.
    """
    set_all_seeds(seed)
    X_tr = _make_pair_features(E, train_pairs)
    y_tr = (train_pairs[:, 2] == 1).astype(int)
    X_te = _make_pair_features(E, test_pairs)
    y_te = (test_pairs[:, 2] == 1).astype(int)

    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=500,
        random_state=seed,
        early_stopping=True,
    )
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    return {
        "accuracy": float(accuracy_score(y_te, preds)),
        "f1": float(f1_score(y_te, preds)),
    }


def run_embedding_isolation_study(
    dataset_name: str,
    embedding_methods: list = None,
    n_pairs: int = 5000,
    emb_dim: int = 64,
    seed: int = 42,
    device: str = "cpu",
    run_gnn_classifiers: bool = True,
    inductive: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Isolate the contribution of the learned embedding from downstream GNN refinement.

    For each embedding method, three classifier tiers are evaluated:

        Tier 1  — Linear probe (logistic regression on concatenated embeddings)
                  No graph structure, no learned readout. Pure embedding quality.

        Tier 2  — MLP probe (2-layer MLP on concatenated embeddings)
                  Still no graph structure. Tests whether richer readout helps.

        Tier 3  — GNN-on-top (GCN / GAT / SAGE as in the main benchmark)
                  Uses full graph structure in the readout. Delta over Tier 1/2
                  quantifies the value added by GNN refinement.

    Args:
        dataset_name        : name accepted by load_dataset()
        embedding_methods   : methods to evaluate; defaults to main pipeline list
        n_pairs             : total contrastive pairs
        emb_dim             : embedding dimension
        seed                : master random seed
        device              : 'cpu' or 'cuda'
        run_gnn_classifiers : set False to skip the (slow) GNN tier
        inductive           : passed through to evaluate_contrastive_gnn()
        verbose             : print progress

    Returns:
        DataFrame with columns:
            dataset, embedding_method, classifier_tier, classifier,
            accuracy, f1, runtime_sec
    """
    set_all_seeds(seed)

    if embedding_methods is None:
        embedding_methods = ['random', 'deepwalk', 'node2vec', 'vgae', 'dgi', 'fuse']

    ds = load_dataset(dataset_name, seed=seed)
    G, labels, pyg = ds["G"], ds["labels"], ds["pyg"]
    n = len(labels)

    # --- Pair split (try loading cached, else generate) ---
    try:
        train_pairs, test_pairs, _ = load_pairs(dataset_name, seed, n_pairs)
    except FileNotFoundError:
        pairs = generate_contrastive_pairs(labels, n_pairs=n_pairs, seed=seed, balanced=True)
        train_pairs, test_pairs = split_pairs(pairs, test_size=0.3, seed=seed)
        save_pairs(dataset_name, seed, n_pairs, train_pairs, test_pairs)

    if verbose:
        print(f"\n[Isolation Study] Dataset={dataset_name} | "
              f"train={len(train_pairs)} | test={len(test_pairs)}")
        print(f"  Methods : {embedding_methods}\n")

    records = []

    for emb_name in embedding_methods:
        set_all_seeds(seed)
        if verbose:
            print(f"  [{emb_name}] Computing embedding...")

        start_emb = time.time()
        try:
            if emb_name.lower() in ('fuse', 'c_fuse', 'contrastive_fuse'):
                E = contrastive_fuse_embedding(G, train_pairs, k=emb_dim, seed=seed)
            elif emb_name.lower() == 'deepwalk':
                E = deepwalk_embedding(G, k=emb_dim, seed=seed)
            elif emb_name.lower() == 'node2vec':
                E = node2vec_embedding(G, k=emb_dim, seed=seed)
            elif emb_name.lower() == 'vgae':
                E = vgae_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)
            elif emb_name.lower() == 'dgi':
                E = dgi_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)
            elif emb_name.lower() == 'grace':
                E = grace_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)
            elif emb_name.lower() == 'random':
                E = random_embedding(n, k=emb_dim, seed=seed)
            else:
                raise ValueError(f"Unknown embedding: {emb_name}")

            emb_runtime = time.time() - start_emb

        except Exception as exc:
            if verbose:
                print(f"    Embedding FAILED: {exc}")
            for tier, clf in [
                ("linear_probe", "logistic"),
                ("mlp_probe",    "mlp"),
                ("gnn_on_top",   "gcn"),
                ("gnn_on_top",   "gat"),
                ("gnn_on_top",   "sage"),
            ]:
                records.append({
                    "dataset": dataset_name,
                    "embedding_method": emb_name,
                    "classifier_tier": tier,
                    "classifier": clf,
                    "accuracy": None, "f1": None,
                    "runtime_sec": None, "error": str(exc),
                })
            continue

        # ---------- Tier 1: Linear probe ----------
        try:
            t0 = time.time()
            lp = evaluate_linear_probe(E, train_pairs, test_pairs, seed=seed)
            records.append({
                "dataset": dataset_name,
                "embedding_method": emb_name,
                "classifier_tier": "linear_probe",
                "classifier": "logistic",
                "accuracy": lp["accuracy"],
                "f1": lp["f1"],
                "runtime_sec": emb_runtime + (time.time() - t0),
                "error": None,
            })
            if verbose:
                print(f"    [linear_probe] acc={lp['accuracy']:.4f}  f1={lp['f1']:.4f}")
        except Exception as exc:
            records.append({
                "dataset": dataset_name,
                "embedding_method": emb_name,
                "classifier_tier": "linear_probe",
                "classifier": "logistic",
                "accuracy": None, "f1": None,
                "runtime_sec": None, "error": str(exc),
            })

        # ---------- Tier 2: MLP probe ----------
        try:
            t0 = time.time()
            mp = evaluate_mlp_probe(E, train_pairs, test_pairs, seed=seed)
            records.append({
                "dataset": dataset_name,
                "embedding_method": emb_name,
                "classifier_tier": "mlp_probe",
                "classifier": "mlp",
                "accuracy": mp["accuracy"],
                "f1": mp["f1"],
                "runtime_sec": emb_runtime + (time.time() - t0),
                "error": None,
            })
            if verbose:
                print(f"    [mlp_probe   ] acc={mp['accuracy']:.4f}  f1={mp['f1']:.4f}")
        except Exception as exc:
            records.append({
                "dataset": dataset_name,
                "embedding_method": emb_name,
                "classifier_tier": "mlp_probe",
                "classifier": "mlp",
                "accuracy": None, "f1": None,
                "runtime_sec": None, "error": str(exc),
            })

        # ---------- Tier 3: GNN-on-top ----------
        if run_gnn_classifiers:
            try:
                t0 = time.time()
                gnn_res = evaluate_contrastive_gnn(
                    E, pyg, train_pairs, test_pairs,
                    classifiers=["gcn", "gat", "sage"],
                    seed=seed, device=device, inductive=inductive,
                )
                for clf_name, metrics in gnn_res.items():
                    records.append({
                        "dataset": dataset_name,
                        "embedding_method": emb_name,
                        "classifier_tier": "gnn_on_top",
                        "classifier": clf_name,
                        "accuracy": metrics.get("accuracy"),
                        "f1": metrics.get("f1"),
                        "runtime_sec": emb_runtime + (time.time() - t0),
                        "error": metrics.get("error"),
                    })
                    if verbose:
                        print(f"    [gnn_on_top/{clf_name:4s}] "
                              f"acc={metrics.get('accuracy', 0):.4f}  "
                              f"f1={metrics.get('f1', 0):.4f}")
            except Exception as exc:
                for clf_name in ["gcn", "gat", "sage"]:
                    records.append({
                        "dataset": dataset_name,
                        "embedding_method": emb_name,
                        "classifier_tier": "gnn_on_top",
                        "classifier": clf_name,
                        "accuracy": None, "f1": None,
                        "runtime_sec": None, "error": str(exc),
                    })

    df = pd.DataFrame(records)
    os.makedirs("benchmark_results", exist_ok=True)
    out_path = f"benchmark_results/isolation_study_{dataset_name}_seed{seed}.csv"
    df.to_csv(out_path, index=False)

    if verbose:
        print(f"\n[Isolation Study] Results saved → {out_path}")
        _print_isolation_summary(df)

    return df


def _print_isolation_summary(df: pd.DataFrame):
    """Print a compact table: rows = methods, cols = classifier tiers."""
    print("\nEmbedding Isolation Summary (accuracy):")
    valid = df[df["error"].isna() & df["accuracy"].notna()].copy()
    if valid.empty:
        print("  No valid results.")
        return
    valid["tier_clf"] = valid["classifier_tier"] + "/" + valid["classifier"]
    pivot = valid.pivot_table(
        index="embedding_method",
        columns="tier_clf",
        values="accuracy",
        aggfunc="mean",
    )
    print(pivot.round(4).to_string())


# ============================================================
# 3.  MODULARITY GRADIENT COMPARISON (EXACT vs APPROX)
# ============================================================

def _exact_modularity_gradient(A: sp.csr_matrix, S: np.ndarray) -> np.ndarray:
    """
    Exact modularity gradient:  (1/2m) * (A - k*kT/2m) * S
    where k is the degree vector and m is the number of edges.

    This is O(n^2) in memory and time — only feasible on small/medium graphs.
    """
    n = A.shape[0]
    degrees = np.array(A.sum(axis=1)).flatten()
    m = float(degrees.sum() / 2.0)

    # Dense modularity matrix B = A - k*kT / (2m)
    B = A.toarray() - np.outer(degrees, degrees) / (2.0 * m)
    return (B @ S) / (2.0 * m)


def _approx_modularity_gradient(
    A: sp.csr_matrix,
    S: np.ndarray,
) -> np.ndarray:
    """
    Sparse approximation used by FUSE:
        (1/2m) * (A*S  −  (k / 2m) * (kT * S))

    Replaces the dense O(n^2) outer product with two cheap matrix-vector products.
    O(m) in both time and memory.
    """
    degrees = np.array(A.sum(axis=1)).flatten()
    m = float(degrees.sum() / 2.0)

    neighbor_agg = A @ S                                     # sparse matmul  O(m·k)
    global_correction = (degrees[:, None] / (2.0 * m)) * S.sum(axis=0)[None, :]
    return (neighbor_agg - global_correction) / (2.0 * m)


def _fuse_step(
    A: sp.csr_matrix,
    S: np.ndarray,
    pairs: np.ndarray,
    eta: float,
    lambda_contrast: float,
    use_exact: bool,
) -> np.ndarray:
    """
    Single FUSE gradient step with either exact or approximate modularity gradient.
    """
    n = A.shape[0]
    degrees = np.array(A.sum(axis=1)).flatten()
    m = float(max(A.nnz / 2, 1))

    # Modularity gradient
    if use_exact:
        grad_mod = _exact_modularity_gradient(A, S)
    else:
        grad_mod = _approx_modularity_gradient(A, S)

    # Contrastive gradient (same in both modes)
    i_idx, j_idx, y = pairs[:, 0], pairs[:, 1], pairs[:, 2].astype(np.float64)
    i2 = np.concatenate([i_idx, j_idx])
    j2 = np.concatenate([j_idx, i_idx])
    y2 = np.concatenate([y, y])
    Y = sp.coo_matrix((y2, (i2, j2)), shape=(n, n)).tocsr()

    D_contrast = np.array(np.abs(Y).sum(axis=1)).flatten()
    D_contrast = np.maximum(D_contrast, 1e-12)
    D_inv_sqrt = sp.diags(1.0 / np.sqrt(D_contrast))
    L_contrast = sp.eye(n) - D_inv_sqrt @ Y @ D_inv_sqrt
    grad_con = -(L_contrast @ S) / max(1, n)

    grad_total = grad_mod + lambda_contrast * grad_con
    S_new = S + eta * grad_total
    norms = np.maximum(np.linalg.norm(S_new, axis=1, keepdims=True), 1e-12)
    return S_new / norms


def run_modularity_gradient_comparison(
    dataset_name: str,
    iterations: int = 200,
    n_pairs: int = 5000,
    emb_dim: int = 64,
    eta: float = 1e5,
    lambda_contrast: float = 0.75,
    seed: int = 42,
    verbose: bool = True,
    max_exact_nodes: int = 5000,
) -> pd.DataFrame:
    """
    Compare exact vs approximate modularity gradient on a medium-scale graph.

    Runs the FUSE optimisation loop twice — once with the exact O(n^2) modularity
    matrix and once with the sparse O(m) approximation — then records:
        • wall-clock time per iteration (avg over `iterations`)
        • total wall-clock time
        • contrastive pair accuracy and F1 at convergence
        • gradient agreement: cosine similarity between exact and approx gradients
          at the first iteration (before S diverges)

    Safety guard: if the graph has > `max_exact_nodes` nodes the exact method
    is skipped and a warning is printed (dense B would exceed memory).

    Args:
        dataset_name     : name accepted by load_dataset()
        iterations       : optimisation steps for each variant
        n_pairs          : total contrastive pairs
        emb_dim          : embedding dimension k
        eta              : learning rate
        lambda_contrast  : contrastive loss weight
        seed             : master random seed
        verbose          : print progress
        max_exact_nodes  : skip exact computation beyond this node count

    Returns:
        DataFrame with columns:
            dataset, variant, n_nodes, n_edges, iterations,
            total_time_sec, avg_time_per_iter_sec,
            accuracy, f1,
            grad_cosine_similarity  (NaN for approx row)
    """
    set_all_seeds(seed)

    ds = load_dataset(dataset_name, seed=seed)
    G, labels, pyg = ds["G"], ds["labels"], ds["pyg"]
    A = ds["A"].tocsr()
    n = A.shape[0]
    m_edges = G.number_of_edges()

    if verbose:
        print(f"\n[Modularity Comparison] Dataset={dataset_name} | "
              f"nodes={n} | edges={m_edges}")

    # --- Shared pair split ---
    try:
        train_pairs, test_pairs, _ = load_pairs(dataset_name, seed, n_pairs)
    except FileNotFoundError:
        pairs = generate_contrastive_pairs(labels, n_pairs=n_pairs, seed=seed, balanced=True)
        train_pairs, test_pairs = split_pairs(pairs, test_size=0.3, seed=seed)
        save_pairs(dataset_name, seed, n_pairs, train_pairs, test_pairs)

    # --- Shared random init (identical for both variants) ---
    rng = np.random.RandomState(seed)
    S_init, _ = np.linalg.qr(rng.randn(n, emb_dim))

    records = []

    # ----------------------------------------------------------------
    # Helper: run the optimisation loop for a given variant
    # ----------------------------------------------------------------
    # def _run_variant(variant_name: str, use_exact: bool):
    #     set_all_seeds(seed)
    #     S = S_init.copy()

    #     iter_times = []
    #     for it in range(iterations):
    #         t0 = time.time()
    #         S = _fuse_step(A, S, train_pairs, eta, lambda_contrast, use_exact)
    #         iter_times.append(time.time() - t0)
    #         if verbose and (it + 1) % max(1, iterations // 5) == 0:
    #             print(f"  [{variant_name}] iter {it+1}/{iterations} | "
    #                   f"avg_iter={np.mean(iter_times):.4f}s")

    #     total_time = sum(iter_times)
    #     avg_time = np.mean(iter_times)

    #     # Evaluate
    #     perf = evaluate_contrastive_embeddings(
    #         S, train_pairs=train_pairs, test_pairs=test_pairs, seed=seed
    #     )

    #     return S, total_time, avg_time, perf
    def _run_variant(variant_name: str, use_exact: bool):
        set_all_seeds(seed)
        S = S_init.copy()
    
        iter_times = []
        for it in range(iterations):
            t0 = time.time()
            S = _fuse_step(A, S, train_pairs, eta, lambda_contrast, use_exact)
            iter_times.append(time.time() - t0)
    
            if verbose and (it + 1) % max(1, iterations // 5) == 0:
                print(f"  [{variant_name}] iter {it+1}/{iterations} | "
                      f"avg_iter={np.mean(iter_times):.4f}s")
    
        total_time = sum(iter_times)
        avg_time = np.mean(iter_times)
    
        # GCN evaluation
        perf_all = evaluate_contrastive_gnn(
            E=S,
            pyg_data=pyg,
            train_pairs=train_pairs,
            test_pairs=test_pairs,
            classifiers=['gcn'],
            seed=seed,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            inductive=False
        )
    
        perf = perf_all["gcn"]  # simplify downstream usage
    
        return S, total_time, avg_time, perf

    # ----------------------------------------------------------------
    # Gradient agreement (cosine sim between exact and approx at iter 0)
    # ----------------------------------------------------------------
    grad_cos_sim = float("nan")
    can_run_exact = (n <= max_exact_nodes)

    if can_run_exact:
        g_exact = _exact_modularity_gradient(A, S_init)
        g_approx = _approx_modularity_gradient(A, S_init)
        # Flatten and compute cosine similarity
        gE = g_exact.flatten()
        gA = g_approx.flatten()
        denom = (np.linalg.norm(gE) * np.linalg.norm(gA))
        grad_cos_sim = float(np.dot(gE, gA) / denom) if denom > 1e-12 else float("nan")
        if verbose:
            print(f"  Gradient cosine similarity (iter 0): {grad_cos_sim:.6f}")

    else:
        if verbose:
            print(f"  [WARNING] Graph has {n} nodes > {max_exact_nodes}. "
                  f"Skipping exact method (memory guard). "
                  f"Only approximate results will be recorded.")

    # ----------------------------------------------------------------
    # Run approximate (always)
    # ----------------------------------------------------------------
    if verbose:
        print(f"\n  Running APPROX variant ...")
    S_approx, t_approx, avg_approx, perf_approx = _run_variant("APPROX", use_exact=False)

    records.append({
        "dataset": dataset_name,
        "variant": "approx",
        "n_nodes": n,
        "n_edges": m_edges,
        "iterations": iterations,
        "total_time_sec": round(t_approx, 4),
        "avg_time_per_iter_sec": round(avg_approx, 6),
        "accuracy": perf_approx["accuracy"],
        "f1": perf_approx["f1"],
        "grad_cosine_similarity": float("nan"),  # reference is approx itself
    })

    # ----------------------------------------------------------------
    # Run exact (only if safe)
    # ----------------------------------------------------------------
    if can_run_exact:
        if verbose:
            print(f"\n  Running EXACT variant ...")
        S_exact, t_exact, avg_exact, perf_exact = _run_variant("EXACT", use_exact=True)

        records.append({
            "dataset": dataset_name,
            "variant": "exact",
            "n_nodes": n,
            "n_edges": m_edges,
            "iterations": iterations,
            "total_time_sec": round(t_exact, 4),
            "avg_time_per_iter_sec": round(avg_exact, 6),
            "accuracy": perf_exact["accuracy"],
            "f1": perf_exact["f1"],
            "grad_cosine_similarity": grad_cos_sim,
        })

        # Speed-up ratio
        speedup = t_exact / max(t_approx, 1e-9)
        if verbose:
            print(f"\n  Speed-up (exact / approx): {speedup:.2f}×")
            print(f"  Accuracy delta (exact - approx): "
                  f"{perf_exact['accuracy'] - perf_approx['accuracy']:+.4f}")
    else:
        # Record a placeholder row for exact with a note
        records.append({
            "dataset": dataset_name,
            "variant": "exact",
            "n_nodes": n,
            "n_edges": m_edges,
            "iterations": iterations,
            "total_time_sec": float("nan"),
            "avg_time_per_iter_sec": float("nan"),
            "accuracy": float("nan"),
            "f1": float("nan"),
            "grad_cosine_similarity": float("nan"),
        })

    df = pd.DataFrame(records)
    os.makedirs("benchmark_results", exist_ok=True)
    out_path = (
        f"benchmark_results/modularity_comparison_{dataset_name}_seed{seed}.csv"
    )
    df.to_csv(out_path, index=False)

    if verbose:
        print(f"\n[Modularity Comparison] Results saved → {out_path}")
        print(df.to_string(index=False))

    return df


# ============================================================
# Convenience: run all three studies for a given dataset
# ============================================================

def run_all_analysis_studies(
    dataset_name: str = "cora",
    seed: int = 42,
    n_pairs: int = 5000,
    emb_dim: int = 64,
    device: str = "cpu",
    embedding_methods: list = None,
    verbose: bool = True,
) -> dict:
    """
    Run all three analysis studies for a single dataset and return results.

    Returns:
        {
            "noise":      DataFrame from run_noise_sensitivity_study(),
            "isolation":  DataFrame from run_embedding_isolation_study(),
            "modularity": DataFrame from run_modularity_gradient_comparison(),
        }
    """
    if embedding_methods is None:
        embedding_methods = ['fuse', 'deepwalk', 'node2vec']

    print(f"\n{'='*70}")
    print(f" Running ALL analysis studies | dataset={dataset_name} | seed={seed}")
    print(f"{'='*70}\n")

    noise_df = run_noise_sensitivity_study(
        dataset_name=dataset_name,
        embedding_methods=embedding_methods,
        n_pairs=n_pairs,
        emb_dim=emb_dim,
        seed=seed,
        device=device,
        verbose=verbose,
    )

    isolation_df = run_embedding_isolation_study(
        dataset_name=dataset_name,
        embedding_methods=embedding_methods,
        n_pairs=n_pairs,
        emb_dim=emb_dim,
        seed=seed,
        device=device,
        run_gnn_classifiers=True,
        verbose=verbose,
    )

    modularity_df = run_modularity_gradient_comparison(
        dataset_name=dataset_name,
        n_pairs=n_pairs,
        emb_dim=emb_dim,
        seed=seed,
        verbose=verbose,
    )

    return {
        "noise": noise_df,
        "isolation": isolation_df,
        "modularity": modularity_df,
    }
