"""
benchmarking_contrastive_utils.py
---------------------------------
Contrastive-learning benchmarking pipeline for graph embeddings.
- Uses pairwise supervision (+1 same class, -1 different)
- Compatible with Node2Vec, DeepWalk, VGAE, DGI, FUSE, and C_FUSE
- Node features are not used for the embedding learners (where appropriate)
- FULLY REPRODUCIBLE VERSION with comprehensive seeding
"""

import os
import pandas as pd
import time
import random
import numpy as np
import networkx as nx
import scipy.sparse as sp
from tqdm import tqdm
from scipy.sparse import csr_matrix, coo_matrix
from itertools import product
from torch_geometric.datasets import Planetoid, Amazon, WikiCS
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.data import Data as PyGData
import torch
import numpy as np
import scipy.sparse as sp
import networkx as nx

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WikiCS, Amazon
from torch_geometric.data import Data as PyGData
from torch_geometric.nn import VGAE as PyG_VGAE, DeepGraphInfomax, GCNConv as PyG_GCNConv

# Classifiers / evaluation
import tensorflow as tf
from spektral.layers import GCNConv, GATConv, GraphSageConv
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# DEFAULTS
DEFAULT_EMB_DIM = 150
np.set_printoptions(precision=4, suppress=True)
tf.get_logger().setLevel("ERROR")

# Global reproducibility function
def set_all_seeds(seed=42):
    """Set all random seeds for complete reproducibility"""
    # Python
    random.seed(seed)
    # Numpy
    np.random.seed(seed)
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # TensorFlow
    tf.random.set_seed(seed)
    # Environment
    os.environ['PYTHONHASHSEED'] = str(seed)


# ----------------------------
# Contrastive GNN Encoders (GCN, GAT, GraphSAGE)
# ----------------------------
class ContrastiveGNN(nn.Module):
    """
    Contrastive GNN model
    ---------------------
    - Learns node embeddings using a GCN/GAT/SAGE encoder
    - Classifies node pairs (i, j) as similar (1) or dissimilar (-1)
    """
    def __init__(self, encoder_type, input_dim, hidden_dim=64, emb_dim=64, dropout=0.5):
        super(ContrastiveGNN, self).__init__()
        self.encoder_type = encoder_type.lower()
        self.dropout = dropout

        if self.encoder_type == 'gcn':
            self.conv1 = PyG_GCNConv(input_dim, hidden_dim)
            self.conv2 = PyG_GCNConv(hidden_dim, emb_dim)
        elif self.encoder_type == 'gat':
            from torch_geometric.nn import GATConv
            self.conv1 = GATConv(input_dim, hidden_dim, heads=4, dropout=dropout)
            self.conv2 = GATConv(hidden_dim * 4, emb_dim, heads=1, concat=False, dropout=dropout)
        elif self.encoder_type == 'sage':
            from torch_geometric.nn import SAGEConv
            self.conv1 = SAGEConv(input_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, emb_dim)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        # Pairwise classifier head
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, 1)
        )

    def encode(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

    def forward(self, x, edge_index, pairs):
        # Encode all nodes
        z = self.encode(x, edge_index)
        # Gather pair embeddings
        i, j = pairs[:, 0], pairs[:, 1]
        z_i = z[i]
        z_j = z[j]
        # Concatenate
        pair_emb = torch.cat([z_i, z_j], dim=1)
        # Predict similarity
        logits = self.mlp(pair_emb).squeeze()
        return logits


# ===================================================================
# Contrastive GNN Training (Inductive/Transductive toggle)
# ===================================================================

def train_contrastive_gnn(
    model,
    pyg_data,
    train_pairs,
    test_pairs,
    epochs=100,
    lr=0.001,
    seed=42,
    device='cpu',
    inductive=False
):
    """
    Train a contrastive GNN using supervised pairwise contrastive labels (+1 / -1).
    -------------------------------------------------------------------------------
    Args:
        model : ContrastiveGNN model
        pyg_data : PyG Data object
        train_pairs : np.ndarray [N,3]
        test_pairs : np.ndarray [N,3]
        inductive : bool → 
            - False (default): use full graph (transductive)
            - True: restrict to subgraph containing only training nodes and evaluate on test-only subgraph
    """
    set_all_seeds(seed)
    device = torch.device(device)
    model = model.to(device)

    x = pyg_data.x.to(device)
    full_edge_index = pyg_data.edge_index.to(device)

    # ======================================================
    # Subgraph extraction if inductive mode is requested
    # ======================================================
    if inductive:
        train_nodes = np.unique(train_pairs[:, :2])
        train_nodes_t = torch.tensor(train_nodes, dtype=torch.long, device=device)

        # Mask edges to include only train-train connections
        src, dst = full_edge_index
        try:
            mask = (torch.isin(src, train_nodes_t)) & (torch.isin(dst, train_nodes_t))
        except AttributeError:
            # fallback for older torch
            src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
            tn_set = set(train_nodes_t.cpu().numpy().tolist())
            mask_np = np.array([(int(s) in tn_set) and (int(t) in tn_set)
                                for s, t in zip(src_np, dst_np)], dtype=bool)
            mask = torch.tensor(mask_np, device=device)

        edge_index = full_edge_index[:, mask]

        # Remap node indices to compact subgraph (0..n_sub-1)
        node_id_map = {int(n): i for i, n in enumerate(train_nodes.tolist())}
        new_src = torch.tensor([node_id_map[int(s)] for s in src[mask].cpu().numpy()], device=device)
        new_dst = torch.tensor([node_id_map[int(t)] for t in dst[mask].cpu().numpy()], device=device)
        edge_index = torch.stack([new_src, new_dst], dim=0)

        # Reduce features to subgraph nodes
        x = x[train_nodes_t]

        # Remap train_pairs to new compact indices
        remapped_pairs = np.array([
            [node_id_map[int(i)], node_id_map[int(j)], y]
            for i, j, y in train_pairs
            if i in node_id_map and j in node_id_map
        ])
        if remapped_pairs.size == 0:
            raise RuntimeError("No train pairs remain after subgraph remapping — check your split.")
        train_pairs_t = torch.tensor(remapped_pairs[:, :2], dtype=torch.long, device=device)
        train_labels_t = torch.tensor((remapped_pairs[:, 2] == 1).astype(np.float32), device=device)
    else:
        # Transductive: use full graph
        edge_index = full_edge_index
        train_pairs_t = torch.tensor(train_pairs[:, :2], dtype=torch.long, device=device)
        train_labels_t = torch.tensor((train_pairs[:, 2] == 1).astype(np.float32), device=device)

    # ======================================================
    # Test pairs always use full node indices (evaluate later)
    # ======================================================
    test_pairs_t = torch.tensor(test_pairs[:, :2], dtype=torch.long, device=device)
    test_labels_t = torch.tensor((test_pairs[:, 2] == 1).astype(np.float32), device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_acc, best_f1 = 0.0, 0.0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index, train_pairs_t)
        loss = criterion(logits, train_labels_t)
        loss.backward()
        optimizer.step()

        # ---------------------------
        # Evaluation (no structure leakage for inductive=True)
        # ---------------------------
        model.eval()
        with torch.no_grad():
            if inductive:
                # Strict-inductive evaluation: build test-only subgraph (no train-test edges)
                test_nodes = np.unique(test_pairs[:, :2])
                test_nodes_t = torch.tensor(test_nodes, dtype=torch.long, device=device)

                src, dst = full_edge_index
                try:
                    mask_test = (torch.isin(src, test_nodes_t)) & (torch.isin(dst, test_nodes_t))
                except AttributeError:
                    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
                    tn_set = set(test_nodes_t.cpu().numpy().tolist())
                    mask_np = np.array([(int(s) in tn_set) and (int(t) in tn_set)
                                        for s, t in zip(src_np, dst_np)], dtype=bool)
                    mask_test = torch.tensor(mask_np, device=device)

                if mask_test.sum() == 0:
                    edge_index_test = torch.empty((2, 0), dtype=torch.long, device=device)
                else:
                    src_test, dst_test = src[mask_test], dst[mask_test]
                    test_id_map = {int(n): i for i, n in enumerate(test_nodes.tolist())}
                    new_src = torch.tensor([test_id_map[int(s)] for s in src_test.cpu().numpy()], device=device)
                    new_dst = torch.tensor([test_id_map[int(t)] for t in dst_test.cpu().numpy()], device=device)
                    edge_index_test = torch.stack([new_src, new_dst], dim=0)

                x_test = pyg_data.x.to(device)[test_nodes_t]
                z_test = model.encode(x_test, edge_index_test)

                # Map test pair indices to z_test indices
                id_map = {int(n): idx for idx, n in enumerate(test_nodes.tolist())}
                i_idx = [id_map[int(i)] for i in test_pairs[:, 0]]
                j_idx = [id_map[int(j)] for j in test_pairs[:, 1]]
                i_idx = torch.tensor(i_idx, dtype=torch.long, device=device)
                j_idx = torch.tensor(j_idx, dtype=torch.long, device=device)
                pair_emb = torch.cat([z_test[i_idx], z_test[j_idx]], dim=1)
                test_logits = model.mlp(pair_emb).squeeze()
            else:
                test_logits = model(x, edge_index, test_pairs_t)

            preds = (torch.sigmoid(test_logits) > 0.5).cpu().numpy()
            labels = test_labels_t.cpu().numpy()
            acc = accuracy_score(labels, preds)
            f1 = f1_score(labels, preds)
            best_acc, best_f1 = max(best_acc, acc), max(best_f1, f1)

    return float(best_acc), float(best_f1)



# ----------------------------
# Dataset loader
# ----------------------------
def load_dataset(dataset_name, root=".", seed=42):
    set_all_seeds(seed)
    
    name = dataset_name.lower()
    if name == "cora":
        data = Planetoid(root=root, name="Cora")[0]
    elif name == "citeseer":
        data = Planetoid(root=root, name="CiteSeer")[0]
    elif name == "pubmed":
        data = Planetoid(root=root, name="PubMed")[0]
    elif name == "wikics":
        data = WikiCS(root=root)[0]
        train_mask = data.train_mask[:, 0]
        val_mask = data.val_mask[:, 0]
        test_mask = data.test_mask
    elif name in ("photo", "amazon-photo", "amazon_photos"):
        data = Amazon(root=root, name="Photo")[0]
        n_nodes = data.num_nodes
        
        # Use fixed seed for dataset splitting
        rng = np.random.RandomState(seed)
        indices = rng.permutation(n_nodes)
        
        train_mask = torch.zeros(n_nodes, dtype=torch.bool)
        val_mask = torch.zeros(n_nodes, dtype=torch.bool)
        test_mask = torch.zeros(n_nodes, dtype=torch.bool)
        
        train_mask[indices[:int(0.6 * n_nodes)]] = True
        val_mask[indices[int(0.6 * n_nodes):int(0.8 * n_nodes)]] = True
        test_mask[indices[int(0.8 * n_nodes):]] = True
    elif name in ("ogbn-arxiv", "arxiv", "ogb_arxiv"):
        dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=root)
        split_idx = dataset.get_idx_split()
        data = dataset[0]
        n_nodes = data.num_nodes
        y = data.y.view(-1).numpy()

        train_mask = torch.zeros(n_nodes, dtype=torch.bool)
        val_mask = torch.zeros(n_nodes, dtype=torch.bool)
        test_mask = torch.zeros(n_nodes, dtype=torch.bool)
        train_mask[split_idx["train"]] = True
        val_mask[split_idx["valid"]] = True
        test_mask[split_idx["test"]] = True
        data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask
    elif name in ("ogbn-products", "products", "ogb_products"):
        dataset = PygNodePropPredDataset(name="ogbn-products", root=root)
        split_idx = dataset.get_idx_split()
        data = dataset[0]
        n_nodes = data.num_nodes
        y = data.y.view(-1).numpy()

        train_mask = torch.zeros(n_nodes, dtype=torch.bool)
        val_mask = torch.zeros(n_nodes, dtype=torch.bool)
        test_mask = torch.zeros(n_nodes, dtype=torch.bool)
        train_mask[split_idx["train"]] = True
        val_mask[split_idx["valid"]] = True
        test_mask[split_idx["test"]] = True
        data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask
    elif name in ("ogbn-proteins", "proteins", "ogb_proteins"):
        dataset = PygNodePropPredDataset(name="ogbn-proteins", root=root)
        split_idx = dataset.get_idx_split()
        data = dataset[0]
        n_nodes = data.num_nodes

        # y is continuous (multi-label, multi-dimensional: 112 tasks)
        # Convert to float for regression/contrastive tasks
        y = data.y.numpy()

        train_mask = torch.zeros(n_nodes, dtype=torch.bool)
        val_mask = torch.zeros(n_nodes, dtype=torch.bool)
        test_mask = torch.zeros(n_nodes, dtype=torch.bool)
        train_mask[split_idx["train"]] = True
        val_mask[split_idx["valid"]] = True
        test_mask[split_idx["test"]] = True
        data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask
    else:
        raise ValueError(f"Unknown dataset {dataset_name}")

    if name in ["cora", "citeseer", "pubmed"]:
        train_mask = data.train_mask
        val_mask = data.val_mask
        test_mask = data.test_mask

    x = data.x.numpy()
    edge_index = data.edge_index.numpy()
    y = data.y.numpy()
    num_nodes = x.shape[0]

    a = sp.lil_matrix((num_nodes, num_nodes), dtype=np.float32)
    for i in range(edge_index.shape[1]):
        s, t = int(edge_index[0, i]), int(edge_index[1, i])
        a[s, t] = 1
        a[t, s] = 1
    a = a.tocsr()
    G = nx.from_scipy_sparse_array(a)
    pyg = PyGData(x=torch.tensor(x, dtype=torch.float),
                  edge_index=torch.tensor(edge_index, dtype=torch.long),
                  y=torch.tensor(y, dtype=torch.long),
                  train_mask=train_mask,
                  val_mask=val_mask,
                  test_mask=test_mask)
    return {"G": G, "A": a, "labels": y, "pyg": pyg}



# ----------------------------
# Pair generation utilities
# ----------------------------
def generate_contrastive_pairs(labels, n_pairs=5000, seed=None, balanced=True):
    """
    Generate contrastive pairs (i, j, y ∈ {+1, -1}) for contrastive learning.

    If used with split_pairs(), this produces the full pool of possible pairs.
    """
    rng = np.random.RandomState(seed)
    n = len(labels)
    labels = np.asarray(labels)
    pairs = []

    if balanced:
        classes = {}
        for idx, lab in enumerate(labels):
            classes.setdefault(int(lab), []).append(int(idx))
        class_list = list(classes.keys())
        n_pos = n_pairs // 2
        n_neg = n_pairs - n_pos

        # Positive pairs (same class)
        for _ in range(n_pos):
            cl = rng.choice(class_list)
            nodes = classes[cl]
            if len(nodes) < 2:
                i = rng.choice(nodes)
                j = rng.choice(nodes)
            else:
                i, j = rng.choice(nodes, 2, replace=False)
            pairs.append((int(i), int(j), 1))

        # Negative pairs (different classes)
        for _ in range(n_neg):
            cl1, cl2 = rng.choice(class_list, 2, replace=False)
            i = rng.choice(classes[cl1])
            j = rng.choice(classes[cl2])
            pairs.append((int(i), int(j), -1))
    else:
        for _ in range(n_pairs):
            i, j = rng.randint(0, n, 2)
            y = 1 if labels[i] == labels[j] else -1
            pairs.append((int(i), int(j), int(y)))

    return np.array(pairs, dtype=np.int64)


def split_pairs(pairs, test_size=0.3, seed=None, stratify_by_label=False):
    """
    Split pairs into training and testing sets with *disjoint node sets*.
    Ensures no node appears in both training and test sets.
    
    Args:
        pairs: np.ndarray (P, 3) of (i, j, y)
        test_size: float, fraction of nodes to allocate to test
        seed: int, random seed
        stratify_by_label: unused here (kept for compatibility)
    
    Returns:
        train_pairs, test_pairs
    """
    rng = np.random.RandomState(seed)

    # Identify all unique nodes in the pair list
    nodes = np.unique(pairs[:, :2])
    n_nodes = len(nodes)

    # Determine test node set
    n_test_nodes = max(2, int(test_size * n_nodes))
    test_nodes = set(rng.choice(nodes, size=n_test_nodes, replace=False))
    train_nodes = set(nodes) - test_nodes

    # Assign pairs based on whether both nodes belong to train or test set
    train_mask = np.array([(i in train_nodes) and (j in train_nodes) for i, j, _ in pairs])
    test_mask = np.array([(i in test_nodes) and (j in test_nodes) for i, j, _ in pairs])

    train_pairs = pairs[train_mask]
    test_pairs = pairs[test_mask]

    # If there are too few test pairs, attempt fallback by regenerating a small subset
    if len(test_pairs) < 0.05 * len(pairs):
        print(f" Warning: Only {len(test_pairs)} test pairs remain; "
              f"consider increasing n_pairs or decreasing test_size.")
        # fallback to random split but disjoint nodes guarantee still holds
        all_pairs = np.arange(len(pairs))
        rng.shuffle(all_pairs)
        split = int(0.7 * len(all_pairs))
        train_pairs, test_pairs = pairs[all_pairs[:split]], pairs[all_pairs[split:]]

    # Sanity check: ensure node sets are disjoint
    train_nodes_used = set(train_pairs[:, 0]) | set(train_pairs[:, 1])
    test_nodes_used = set(test_pairs[:, 0]) | set(test_pairs[:, 1])
    overlap = train_nodes_used & test_nodes_used
    if len(overlap) > 0:
        print(f" Node overlap detected ({len(overlap)} nodes). Adjusting splits...")
        # forcibly remove any overlapping pairs from test set
        test_pairs = np.array([p for p in test_pairs if p[0] not in overlap and p[1] not in overlap])

    return train_pairs, test_pairs

import pickle

def save_pairs(dataset_name, seed, n_pairs, train_pairs, test_pairs, base_dir="benchmark_pairs"):
    """
    Save train/test pairs and metadata for reproducibility.

    Saves:
      - .npy files for train/test pairs
      - .pkl metadata with class distribution, node stats, etc.
    """
    os.makedirs(f"{base_dir}/{dataset_name}", exist_ok=True)
    train_path = f"{base_dir}/{dataset_name}/seed_{seed}_pairs_{n_pairs}_train.npy"
    test_path = f"{base_dir}/{dataset_name}/seed_{seed}_pairs_{n_pairs}_test.npy"
    meta_path = f"{base_dir}/{dataset_name}/seed_{seed}_pairs_{n_pairs}_metadata.pkl"

    # Save arrays
    np.save(train_path, train_pairs)
    np.save(test_path, test_pairs)

    # Build metadata
    metadata = {
        "dataset": dataset_name,
        "seed": seed,
        "n_pairs": n_pairs,
        "train_pairs": int(len(train_pairs)),
        "test_pairs": int(len(test_pairs)),
        "train_positive": int(np.sum(train_pairs[:, 2] == 1)),
        "train_negative": int(np.sum(train_pairs[:, 2] == -1)),
        "test_positive": int(np.sum(test_pairs[:, 2] == 1)),
        "test_negative": int(np.sum(test_pairs[:, 2] == -1)),
        "unique_train_nodes": int(len(set(train_pairs[:, 0]) | set(train_pairs[:, 1]))),
        "unique_test_nodes": int(len(set(test_pairs[:, 0]) | set(test_pairs[:, 1]))),
        "train_file": os.path.basename(train_path),
        "test_file": os.path.basename(test_path),
        "meta_file": os.path.basename(meta_path),
    }

    # Save metadata as pickle (efficient binary format)
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)

    print(f" Saved contrastive pairs for {dataset_name} (seed={seed}, n_pairs={n_pairs})")
    print(f"   → Train: {train_path}")
    print(f"   → Test : {test_path}")
    print(f"   → Meta : {meta_path}")


def load_pairs(dataset_name, seed, n_pairs, base_dir="benchmark_pairs"):
    """
    Load saved train/test pairs and metadata for a given dataset + seed.
    """
    train_path = f"{base_dir}/{dataset_name}/seed_{seed}_pairs_{n_pairs}_train.npy"
    test_path = f"{base_dir}/{dataset_name}/seed_{seed}_pairs_{n_pairs}_test.npy"
    meta_path = f"{base_dir}/{dataset_name}/seed_{seed}_pairs_{n_pairs}_metadata.pkl"

    if not (os.path.exists(train_path) and os.path.exists(test_path) and os.path.exists(meta_path)):
        raise FileNotFoundError(f" Saved pairs not found for {dataset_name} (seed={seed}, n_pairs={n_pairs})")

    train_pairs = np.load(train_path)
    test_pairs = np.load(test_path)

    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    return train_pairs, test_pairs, metadata


def save_pairs_summary(base_dir="benchmark_pairs", summary_file="pairs_summary.csv"):
    """
    Traverse all saved pair metadata and build a summary CSV across datasets/seeds.
    """
    rows = []
    for dataset in os.listdir(base_dir):
        dataset_dir = os.path.join(base_dir, dataset)
        if not os.path.isdir(dataset_dir):
            continue
        for file in os.listdir(dataset_dir):
            if file.endswith("_metadata.pkl"):
                meta_path = os.path.join(dataset_dir, file)
                with open(meta_path, "rb") as f:
                    meta = pickle.load(f)
                rows.append(meta)
    if rows:
        df = pd.DataFrame(rows)
        out_path = os.path.join(base_dir, summary_file)
        df.to_csv(out_path, index=False)
        print(f" Saved pair summary across all datasets → {out_path}")
    else:
        print(" No pair metadata found to summarize.")



# ----------------------------
# Direct Node2Vec/DeepWalk Implementation
# ----------------------------
def direct_node2vec_walks(G, num_walks=5, walk_length=10, p=1.0, q=1.0, seed=None):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    nodes = list(G.nodes())
    walks = []
    print(f"Generating {num_walks} walks of length {walk_length} for {len(nodes)} nodes...")
    for walk_iter in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walk = [node]
            while len(walk) < walk_length:
                cur = walk[-1]
                neighbors = list(G.neighbors(cur))
                if len(neighbors) == 0:
                    break
                if len(walk) == 1:
                    next_node = random.choice(neighbors)
                else:
                    prev = walk[-2]
                    probs = []
                    for neighbor in neighbors:
                        if neighbor == prev:
                            prob = 1.0 / p
                        elif G.has_edge(neighbor, prev):
                            prob = 1.0
                        else:
                            prob = 1.0 / q
                        probs.append(prob)
                    probs = np.array(probs, dtype=np.float64)
                    probs_sum = probs.sum()
                    probs = probs / probs_sum if probs_sum > 0 else np.ones(len(neighbors)) / len(neighbors)
                    next_node = np.random.choice(neighbors, p=probs)
                walk.append(next_node)
            walks.append(walk)
    return walks


def train_word2vec(walks, dimensions=64, window_size=10, epochs=1, workers=1, seed=None):
    from gensim.models import Word2Vec
    str_walks = [[str(node) for node in walk] for walk in walks]
    print(f"Training Word2Vec with {len(walks)} walks, dimension={dimensions}...")
    model = Word2Vec(
        sentences=str_walks,
        vector_size=dimensions,
        window=window_size,
        min_count=0,
        sg=1,
        workers=workers,
        epochs=epochs,
        seed=seed
    )
    return model


def direct_node2vec_embedding(G, dimensions=64, walk_length=10, num_walks=10, 
                             p=1.0, q=1.0, window_size=10, epochs=1, workers=1, seed=None):
    start = time.time()
    walks = direct_node2vec_walks(G, num_walks, walk_length, p, q, seed)
    model = train_word2vec(walks, dimensions, window_size, epochs, workers, seed)
    n_nodes = G.number_of_nodes()
    embedding = np.zeros((n_nodes, dimensions))
    for i in range(n_nodes):
        if str(i) in model.wv:
            embedding[i] = model.wv[str(i)]
        else:
            rng = np.random.RandomState(seed + i if seed is not None else None)
            embedding[i] = rng.normal(0, 0.1, dimensions)
    print(f"[Node2Vec/DeepWalk] Embedding computed in {time.time() - start:.2f} seconds.")
    return embedding


# ----------------------------
# Embedding generation functions (with runtime logging)
# ----------------------------
def deepwalk_embedding(G, k=DEFAULT_EMB_DIM, seed=None, walklen=10, epochs=20):
    set_all_seeds(seed)
    start = time.time()
    E = direct_node2vec_embedding(G, dimensions=k, walk_length=walklen, num_walks=5, p=1.0, q=1.0, epochs=epochs, seed=seed)
    print(f"[DeepWalk] Total runtime: {time.time() - start:.2f} seconds.")
    return E


def node2vec_embedding(G, k=DEFAULT_EMB_DIM, seed=None, walklen=10, epochs=20, p=0.5, q=2.0):
    set_all_seeds(seed)
    start = time.time()
    E = direct_node2vec_embedding(G, dimensions=k, walk_length=walklen, num_walks=5, p=p, q=q, epochs=epochs, seed=seed)
    print(f"[Node2Vec] Total runtime: {time.time() - start:.2f} seconds.")
    return E

def coles_embedding(
    G,
    k=128,
    epochs=20,
    lr=0.001,
    weight_decay=5e-4,
    K=8,
    neg_sample_ratio=2,
    seed=42,
    device="cpu"
):
    """
    COLES embedding function (drop-in replacement for DeepWalk/Node2Vec)

    Args:
        G : networkx graph
        k : embedding dimension
        epochs : training epochs
        lr : learning rate
        weight_decay : optimizer weight decay
        K : propagation steps (SSGC-style)
        neg_sample_ratio : negative samples per node
        seed : random seed
        device : cpu/cuda

    Returns:
        E : numpy array [num_nodes, k]
    """
    import time
    import numpy as np
    import scipy.sparse as sp
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.utils import from_scipy_sparse_matrix

    start = time.time()

    # ----------------------------
    # Reproducibility
    # ----------------------------
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(device)

    # ----------------------------
    # Graph → adjacency
    # ----------------------------
    A = nx.to_scipy_sparse_array(G, format="csr")
    num_nodes = A.shape[0]

    # Normalize adjacency (same as your code)
    def normalize_adj(adj):
        adj = sp.coo_matrix(adj)
        row_sum = np.array(adj.sum(1))
        d_inv_sqrt = np.power(row_sum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat = sp.diags(d_inv_sqrt)
        return d_mat @ adj @ d_mat

    adj_norm = normalize_adj(A + sp.eye(num_nodes))
    lap_norm = normalize_adj(A)

    adj_norm = torch.from_numpy(adj_norm.toarray()).float().to(device)
    lap_norm = torch.from_numpy(lap_norm.toarray()).float().to(device)

    # ----------------------------
    # FEATURELESS → random init
    # ----------------------------
    feature = torch.randn((num_nodes, k)).to(device)

    # ----------------------------
    # SSGC-style propagation
    # ----------------------------
    emb = feature.clone()
    feat_tmp = feature.clone()

    for _ in range(K):
        feat_tmp = torch.mm(adj_norm, feat_tmp)
        emb += feat_tmp

    emb /= K

    # ----------------------------
    # Negative sampling (your logic)
    # ----------------------------
    def load_adj_neg(num_nodes, sample):
        col = np.random.randint(0, num_nodes, size=num_nodes * sample)
        row = np.repeat(range(num_nodes), sample)

        mask = col != row
        col = col[mask]
        row = row[mask]

        new_col = np.concatenate([col, row])
        new_row = np.concatenate([row, col])
        data = np.ones(len(new_col))

        adj_neg = sp.coo_matrix((data, (new_row, new_col)), shape=(num_nodes, num_nodes))
        adj_neg = normalize_adj(adj_neg)
        return torch.from_numpy(adj_neg.toarray()).float().to(device)

    neg_sample = load_adj_neg(num_nodes, neg_sample_ratio)

    # ----------------------------
    # Model (linear projection)
    # ----------------------------
    class Net(nn.Module):
        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.fc = nn.Linear(in_dim, out_dim)

        def forward(self, x):
            return self.fc(x)

    model = Net(k, k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Lambda = 0.9

    # ----------------------------
    # Training loop
    # ----------------------------
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        out = model(emb)

        loss = (
            Lambda * torch.trace(out.T @ neg_sample @ out)
            - torch.trace(out.T @ lap_norm @ out)
        ) / out.shape[0]

        loss.backward()
        optimizer.step()

    # ----------------------------
    # Final embeddings
    # ----------------------------
    model.eval()
    with torch.no_grad():
        E = model(emb).cpu().numpy()

    print(f"[COLES] Total runtime: {time.time() - start:.2f} seconds.")
    return E

# def mvgrl_embedding(
#     G,
#     features=None,
#     k=128,
#     epochs=1000,
#     lr=0.001,
#     sample_size=2000,
#     batch_size=4,
#     alpha=0.2,
#     device="cpu",
#     seed=42
# ):
#     """
#     MVGRL embedding (node-level) — drop-in replacement

#     Args:
#         G : networkx graph
#         features : numpy array [N, F] (if None → use identity / random)
#         k : embedding dimension
#         epochs : training epochs
#         sample_size : subgraph size (as in original MVGRL)
#         batch_size : number of sampled subgraphs
#         alpha : PPR teleport probability
#         device : cpu/cuda

#     Returns:
#         E : numpy array [num_nodes, k]
#     """

#     import numpy as np
#     import torch
#     import torch.nn as nn
#     import torch.nn.functional as F
#     import scipy.sparse as sp
#     import networkx as nx
#     from scipy.linalg import fractional_matrix_power, inv
#     import time

#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     device = torch.device(device)

#     start = time.time()

#     # --------------------------------------------------
#     # 1. Build adjacency + diffusion (PPR)
#     # --------------------------------------------------
#     A = nx.to_numpy_array(G)
#     N = A.shape[0]

#     A_hat = A + np.eye(N)
#     D = np.diag(np.sum(A_hat, axis=1))
#     D_inv_sqrt = fractional_matrix_power(D, -0.5)
#     A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt

#     # PPR
#     PPR = alpha * inv(np.eye(N) - (1 - alpha) * A_norm)

#     A_norm = torch.FloatTensor(A_norm).to(device)
#     PPR = torch.FloatTensor(PPR).to(device)

#     # --------------------------------------------------
#     # 2. Features (handle featureless case)
#     # --------------------------------------------------
#     if features is None:
#         X = torch.randn(N, k).to(device)
#         in_dim = k
#     else:
#         X = torch.FloatTensor(features).to(device)
#         in_dim = X.shape[1]

#     # --------------------------------------------------
#     # 3. Model (same as your code)
#     # --------------------------------------------------
#     class GCN(nn.Module):
#         def __init__(self, in_ft, out_ft):
#             super().__init__()
#             self.fc = nn.Linear(in_ft, out_ft, bias=False)
#             self.act = nn.PReLU()

#         def forward(self, x, adj):
#             h = self.fc(x)
#             h = torch.mm(adj, h)
#             return self.act(h)

#     class Readout(nn.Module):
#         def forward(self, h):
#             return torch.mean(h, dim=0)

#     class Discriminator(nn.Module):
#         def __init__(self, dim):
#             super().__init__()
#             self.bilinear = nn.Bilinear(dim, dim, 1)

#         def forward(self, c1, c2, h1, h2, h3, h4):
#             c1 = c1.unsqueeze(0).expand_as(h1)
#             c2 = c2.unsqueeze(0).expand_as(h2)

#             pos1 = self.bilinear(h2, c1).squeeze()
#             pos2 = self.bilinear(h1, c2).squeeze()

#             neg1 = self.bilinear(h4, c1).squeeze()
#             neg2 = self.bilinear(h3, c2).squeeze()

#             return torch.cat([pos1, pos2, neg1, neg2], dim=0)

#     class MVGRL(nn.Module):
#         def __init__(self, in_dim, hid_dim):
#             super().__init__()
#             self.gcn1 = GCN(in_dim, hid_dim)
#             self.gcn2 = GCN(in_dim, hid_dim)
#             self.read = Readout()
#             self.disc = Discriminator(hid_dim)
#             self.sigm = nn.Sigmoid()

#         def forward(self, x, x_shuf, adj, diff):
#             h1 = self.gcn1(x, adj)
#             h2 = self.gcn2(x, diff)

#             c1 = self.sigm(self.read(h1))
#             c2 = self.sigm(self.read(h2))

#             h3 = self.gcn1(x_shuf, adj)
#             h4 = self.gcn2(x_shuf, diff)

#             logits = self.disc(c1, c2, h1, h2, h3, h4)
#             return logits, h1, h2

#         def embed(self, x, adj, diff):
#             h1 = self.gcn1(x, adj)
#             h2 = self.gcn2(x, diff)
#             return (h1 + h2).detach()

#     model = MVGRL(in_dim, k).to(device)
#     optimizer = torch.optim.Adam(model.parameters(), lr=lr)
#     criterion = nn.BCEWithLogitsLoss()

#     # labels
#     lbl = torch.cat([
#         torch.ones(N * 2),
#         torch.zeros(N * 2)
#     ]).to(device)

#     # --------------------------------------------------
#     # 4. Training
#     # --------------------------------------------------
#     for epoch in range(epochs):
#         model.train()
#         optimizer.zero_grad()

#         idx = torch.randperm(N)
#         X_shuf = X[idx]

#         logits, _, _ = model(X, X_shuf, A_norm, PPR)

#         loss = criterion(logits, lbl)

#         loss.backward()
#         optimizer.step()

#         if (epoch + 1) % max(1, epochs // 5) == 0:
#             print(f"[MVGRL] Epoch {epoch+1}/{epochs} | Loss {loss.item():.4f}")

#     # --------------------------------------------------
#     # 5. Embeddings
#     # --------------------------------------------------
#     model.eval()
#     with torch.no_grad():
#         E = model.embed(X, A_norm, PPR).cpu().numpy()

#     print(f"[MVGRL] Total runtime: {time.time() - start:.2f}s")

#     return E

def mvgrl_embedding(
    G,
    features=None,
    k=128,
    epochs=1000,
    lr=0.001,
    sample_size=2000,
    batch_size=4,
    alpha=0.2,
    device="cpu",
    seed=42,
):
    """
    Faithful MVGRL implementation (with subgraph batching)

    Returns:
        E : numpy array [N, k]
    """

    import numpy as np
    import torch
    import torch.nn as nn
    import networkx as nx
    from scipy.linalg import fractional_matrix_power, inv
    import time

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device)

    start = time.time()

    # --------------------------------------------------
    # 1. Build adjacency + diffusion
    # --------------------------------------------------
    A = nx.to_numpy_array(G)
    N = A.shape[0]

    A_hat = A + np.eye(N)
    D = np.diag(np.sum(A_hat, axis=1))
    D_inv_sqrt = fractional_matrix_power(D, -0.5)
    A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt

    PPR = alpha * inv(np.eye(N) - (1 - alpha) * A_norm)

    # --------------------------------------------------
    # 2. Features
    # --------------------------------------------------
    if features is None:
        X = np.random.randn(N, k)
        in_dim = k
    else:
        X = features
        in_dim = X.shape[1]

    # --------------------------------------------------
    # 3. Model (matches original)
    # --------------------------------------------------
    class GCN(nn.Module):
        def __init__(self, in_ft, out_ft):
            super().__init__()
            self.fc = nn.Linear(in_ft, out_ft, bias=False)
            self.act = nn.PReLU()

        def forward(self, seq, adj):
            seq = self.fc(seq)
            return self.act(torch.bmm(adj, seq))

    class Readout(nn.Module):
        def forward(self, seq):
            return torch.mean(seq, dim=1)

    class Discriminator(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.f_k = nn.Bilinear(dim, dim, 1)

        def forward(self, c1, c2, h1, h2, h3, h4):
            c1 = c1.unsqueeze(1).expand_as(h1)
            c2 = c2.unsqueeze(1).expand_as(h2)

            pos1 = self.f_k(h2, c1).squeeze(-1)
            pos2 = self.f_k(h1, c2).squeeze(-1)

            neg1 = self.f_k(h4, c1).squeeze(-1)
            neg2 = self.f_k(h3, c2).squeeze(-1)

            return torch.cat([pos1, pos2, neg1, neg2], dim=1)

    class MVGRL(nn.Module):
        def __init__(self, in_dim, hid_dim):
            super().__init__()
            self.gcn1 = GCN(in_dim, hid_dim)
            self.gcn2 = GCN(in_dim, hid_dim)
            self.read = Readout()
            self.sigm = nn.Sigmoid()
            self.disc = Discriminator(hid_dim)

        def forward(self, x, x_shuf, adj, diff):
            h1 = self.gcn1(x, adj)
            h2 = self.gcn2(x, diff)

            c1 = self.sigm(self.read(h1))
            c2 = self.sigm(self.read(h2))

            h3 = self.gcn1(x_shuf, adj)
            h4 = self.gcn2(x_shuf, diff)

            logits = self.disc(c1, c2, h1, h2, h3, h4)
            return logits, h1, h2

        def embed(self, x, adj, diff):
            h1 = self.gcn1(x, adj)
            h2 = self.gcn2(x, diff)
            return (h1 + h2)

    model = MVGRL(in_dim, k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    # --------------------------------------------------
    # 4. Training (SUBGRAPH BATCHING — key part)
    # --------------------------------------------------
    for epoch in range(epochs):

        # sample random subgraphs
        idx = np.random.randint(0, N - sample_size + 1, batch_size)

        ba, bd, bf = [], [], []

        for i in idx:
            ba.append(A_norm[i:i+sample_size, i:i+sample_size])
            bd.append(PPR[i:i+sample_size, i:i+sample_size])
            bf.append(X[i:i+sample_size])

        ba = torch.FloatTensor(np.array(ba)).to(device)
        bd = torch.FloatTensor(np.array(bd)).to(device)
        bf = torch.FloatTensor(np.array(bf)).to(device)

        # shuffle features (negative samples)
        perm = torch.randperm(sample_size)
        shuf = bf[:, perm, :]

        logits, _, _ = model(bf, shuf, ba, bd)

        # labels
        lbl_1 = torch.ones(batch_size, sample_size * 2)
        lbl_2 = torch.zeros(batch_size, sample_size * 2)
        lbl = torch.cat([lbl_1, lbl_2], dim=1).to(device)

        loss = bce(logits, lbl)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"[MVGRL] Epoch {epoch+1}/{epochs} | Loss {loss.item():.4f}")

    # --------------------------------------------------
    # 5. Final embeddings (FULL graph)
    # --------------------------------------------------
    model.eval()

    A_t = torch.FloatTensor(A_norm[np.newaxis]).to(device)
    P_t = torch.FloatTensor(PPR[np.newaxis]).to(device)
    X_t = torch.FloatTensor(X[np.newaxis]).to(device)

    with torch.no_grad():
        E = model.embed(X_t, A_t, P_t)[0].cpu().numpy()

    print(f"[MVGRL] Total runtime: {time.time() - start:.2f}s")

    return E


def cca_ssg_embedding(
    pyg_data,
    k=128,
    epochs=100,
    lr=1e-3,
    weight_decay=0.0,
    lambd=1e-3,
    n_layers=2,
    drop_edge_rate=0.2,
    drop_feature_rate=0.2,
    device="cpu",
    seed=42
):
    """
    CCA-SSG embedding (adapted for featureless graphs + your pipeline)

    Args:
        pyg_data : torch_geometric.data.Data
        k : embedding dimension
        epochs : training epochs
        lr : learning rate
        lambd : decorrelation weight
        drop_edge_rate : edge dropout
        drop_feature_rate : feature dropout
        device : cpu/cuda

    Returns:
        E : numpy array [num_nodes, k]
    """
    import time
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv
    from torch_geometric.utils import dropout_edge
    import numpy as np

    # ----------------------------
    # Reproducibility
    # ----------------------------
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device)

    n = pyg_data.num_nodes
    edge_index = pyg_data.edge_index.to(device)

    # ----------------------------
    # FEATURELESS → random init
    # ----------------------------
    x = torch.randn((n, k), device=device)

    # ----------------------------
    # Encoder (GCN)
    # ----------------------------
    class GCN(nn.Module):
        def __init__(self, in_dim, hid_dim, out_dim, n_layers):
            super().__init__()
            self.convs = nn.ModuleList()
            self.convs.append(GCNConv(in_dim, hid_dim))

            for _ in range(n_layers - 2):
                self.convs.append(GCNConv(hid_dim, hid_dim))

            self.convs.append(GCNConv(hid_dim, out_dim))

        def forward(self, x, edge_index):
            for conv in self.convs[:-1]:
                x = F.relu(conv(x, edge_index))
            x = self.convs[-1](x, edge_index)
            return x

    model = GCN(k, 2 * k, k, n_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # ----------------------------
    # Augmentations
    # ----------------------------
    def drop_feature(x, drop_prob):
        mask = torch.rand(x.size(1), device=x.device) < drop_prob
        x = x.clone()
        x[:, mask] = 0
        return x

    def augment(x, edge_index):
        e, _ = dropout_edge(edge_index, p=drop_edge_rate)
        x_aug = drop_feature(x, drop_feature_rate)
        return x_aug, e

    print(f"[CCA-SSG] Training | epochs={epochs}")

    start = time.time()

    # ----------------------------
    # Training loop
    # ----------------------------
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        # Two augmented views
        x1, e1 = augment(x, edge_index)
        x2, e2 = augment(x, edge_index)

        h1 = model(x1, e1)
        h2 = model(x2, e2)

        # Normalize (important for CCA)
        z1 = (h1 - h1.mean(0)) / (h1.std(0) + 1e-9)
        z2 = (h2 - h2.mean(0)) / (h2.std(0) + 1e-9)

        N = n

        # Cross-correlation
        c = torch.mm(z1.T, z2) / N
        c1 = torch.mm(z1.T, z1) / N
        c2 = torch.mm(z2.T, z2) / N

        # Loss
        loss_inv = -torch.diagonal(c).sum()

        I = torch.eye(k, device=device)
        loss_dec1 = (I - c1).pow(2).sum()
        loss_dec2 = (I - c2).pow(2).sum()

        loss = loss_inv + lambd * (loss_dec1 + loss_dec2)

        loss.backward()
        optimizer.step()

        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"  Epoch {epoch+1:03d}/{epochs} | Loss = {loss.item():.4f}")

    # ----------------------------
    # Final embeddings
    # ----------------------------
    model.eval()
    with torch.no_grad():
        E = model(x, edge_index).cpu().numpy()

    print(f"[CCA-SSG] Total runtime: {time.time() - start:.2f} seconds.")
    return E


def random_embedding(n_nodes, k=DEFAULT_EMB_DIM, seed=None):
    set_all_seeds(seed)
    start = time.time()
    rng = np.random.RandomState(seed)
    E = rng.randn(n_nodes, k)
    print(f"[Random] Total runtime: {time.time() - start:.2f} seconds.")
    return E


def given_embedding(features, seed=None):
    set_all_seeds(seed)
    start = time.time()
    E = np.array(features, dtype=float)
    print(f"[Given] Total runtime: {time.time() - start:.2f} seconds.")
    return E


def vgae_embedding(pyg_data, k=DEFAULT_EMB_DIM, epochs=100, device="cpu", seed=42):
    set_all_seeds(seed)
    start = time.time()
    device = torch.device(device)
    num_nodes = pyg_data.num_nodes
    x = torch.eye(num_nodes, device=device)
    edge_index = pyg_data.edge_index.to(device)

    class Encoder(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv1 = PyG_GCNConv(in_channels, 2 * out_channels)
            self.conv_mu = PyG_GCNConv(2 * out_channels, out_channels)
            self.conv_logstd = PyG_GCNConv(2 * out_channels, out_channels)

        def forward(self, x, edge_index):
            x = torch.relu(self.conv1(x, edge_index))
            mu = self.conv_mu(x, edge_index)
            logstd = self.conv_logstd(x, edge_index)
            return mu, logstd

    model = PyG_VGAE(Encoder(num_nodes, k)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        z = model.encode(x, edge_index)
        loss = model.recon_loss(z, edge_index) + model.kl_loss() / num_nodes
        loss.backward()
        opt.step()
    model.eval()
    E = model.encode(x, edge_index).detach().cpu().numpy()
    print(f"[VGAE] Total runtime: {time.time() - start:.2f} seconds.")
    return E


def dgi_embedding(pyg_data, k=DEFAULT_EMB_DIM, epochs=100, device="cpu", seed=42):
    set_all_seeds(seed)
    start = time.time()
    device = torch.device(device)
    x = torch.randn(pyg_data.num_nodes, k, device=device)
    edge_index = pyg_data.edge_index.to(device)

    class Encoder(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = PyG_GCNConv(in_channels, out_channels)

        def forward(self, x, edge_index):
            return torch.relu(self.conv(x, edge_index))

    model = DeepGraphInfomax(
        hidden_channels=k,
        encoder=Encoder(k, k),
        summary=lambda z, *args, **kwargs: torch.sigmoid(z.mean(dim=0)),
        corruption=lambda x, edge_index: (x[torch.randperm(x.size(0))], edge_index)
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pos_z, neg_z, summary = model(x, edge_index)
        loss = model.loss(pos_z, neg_z, summary)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        z, _, _ = model(x, edge_index)
    print(f"[DGI] Total runtime: {time.time() - start:.2f} seconds.")
    return z.cpu().numpy()


class Encoder(nn.Module):
    """
    Multi-layer GCN encoder used in GRACE.
    """
    def __init__(self, in_channels, out_channels, activation, base_model=PyG_GCNConv, k=2):
        super(Encoder, self).__init__()
        self.k = k
        self.activation = activation
        self.convs = nn.ModuleList()
        self.convs.append(base_model(in_channels, 2 * out_channels))
        for _ in range(1, k - 1):
            self.convs.append(base_model(2 * out_channels, 2 * out_channels))
        self.convs.append(base_model(2 * out_channels, out_channels))

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = self.activation(conv(x, edge_index))
        return x


class Model(nn.Module):
    """
    GRACE model wrapper: encoder + projection + contrastive loss.
    """
    def __init__(self, encoder, num_hidden, num_proj_hidden, tau=0.5):
        super(Model, self).__init__()
        self.encoder = encoder
        self.tau = tau
        self.fc1 = nn.Linear(num_hidden, num_proj_hidden)
        self.fc2 = nn.Linear(num_proj_hidden, num_hidden)

    def forward(self, x, edge_index):
        return self.encoder(x, edge_index)

    def projection(self, z):
        return self.fc2(F.elu(self.fc1(z)))

    def sim(self, z1, z2):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def semi_loss(self, z1, z2):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))
        return -torch.log(
            between_sim.diag() /
            (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag())
        )

    def loss(self, z1, z2, batch_size=0):
        h1, h2 = self.projection(z1), self.projection(z2)
        l1 = self.semi_loss(h1, h2)
        l2 = self.semi_loss(h2, h1)
        ret = (l1 + l2) * 0.5
        return ret.mean()


def drop_feature(x, drop_prob):
    """
    Feature dropout for GRACE augmentations.
    """
    drop_mask = torch.empty((x.size(1),), dtype=torch.float32, device=x.device).uniform_(0, 1) < drop_prob
    x = x.clone()
    x[:, drop_mask] = 0
    return x


def grace_embedding(pyg_data, k=DEFAULT_EMB_DIM, epochs=100, device="cpu", seed=42, tau=0.5, drop_edge_rate=0.2, drop_feature_rate=0.3):
    """
    GRACE (Zhu et al., ICLR 2021) — Adapted for Featureless Graphs
    --------------------------------------------------------------
    Original paper: Zhu et al., "Deep Graph Contrastive Representation Learning" (ICLR 2021)

    This version:
        - Retains the full GRACE contrastive framework:
            - Two independently augmented graph views
            - Edge and feature dropout for stochastic perturbations
            - Symmetric InfoNCE contrastive loss between projected embeddings
            - Two-layer GCN encoder followed by projection head
        - Adapts for featureless graphs by:
            - Replacing node features with random Gaussian initialization
            - Removing normalization and MLP alignment steps that rely on semantic features
            - Discarding the linear evaluation protocol (no downstream classifier)
            - Using fixed temperature τ (no annealing or multi-view sampling)
        - Output:
            - Returns node embeddings E suitable for unsupervised or structural benchmarking

    Effectively, this preserves the **graph-topological contrastive signal** from GRACE
    while discarding any feature-based semantics — making it applicable to
    unlabeled, structure-only graph datasets such as Cora or PubMed.
    """
    set_all_seeds(seed)
    device = torch.device(device)

    n = pyg_data.num_nodes
    edge_index = pyg_data.edge_index.to(device)

    # === Random node features since graph is featureless ===
    x = torch.randn((n, k), device=device)

    # === Define augmentations ===
    from torch_geometric.utils import dropout_edge

    def get_augmented_views(x, edge_index):
        edge_index_1, _ = dropout_edge(edge_index, p=drop_edge_rate)
        edge_index_2, _ = dropout_edge(edge_index, p=drop_edge_rate)
        x_1 = drop_feature(x, drop_feature_rate)
        x_2 = drop_feature(x, drop_feature_rate)
        return (x_1, edge_index_1), (x_2, edge_index_2)

    # === Encoder and model ===
    encoder = Encoder(in_channels=k, out_channels=k, activation=F.relu)
    model = Model(encoder=encoder, num_hidden=k, num_proj_hidden=k, tau=tau).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    print(f"[GRACE] Training with random features | epochs={epochs} | tau={tau}")

    start = time.time()
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        (x1, e1), (x2, e2) = get_augmented_views(x, edge_index)
        z1 = model(x1, e1)
        z2 = model(x2, e2)
        loss = model.loss(z1, z2, batch_size=0)

        loss.backward()
        optimizer.step()

        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"  [GRACE] Epoch {epoch+1:03d}/{epochs} | Loss = {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        E = model(x, edge_index).cpu().numpy()

    print(f"[GRACE] Total runtime: {time.time() - start:.2f} seconds.")
    return E



def sgcl_embedding(pyg_data, k=DEFAULT_EMB_DIM, epochs=100, device="cpu", seed=42,
                   drop_rate=0.2, n_layers=2, tau=0.5):
    """
    SGCL (Subgraph Graph Contrastive Learning) — Adapted from Official Code
    -----------------------------------------------------------------------
    Original paper: Wu et al., "Self-supervised Graph Contrastive Learning for Recommendation"
    Adapted here for featureless, homogeneous graphs (Cora, PubMed, etc.).
    This version:
        - Uses random node initialization instead of user/item embeddings
        - Removes recommendation-specific BPR loss
        - Keeps graph augmentation + subgraph propagation contrast
        - Outputs unified node embeddings E

    Args:
        pyg_data : torch_geometric.data.Data
        k : embedding dimension
        epochs : number of training epochs
        device : 'cpu' or 'cuda'
        seed : reproducibility
        drop_rate : edge dropout rate for graph augmentation
        n_layers : number of GCN propagation layers
        tau : temperature for contrastive loss
    """
    set_all_seeds(seed)
    device = torch.device(device)
    from torch_geometric.nn import GCNConv
    from torch_geometric.utils import dropout_edge

    n = pyg_data.num_nodes
    edge_index = pyg_data.edge_index.to(device)

    # === Random initialization since graph has no features ===
    x = torch.randn((n, k), device=device)

    # === Encoder (simplified SGL propagation) ===
    class SGCLEncoder(nn.Module):
        def __init__(self, in_dim, hidden_dim, out_dim, n_layers):
            super().__init__()
            self.layers = nn.ModuleList()
            self.layers.append(GCNConv(in_dim, hidden_dim))
            for _ in range(n_layers - 2):
                self.layers.append(GCNConv(hidden_dim, hidden_dim))
            self.layers.append(GCNConv(hidden_dim, out_dim))
        def forward(self, x, edge_index):
            for conv in self.layers[:-1]:
                x = F.relu(conv(x, edge_index))
                x = F.dropout(x, p=0.4, training=self.training)
            return self.layers[-1](x, edge_index)

    # === Graph augmentation (edge dropout) ===
    def graph_reconstruction(edge_index, drop_rate=drop_rate):
        e1, _ = dropout_edge(edge_index, p=drop_rate)
        e2, _ = dropout_edge(edge_index, p=drop_rate)
        return e1, e2

    # === Contrastive loss (symmetric InfoNCE) ===
    def contrastive_loss(z1, z2, tau=tau):
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        sim = torch.mm(z1, z2.t()) / tau
        exp_sim = torch.exp(sim)
        pos = torch.diag(exp_sim)
        return -torch.log(pos / (exp_sim.sum(dim=1) - pos + 1e-8)).mean()

    # === Initialize model ===
    model = SGCLEncoder(k, 2 * k, k, n_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    print(f"[SGCL] Training | layers={n_layers} | drop_rate={drop_rate} | tau={tau}")

    start = time.time()
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        e1, e2 = graph_reconstruction(edge_index)
        z1 = model(x, e1)
        z2 = model(x, e2)
        loss = contrastive_loss(z1, z2, tau)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"  [SGCL] Epoch {epoch+1:03d}/{epochs} | Loss = {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        E = model(x, edge_index).cpu().numpy()

    print(f"[SGCL] Total runtime: {time.time() - start:.2f} seconds.")
    return E


# ----------------------------
# FUSE (with runtime logging)
# ----------------------------
def contrastive_fuse_embedding(
    G,
    pairs,
    k=64,
    eta=1e5,
    lambda_contrast=0.75,
    # contrast_margin=0.3,
    iterations=200,
    seed=None,
    verbose=False
):
    """
    Unified Adaptive FUSE (Pair- & Density-Scaled)
    ----------------------------------------------
    Combines both pair-based and density-based scaling to make FUSE stable
    across sparse and dense graphs.

    Key ideas:
    - Adaptive scaling w.r.t number of contrastive pairs (prevents overshooting)
    - Density-aware scaling using average degree (reduces oversmoothing)
    - Same interface as original FUSE (drop-in compatible)

    Args:
        G : networkx Graph
        pairs : numpy array (P, 3) with (i, j, y ∈ {1, -1})
        k : embedding dimension
        eta : base learning rate
        lambda_contrast : base weight for contrastive term
        iterations : number of update iterations
        seed : random seed
        verbose : print progress if True
    """
    set_all_seeds(seed)
    start = time.time()
    if seed is not None:
        np.random.seed(seed)

    n_pairs = len(pairs)
    n = G.number_of_nodes()
    m = G.number_of_edges()
    avg_deg = 2 * m / max(1, n)

    # -----------------------------
    #  Adaptive scaling factors
    # -----------------------------
    # (1) Pair-based: keep stable when #pairs varies
    pair_scale = max(0.25, 5000.0 / max(1, n_pairs))

    # (2) Density-based: avoid oversmoothing for dense graphs
    density_scale = np.clip(1.0 / np.sqrt(avg_deg), 0.05, 1.0)

    # (3) Combined scaling
    scale_factor = pair_scale * density_scale
    eta_scaled = eta * scale_factor
    lambda_scaled = lambda_contrast * (pair_scale / density_scale)

    if verbose:
        print(f"[FUSE] n_pairs={n_pairs}, avg_deg={avg_deg:.2f}")
        print(f"[FUSE] pair_scale={pair_scale:.3f}, density_scale={density_scale:.3f}")
        print(f"[FUSE] eta_scaled={eta_scaled:.2e}, lambda_scaled={lambda_scaled:.3f}")

    # -----------------------------
    # Graph structures
    # -----------------------------
    A = csr_matrix(nx.to_scipy_sparse_array(G, format="csr"))
    degrees = np.array(A.sum(axis=1)).flatten()
    m = float(max(G.number_of_edges(), 1))

    # -----------------------------
    # Initialization
    # -----------------------------
    S = np.random.randn(n, k)
    S, _ = np.linalg.qr(S)

    # -----------------------------
    # Contrastive supervision matrix
    # -----------------------------
    pairs = np.array(pairs, dtype=np.int64)
    i, j, y = pairs[:, 0], pairs[:, 1], pairs[:, 2].astype(np.float64)
    i2 = np.concatenate([i, j])
    j2 = np.concatenate([j, i])
    y2 = np.concatenate([y, y])
    Y = coo_matrix((y2, (i2, j2)), shape=(n, n)).tocsr()

    # Contrastive Laplacian (normalized)
    D_contrast = np.array(np.abs(Y).sum(axis=1)).flatten()
    D_contrast = np.maximum(D_contrast, 1e-12)
    D_inv_sqrt = 1.0 / np.sqrt(D_contrast)
    D_inv_sqrt_mat = sp.diags(D_inv_sqrt)
    L_contrast = sp.eye(n) - D_inv_sqrt_mat @ Y @ D_inv_sqrt_mat

    # -----------------------------
    # Optimization loop
    # -----------------------------
    for it in range(iterations):
        # Structural gradient (preserves modularity)
        neighbor_agg = A @ S
        global_corr = (degrees[:, None] / (2.0 * m)) * S.sum(axis=0)[None, :]
        grad_mod = (1.0 / (2.0 * m)) * (neighbor_agg - global_corr)

        # Contrastive gradient
        grad_con = - (L_contrast @ S) / max(1, n)

        # Combine
        grad_total = grad_mod + lambda_scaled * grad_con

        # Update
        S += eta_scaled * grad_total

        # Normalize row-wise
        S = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)

        if verbose and it % max(1, iterations // 5) == 0:
            grad_norm = np.linalg.norm(grad_total)
            print(f"[Iter {it:03d}] ||grad||={grad_norm:.4f}")

    print(f"[FUSE] Total runtime: {time.time() - start:.2f} seconds.")
    return S

# def contrastive_fuse_embedding(
#     G,
#     pairs,
#     k=64,
#     eta=1e5,
#     lambda_contrast=0.75,
#     # contrast_margin=0.3,
#     iterations=200,
#     seed=None,
#     verbose=False
# ):
#     """
#     Unified Adaptive FUSE (Pair- & Density-Scaled)
#     ----------------------------------------------
#     Combines both pair-based and density-based scaling to make FUSE stable
#     across sparse and dense graphs.

#     Key ideas:
#     - Adaptive scaling w.r.t number of contrastive pairs (prevents overshooting)
#     - Density-aware scaling using average degree (reduces oversmoothing)
#     - Same interface as original FUSE (drop-in compatible)

#     Args:
#         G : networkx Graph
#         pairs : numpy array (P, 3) with (i, j, y ∈ {1, -1})
#         k : embedding dimension
#         eta : base learning rate
#         lambda_contrast : base weight for contrastive term
#         iterations : number of update iterations
#         seed : random seed
#         verbose : print progress if True
#     """
#     set_all_seeds(seed)
#     start = time.time()
#     if seed is not None:
#         np.random.seed(seed)

#     n_pairs = len(pairs)
#     n = G.number_of_nodes()
#     m = G.number_of_edges()
#     avg_deg = 2 * m / max(1, n)

#     # -----------------------------
#     #  Adaptive scaling factors
#     # -----------------------------
#     # (1) Pair-based: keep stable when #pairs varies
#     pair_scale = max(0.25, 5000.0 / max(1, n_pairs))

#     # (2) Density-based: avoid oversmoothing for dense graphs
#     density_scale = np.clip(1.0 / np.sqrt(avg_deg), 0.05, 1.0)

#     # (3) Combined scaling
#     scale_factor = pair_scale * density_scale
#     eta_scaled = eta * scale_factor
#     lambda_scaled = lambda_contrast * (pair_scale / density_scale)

#     if verbose:
#         print(f"[FUSE] n_pairs={n_pairs}, avg_deg={avg_deg:.2f}")
#         print(f"[FUSE] pair_scale={pair_scale:.3f}, density_scale={density_scale:.3f}")
#         print(f"[FUSE] eta_scaled={eta_scaled:.2e}, lambda_scaled={lambda_scaled:.3f}")

#     # -----------------------------
#     # Graph structures
#     # -----------------------------
#     A = csr_matrix(nx.to_scipy_sparse_array(G, format="csr"))
#     degrees = np.array(A.sum(axis=1)).flatten()
#     m = float(max(G.number_of_edges(), 1))

#     # -----------------------------
#     # Initialization
#     # -----------------------------
#     S = np.random.randn(n, k)
#     S, _ = np.linalg.qr(S)

#     # -----------------------------
#     # Contrastive supervision matrix
#     # -----------------------------
#     pairs = np.array(pairs, dtype=np.int64)
#     i, j, y = pairs[:, 0], pairs[:, 1], pairs[:, 2].astype(np.float64)
#     i2 = np.concatenate([i, j])
#     j2 = np.concatenate([j, i])
#     y2 = np.concatenate([y, y])
#     Y = coo_matrix((y2, (i2, j2)), shape=(n, n)).tocsr()

#     # Contrastive Laplacian (normalized)
#     D_contrast = np.array(np.abs(Y).sum(axis=1)).flatten()
#     D_contrast = np.maximum(D_contrast, 1e-12)
#     D_inv_sqrt = 1.0 / np.sqrt(D_contrast)
#     D_inv_sqrt_mat = sp.diags(D_inv_sqrt)
#     L_contrast = sp.eye(n) - D_inv_sqrt_mat @ Y @ D_inv_sqrt_mat

#     # -----------------------------
#     # Optimization loop
#     # -----------------------------
#     for it in range(iterations):
#         # Exact modularity gradient
#         B = A.toarray() - np.outer(degrees, degrees) / (2.0 * m)
#         grad_mod = (B @ S) / (2.0 * m)

#         # Contrastive gradient
#         grad_con = - (L_contrast @ S) / max(1, n)

#         # Combine
#         grad_total = grad_mod + lambda_scaled * grad_con

#         # Update
#         S += eta_scaled * grad_total

#         # Normalize row-wise
#         S = S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)

#         if verbose and it % max(1, iterations // 5) == 0:
#             grad_norm = np.linalg.norm(grad_total)
#             print(f"[Iter {it:03d}] ||grad||={grad_norm:.4f}")

#     print(f"[FUSE] Total runtime: {time.time() - start:.2f} seconds.")
#     return S



# ----------------------------
# Evaluation utilities
# ----------------------------
def evaluate_contrastive_embeddings(E, pairs, test_size=0.3, seed=42):
    set_all_seeds(seed)
    pairs = np.array(pairs)
    X = np.hstack([E[pairs[:, 0].astype(int)], E[pairs[:, 1].astype(int)]])
    y = (pairs[:, 2] == 1).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    return {"accuracy": float(acc), "f1": float(f1)}


# ----------------------------
# Evaluate GNN-based classifiers
# ----------------------------
def evaluate_contrastive_embeddings(E, train_pairs=None, test_pairs=None, pairs=None, seed=42):
    """
    Evaluate pair embeddings via logistic regression WITHOUT leaking nodes.
    -----------------------------------------------------------------------
    Either provide (train_pairs, test_pairs) separately, or a single `pairs` array
    which will be internally split. Each pair row: (i, j, y) with y in {+1, -1}.
    """
    set_all_seeds(seed)

    if pairs is not None and (train_pairs is None and test_pairs is None):
        X_all = np.hstack([E[pairs[:, 0].astype(int)], E[pairs[:, 1].astype(int)]])
        y_all = (pairs[:, 2] == 1).astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.3, random_state=seed, stratify=y_all)
    else:
        assert train_pairs is not None and test_pairs is not None, \
            "Provide either `pairs` or (`train_pairs`,`test_pairs`)."
        X_train = np.hstack([E[train_pairs[:, 0].astype(int)], E[train_pairs[:, 1].astype(int)]])
        y_train = (train_pairs[:, 2] == 1).astype(int)
        X_test = np.hstack([E[test_pairs[:, 0].astype(int)], E[test_pairs[:, 1].astype(int)]])
        y_test = (test_pairs[:, 2] == 1).astype(int)

    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    return {"accuracy": float(acc), "f1": float(f1)}


def evaluate_contrastive_gnn(
    E,
    pyg_data,
    train_pairs,
    test_pairs,
    classifiers=['gcn', 'gat', 'sage'],
    seed=42,
    device='cpu',
    inductive=False
):
    """
    Evaluate node embeddings using GCN/GAT/SAGE contrastive classifiers.
    """
    results = {}
    set_all_seeds(seed)
    device = torch.device(device)

    pyg_data = PyGData(
        x=torch.tensor(E, dtype=torch.float),
        edge_index=pyg_data.edge_index,
        y=pyg_data.y
    )

    for model_name in classifiers:
        try:
            model = ContrastiveGNN(
                encoder_type=model_name,
                input_dim=E.shape[1],
                hidden_dim=E.shape[1] // 2,
                emb_dim=E.shape[1] // 2,
                dropout=0.5
            )

            acc, f1 = train_contrastive_gnn(
                model,
                pyg_data,
                train_pairs=train_pairs,
                test_pairs=test_pairs,
                epochs=100,
                lr=0.001,
                seed=seed,
                device=device,
                inductive=inductive
            )

            results[model_name] = {"accuracy": acc, "f1": f1}
            print(f"     {model_name.upper():<6} | accuracy={acc:.4f} | f1={f1:.4f}")

        except Exception as e:
            print(f"     {model_name.upper():<6} failed: {e}")
            results[model_name] = {"error": str(e)}

    return results



# ----------------------------
# Orchestrator
# ----------------------------

def run_contrastive_benchmark(
    dataset_name,
    seed=42,
    n_pairs=5000,
    emb_dim=64,
    device="cpu",
    embedding_methods=None,
    classifiers=['logistic', 'gcn', 'gat', 'sage'],
    verbose=True,
    fuse_loss_type="logistic",
    inductive=False
):
    """
    Run contrastive benchmark with runtime tracking and safe, formatted printing.
    ---------------------------------------------------------------------------
    Returns:
        results: dict of embedding_name → { classifier_name → {accuracy, f1}, runtime_sec }
    """
    
    # Set global seeds at the very beginning
    set_all_seeds(seed)

    ds = load_dataset(dataset_name, seed=seed)
    G, labels, pyg = ds["G"], ds["labels"], ds["pyg"]
    n = len(labels)

    if embedding_methods is None:
        embedding_methods = ['random', 'deepwalk', 'node2vec', 'vgae', 'dgi', 'fuse']

    # Prepare or load contrastive supervision
    try:
        train_pairs, test_pairs, meta = load_pairs(dataset_name, seed, n_pairs)
        if verbose:
            print(f" Loaded existing pair split for {dataset_name} (seed={seed}, n_pairs={n_pairs})")
    except FileNotFoundError:
        pairs = generate_contrastive_pairs(labels, n_pairs=n_pairs, seed=seed, balanced=True)
        train_pairs, test_pairs = split_pairs(pairs, test_size=0.3, seed=seed, stratify_by_label=True)
        save_pairs(dataset_name, seed, n_pairs, train_pairs, test_pairs)
        meta = None

    results = {}

    for emb_name in embedding_methods:
        if verbose:
            print(f"[{dataset_name}] Training embedding: {emb_name}")

        try:
            start_emb = time.time()

            # ---- Embedding Selection ----
            if emb_name.lower() == 'random':
                E = random_embedding(n, k=emb_dim, seed=seed)

            elif emb_name.lower() == 'given':
                E = given_embedding(pyg.x.numpy(), seed=seed) if pyg.x is not None else random_embedding(n, emb_dim, seed)
                if E.shape[1] != emb_dim:
                    if E.shape[1] > emb_dim:
                        from sklearn.decomposition import TruncatedSVD
                        svd = TruncatedSVD(n_components=emb_dim, random_state=seed)
                        E = svd.fit_transform(E)
                    else:
                        pad = np.zeros((n, emb_dim - E.shape[1]))
                        E = np.hstack([E, pad])

            elif emb_name.lower() == 'deepwalk':
                E = deepwalk_embedding(G, k=emb_dim, seed=seed)

            elif emb_name.lower() == 'node2vec':
                E = node2vec_embedding(G, k=emb_dim, seed=seed, p=0.5, q=2.0)

            elif emb_name.lower() == 'vgae':
                E = vgae_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)

            elif emb_name.lower() == 'dgi':
                E = dgi_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)

            elif emb_name.lower() == 'grace':
                E = grace_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)
                
            elif emb_name.lower() == 'sgcl':
                E = sgcl_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)

            elif emb_name.lower() == 'coles':
                E = coles_embedding(G, k=emb_dim, epochs=100, device=device, seed=seed)

            elif emb_name.lower() == 'cca_ssg':
                E = cca_ssg_embedding(pyg, k=emb_dim, epochs=100, device=device, seed=seed)

            elif emb_name.lower() == 'mvgrl':
                E = mvgrl_embedding(G, k=emb_dim, epochs=100, device=device, seed=seed)

            elif emb_name.lower() in ('fuse', 'c_fuse', 'contrastive_fuse'):
                E = contrastive_fuse_embedding(G, train_pairs, k=emb_dim, seed=seed)

            else:
                raise ValueError(f"Unknown embedding: {emb_name}")

            total_time = time.time() - start_emb

            if verbose:
                print(f"  -> {emb_name} total embedding time: {total_time:.2f} seconds.")

        except Exception as e:
            print(f"Embedding {emb_name} failed: {e}")
            results[emb_name] = {"error": str(e)}
            continue

        # ---- Evaluation ----
        emb_results = {}

        # Logistic regression on pair embeddings (fixed version)
        if 'logistic' in classifiers:
            perf = evaluate_contrastive_embeddings(
                E,
                train_pairs=train_pairs,
                test_pairs=test_pairs,
                seed=seed
            )
            emb_results['logistic'] = perf

        # GNN-based contrastive classification (supports inductive toggle)
        if any(cls in classifiers for cls in ['gcn', 'gat', 'sage']):
            gnn_results = evaluate_contrastive_gnn(
                E,
                pyg,
                train_pairs,
                test_pairs,
                classifiers=[c for c in classifiers if c in ['gcn', 'gat', 'sage']],
                seed=seed,
                device=device,
                inductive=inductive
            )
            emb_results.update(gnn_results)

        emb_results['runtime_sec'] = total_time
        results[emb_name] = emb_results

        # ---- Safe & Formatted Printing ----
        if verbose:
            print(f"  -> {emb_name} results:")
            for cls_name, metrics in emb_results.items():
                if isinstance(metrics, dict):
                    acc = metrics.get("accuracy", 0.0)
                    f1 = metrics.get("f1", 0.0)
                    print(f"     {cls_name:<10} | accuracy={acc:.4f} | f1={f1:.4f}")
                elif isinstance(metrics, (float, int)):
                    print(f"     {cls_name:<10} | {metrics:.4f}")
                else:
                    print(f"     {cls_name:<10} | {metrics}")

    # ---- Final Summary ----
    print("\nFinal Results:")
    for method, classifiers_results in results.items():
        print(f"{method}:")
        for cls_name, metrics in classifiers_results.items():
            if isinstance(metrics, dict):
                acc = metrics.get("accuracy", 0.0)
                f1 = metrics.get("f1", 0.0)
                print(f"  {cls_name:<10} | accuracy={acc:.4f} | f1={f1:.4f}")
            elif isinstance(metrics, (float, int)):
                print(f"  {cls_name:<10} | {metrics:.4f}")
            else:
                print(f"  {cls_name:<10} | {metrics}")

    print("\n---------------------------------------------\n")
    save_pairs_summary()

    return results



def run_comprehensive_benchmark(
    inductive=False,
    datasets=None,
    seeds=None,
    n_pairs_list=None,
    emb_dim=150,
    classifiers=None,
    embedding_methods=None,
    verbose=True
):
    """
    Run comprehensive benchmarking across all datasets, seeds, and pair configurations.
    Automatically stores detailed and summary CSVs.
    -------------------------------------------------------------------------------
    Args:
        inductive : bool
            True = train/test node-disjoint subgraphs (inductive mode)
            False = full-graph training (transductive mode)
        datasets : list[str]
            Datasets to include. Defaults to ["citeseer", "pubmed", "wikics", "photo", "cora"]
        seeds : list[int]
            Random seeds to use. Defaults to [42, 123, 456]
        n_pairs_list : list[int]
            List of numbers of contrastive pairs. Defaults to [5000, 25000, 50000]
        emb_dim : int
            Embedding dimension.
        classifiers : list[str]
            Classifiers to evaluate. Defaults to ['logistic', 'gcn', 'gat', 'sage']
        embedding_methods : list[str]
            Embedding algorithms to benchmark.
        verbose : bool
            Print progress and results.
    """
    # --- Defaults ---
    if datasets is None:
        datasets = ["arxiv"]
    if seeds is None:
        seeds = [42]
    if n_pairs_list is None:
        n_pairs_list = [50000, 100000, 500000]
    if classifiers is None:
        classifiers = ['gcn']
    if embedding_methods is None:
        embedding_methods = ['fuse']

    # --- Setup ---
    os.makedirs("benchmark_results", exist_ok=True)
    total_experiments = len(datasets) * len(seeds) * len(n_pairs_list)
    all_results = []

    print(f" Starting comprehensive benchmark with {total_experiments} experiments...")
    print(f"Mode: {'Inductive' if inductive else 'Transductive'}\n")

    exp_id = 0

    for dataset, seed, n_pairs in product(datasets, seeds, n_pairs_list):
        exp_id += 1
        print(f"\n{'='*90}")
        print(f"Experiment {exp_id}/{total_experiments}")
        print(f"Dataset: {dataset} | Seed: {seed} | Pairs: {n_pairs} | Mode: {'Inductive' if inductive else 'Transductive'}")
        print(f"{'='*90}")

        try:
            results = run_contrastive_benchmark(
                dataset_name=dataset,
                seed=seed,
                n_pairs=n_pairs,
                emb_dim=emb_dim,
                classifiers=classifiers,
                embedding_methods=embedding_methods,
                verbose=verbose,
                inductive=inductive
            )

            # Flatten and record
            for emb_method, emb_results in results.items():
                if "error" in emb_results:
                    for classifier in classifiers:
                        all_results.append({
                            'dataset': dataset,
                            'seed': seed,
                            'n_pairs': n_pairs,
                            'embedding_method': emb_method,
                            'classifier': classifier,
                            'accuracy': None,
                            'f1': None,
                            'runtime_sec': None,
                            'error': emb_results['error'],
                            'mode': 'inductive' if inductive else 'transductive'
                        })
                    continue

                runtime = emb_results.get('runtime_sec', None)
                for classifier in classifiers:
                    if classifier in emb_results:
                        metrics = emb_results[classifier]
                        all_results.append({
                            'dataset': dataset,
                            'seed': seed,
                            'n_pairs': n_pairs,
                            'embedding_method': emb_method,
                            'classifier': classifier,
                            'accuracy': metrics.get('accuracy', None),
                            'f1': metrics.get('f1', None),
                            'runtime_sec': runtime,
                            'error': None,
                            'mode': 'inductive' if inductive else 'transductive'
                        })
                    else:
                        all_results.append({
                            'dataset': dataset,
                            'seed': seed,
                            'n_pairs': n_pairs,
                            'embedding_method': emb_method,
                            'classifier': classifier,
                            'accuracy': None,
                            'f1': None,
                            'runtime_sec': runtime,
                            'error': f"Classifier {classifier} not executed",
                            'mode': 'inductive' if inductive else 'transductive'
                        })

        except Exception as e:
            print(f" Experiment failed: {dataset} | seed={seed} | n_pairs={n_pairs}")
            print(f"Error: {e}")
            for emb_method in embedding_methods:
                for classifier in classifiers:
                    all_results.append({
                        'dataset': dataset,
                        'seed': seed,
                        'n_pairs': n_pairs,
                        'embedding_method': emb_method,
                        'classifier': classifier,
                        'accuracy': None,
                        'f1': None,
                        'runtime_sec': None,
                        'error': str(e),
                        'mode': 'inductive' if inductive else 'transductive'
                    })

    # --- Save results ---
    df = pd.DataFrame(all_results)
    mode_tag = 'inductive' if inductive else 'transductive'
    detailed_csv_path = f"benchmark_results/mod_exact.csv"

    df.to_csv(detailed_csv_path, index=False)

    print(f"\n Detailed results saved to: {detailed_csv_path}")
    print(f"Total experiments completed: {exp_id}/{total_experiments}")
    print(f"Mode: {'Inductive' if inductive else 'Transductive'}")

    return df

def calculate_aggregate_results(detailed_df):
    """Calculate mean, std, and standard error across seeds for each configuration."""
    
    # Filter out failed experiments
    valid_results = detailed_df[detailed_df['error'].isna() & detailed_df['accuracy'].notna()]
    
    if valid_results.empty:
        print(" No valid results to aggregate!")
        return None
    
    # Group and compute statistics
    aggregation = {
        'accuracy_mean': ('accuracy', 'mean'),
        'accuracy_std': ('accuracy', 'std'),
        'accuracy_se': ('accuracy', lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0),
        'f1_mean': ('f1', 'mean'),
        'f1_std': ('f1', 'std'),
        'f1_se': ('f1', lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0),
        'runtime_mean': ('runtime_sec', 'mean'),
        'runtime_std': ('runtime_sec', 'std'),
        'n_seeds': ('seed', 'nunique')
    }
    
    aggregated = valid_results.groupby(
        ['dataset', 'n_pairs', 'embedding_method', 'classifier']
    ).agg(**aggregation).reset_index()
    
    # Create human-readable formatted strings
    aggregated['accuracy_str'] = aggregated.apply(
        lambda x: f"{x['accuracy_mean']:.4f} ± {x['accuracy_std']:.4f}", axis=1
    )
    aggregated['f1_str'] = aggregated.apply(
        lambda x: f"{x['f1_mean']:.4f} ± {x['f1_std']:.4f}", axis=1
    )
    
    return aggregated


def save_aggregated_results(aggregated_df):
    """Save aggregated results (with std across seeds) to CSV."""
    if aggregated_df is None:
        return
    
    base_dir = "benchmark_results"
    os.makedirs(base_dir, exist_ok=True)

    # --- Save detailed CSV with mean/std/se ---
    detailed_path = f"{base_dir}/mod_exact.csv"
    aggregated_df.to_csv(detailed_path, index=False)
    
    # --- Save compact readable version ---
    formatted_cols = [
        'dataset', 'n_pairs', 'embedding_method', 'classifier',
        'accuracy_mean', 'accuracy_std', 'accuracy_str',
        'f1_mean', 'f1_std', 'f1_str',
        'runtime_mean', 'runtime_std', 'n_seeds'
    ]
    formatted_df = aggregated_df[formatted_cols].copy()
    formatted_df['runtime_mean'] = formatted_df['runtime_mean'].round(2)
    formatted_df['runtime_std'] = formatted_df['runtime_std'].round(2)

    formatted_path = f"{base_dir}/mod_exact.csv"
    formatted_df.to_csv(formatted_path, index=False)

    print(f" Aggregated results saved with standard deviations.")
    print(f"   • Detailed CSV:  {detailed_path}")
    print(f"   • Formatted CSV: {formatted_path}")
    
    return formatted_df


def print_summary_statistics(aggregated_df):
    """Print summary statistics including standard deviation across seeds."""
    print(f"\n{'='*80}")
    print("SUMMARY STATISTICS (Mean ± Std across seeds)")
    print(f"{'='*80}")
    
    if aggregated_df is None:
        print("No results to summarize.")
        return
    
    for dataset in aggregated_df['dataset'].unique():
        dataset_data = aggregated_df[aggregated_df['dataset'] == dataset]
        best_acc = dataset_data.loc[dataset_data['accuracy_mean'].idxmax()]
        
        print(f"\n {dataset.upper()} - Best Performance:")
        print(f"   Method: {best_acc['embedding_method']} + {best_acc['classifier']}")
        print(f"   Accuracy: {best_acc['accuracy_mean']:.4f} ± {best_acc['accuracy_std']:.4f}")
        print(f"   F1-score: {best_acc['f1_mean']:.4f} ± {best_acc['f1_std']:.4f}")
        print(f"   Runtime:  {best_acc['runtime_mean']:.2f}s ± {best_acc['runtime_std']:.2f}s "
              f"(from {int(best_acc['n_seeds'])} seeds)")

    # Overall best method across all datasets
    best_overall = aggregated_df.loc[aggregated_df['accuracy_mean'].idxmax()]
    print(f"\n OVERALL BEST METHOD:")
    print(f"   Dataset: {best_overall['dataset']}")
    print(f"   Method:  {best_overall['embedding_method']} + {best_overall['classifier']}")
    print(f"   Accuracy: {best_overall['accuracy_mean']:.4f} ± {best_overall['accuracy_std']:.4f}")
    print(f"   F1-score: {best_overall['f1_mean']:.4f} ± {best_overall['f1_std']:.4f}")
    print(f"   Runtime:  {best_overall['runtime_mean']:.2f}s ± {best_overall['runtime_std']:.2f}s")
    print(f"{'='*80}\n")
