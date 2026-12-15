import os
import random
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Node-only features for Tabular Baselines (without explicit graph neighborhood aggregation)
TABULAR_FEATURES = [
    "loc",
    "fan_in",
    "fan_out",
    "total_coupling",
    "instability",
    "in_cycle",
    "betweenness",
    "pagerank",
    "commits_in_window",
    "churn_in_window",
    "bug_fixes_in_window",
    "coupling_delta_prev",
    "loc_delta_prev",
]

# Full node feature set passed into the Graph Neural Network
GNN_NODE_FEATURES = TABULAR_FEATURES + [
    "avg_neighbor_coupling",
    "neighbor_cycle_ratio",
]


class TemporalGraphSAGE(nn.Module):
    """2-layer GraphSAGE network that aggregates structural risk across module dependencies."""
    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.head = nn.Sequential(
            nn.Linear(hidden_channels + in_channels, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x, edge_index):
        h1 = F.relu(self.conv1(x, edge_index))
        h1 = F.dropout(h1, p=0.3, training=self.training)
        h2 = F.relu(self.conv2(h1, edge_index))
        # Skip-connection concatenating learned neighborhood embedding with original temporal node features
        combined = torch.cat([h2, x], dim=-1)
        return self.head(combined).squeeze(-1)


def build_pyg_snapshots(df: pd.DataFrame, graph_root: str, scaler: StandardScaler) -> list[Data]:
    """Convert each (repo, snapshot_id) row group + .graphml file into a PyTorch Geometric Data graph."""
    pyg_graphs = []
    grouped = df.groupby(["repo", "snapshot_id", "commit_date"])

    for (repo, snap_id, c_date), group in grouped:
        graph_file = os.path.join(graph_root, repo, f"snapshot_{int(snap_id):03d}_{c_date}.graphml")
        if not os.path.exists(graph_file):
            continue

        G_nx = nx.read_graphml(graph_file)
        group = group.reset_index(drop=True)
        mod_to_idx = {mod: idx for idx, mod in enumerate(group["module"])}

        # Build directed + reverse edges so information flows both from callers and callees
        edges = []
        for u, v in G_nx.edges():
            if u in mod_to_idx and v in mod_to_idx:
                edges.append([mod_to_idx[u], mod_to_idx[v]])
                edges.append([mod_to_idx[v], mod_to_idx[u]])

        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        x_scaled = scaler.transform(group[GNN_NODE_FEATURES].fillna(0).values)
        x = torch.tensor(x_scaled, dtype=torch.float)
        y = torch.tensor(group["decay_label"].values, dtype=torch.float)

        data = Data(x=x, edge_index=edge_index, y=y)
        data.repo = repo
        data.snapshot_id = int(snap_id)
        data.modules = group["module"].tolist()
        pyg_graphs.append(data)

    return pyg_graphs


def train_and_eval_gnn(train_graphs: list[Data], test_graphs: list[Data], epochs: int = 35):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = train_graphs[0].x.shape[1]
    model = TemporalGraphSAGE(in_channels=in_dim, hidden_channels=64).to(device)

    # Handle 2.2% class imbalance via positive class weighting
    all_y = torch.cat([g.y for g in train_graphs])
    pos_count = max(all_y.sum().item(), 1.0)
    neg_count = max(len(all_y) - pos_count, 1.0)
    pos_weight = torch.tensor([min(neg_count / pos_count, 15.0)], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)

    train_loader = DataLoader(train_graphs, batch_size=16, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index)
            loss = criterion(logits, batch.y)
            loss.backward()
            optimizer.step()

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for g in test_graphs:
            g = g.to(device)
            probs = torch.sigmoid(model(g.x, g.edge_index)).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(g.y.cpu().numpy())

    return np.array(all_labels), np.array(all_probs), model


def main():
    master_csv = os.path.join("./extracted_data", "MASTER_multi_repo_dataset.csv")
    graph_root = os.path.join("./extracted_data", "graphs")

    if not os.path.exists(master_csv):
        raise FileNotFoundError(f"Could not find {master_csv}. Run 4_multi_repo_miner.py first!")

    df = pd.read_csv(master_csv)

    # Cross-repository split: hold out 3 unseen repositories for testing
    repos = sorted(df["repo"].unique())
    test_repos = repos[-3:]  # e.g., last 3 repos alphabetically
    train_repos = [r for r in repos if r not in test_repos]

    train_df = df[df["repo"].isin(train_repos)].copy()
    test_df = df[df["repo"].isin(test_repos)].copy()

    print("=" * 72)
    print("RQ1: CROSS-REPOSITORY ARCHITECTURAL DECAY PREDICTION")
    print("=" * 72)
    print(f"Train Repos ({len(train_repos)}): {train_repos}")
    print(f"Test  Repos ({len(test_repos)}): {test_repos}")
    print(f"Train Rows: {len(train_df)} ({int(train_df['decay_label'].sum())} decay cases)")
    print(f"Test  Rows: {len(test_df)} ({int(test_df['decay_label'].sum())} decay cases)\n")

    X_train, y_train = train_df[TABULAR_FEATURES].fillna(0), train_df["decay_label"].values
    X_test, y_test = test_df[TABULAR_FEATURES].fillna(0), test_df["decay_label"].values

    baselines = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=8, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=SEED
        ),
    }

    results = []

    for name, clf in baselines.items():
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        # Pick threshold yielding top ~8% highest risk predictions for fair precision/recall comparison
        thresh = np.quantile(probs, 0.92)
        preds = (probs >= thresh).astype(int)

        results.append({
            "Model": name,
            "ROC-AUC": roc_auc_score(y_test, probs),
            "PR-AUC": average_precision_score(y_test, probs),
            "Precision@Top8%": precision_score(y_test, preds, zero_division=0),
            "Recall@Top8%": recall_score(y_test, preds, zero_division=0),
            "F1": f1_score(y_test, preds, zero_division=0),
        })

    # Fit scaler strictly on training graphs for GNN
    gnn_scaler = StandardScaler()
    gnn_scaler.fit(train_df[GNN_NODE_FEATURES].fillna(0).values)

    print("Building PyTorch Geometric dependency graphs...")
    train_graphs = build_pyg_snapshots(train_df, graph_root, gnn_scaler)
    test_graphs = build_pyg_snapshots(test_df, graph_root, gnn_scaler)

    print(f"Training TemporalGraphSAGE on {len(train_graphs)} graphs...")
    gnn_y, gnn_probs, _ = train_and_eval_gnn(train_graphs, test_graphs, epochs=35)
    gnn_thresh = np.quantile(gnn_probs, 0.92)
    gnn_preds = (gnn_probs >= gnn_thresh).astype(int)

    results.append({
        "Model": "Temporal GraphSAGE (GNN)",
        "ROC-AUC": roc_auc_score(gnn_y, gnn_probs),
        "PR-AUC": average_precision_score(gnn_y, gnn_probs),
        "Precision@Top8%": precision_score(gnn_y, gnn_preds, zero_division=0),
        "Recall@Top8%": recall_score(gnn_y, gnn_preds, zero_division=0),
        "F1": f1_score(gnn_y, gnn_preds, zero_division=0),
    })

    res_df = pd.DataFrame(results)
    print("\n" + res_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Save benchmark table for thesis/dashboard
    res_df.to_csv("./extracted_data/model_benchmark_results.csv", index=False)

    # Full Multi-Repo RQ2 Statistical Validation
    print("\n" + "=" * 72)
    print("RQ2: MULTI-REPO MAINTENANCE IMPACT VALIDATION (ALL 24,414 ROWS)")
    print("=" * 72)
    decayed = df[df["decay_label"] == 1]
    healthy = df[df["decay_label"] == 0]

    for metric, label in [
        ("future_bug_fixes", "Future Bug-Fix Commits (Next 6 Mos)"),
        ("future_churn", "Future Code Churn Lines (Next 6 Mos)"),
    ]:
        stat, p_val = mannwhitneyu(decayed[metric], healthy[metric], alternative="greater")
        rho, _ = spearmanr(df["decay_label"], df[metric])
        print(f"\n{label}:")
        print(f"  Decaying Modules (n={len(decayed)}): Mean = {decayed[metric].mean():.2f}, Median = {decayed[metric].median():.1f}")
        print(f"  Healthy  Modules (n={len(healthy)}): Mean = {healthy[metric].mean():.2f}, Median = {healthy[metric].median():.1f}")
        print(f"  Mann-Whitney U p-value = {p_val:.4e} | Spearman r = {rho:.3f}")


if __name__ == "__main__":
    main()