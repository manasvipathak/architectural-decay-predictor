import os
import random
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

GNN_NODE_FEATURES = [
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
    "avg_neighbor_coupling",
    "neighbor_cycle_ratio",
]


class SpatioTemporalGraphSAGE_GRU(nn.Module):
    """
    Spatio-Temporal GNN combining 2-layer GraphSAGE (spatial dependency aggregation)
    with a Gated Recurrent Unit (GRU) across T=3 consecutive quarterly snapshots.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 48, dropout: float = 0.3):
        super().__init__()
        self.sage1 = SAGEConv(in_channels, hidden_channels)
        self.sage2 = SAGEConv(hidden_channels, hidden_channels)
        self.gru = nn.GRU(input_size=hidden_channels, hidden_size=hidden_channels, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels + in_channels, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def encode_snapshot(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.sage1(x, edge_index))
        h = F.dropout(h, p=0.25, training=self.training)
        h = F.relu(self.sage2(h, edge_index))
        return h

    def forward(self, seq_x: list[torch.Tensor], seq_edges: list[torch.Tensor], align_indices: list[torch.Tensor]) -> torch.Tensor:
        T = len(seq_x)
        num_target_nodes = seq_x[-1].shape[0]
        device = seq_x[-1].device
        hidden_dim = self.sage2.out_channels

        temporal_seq = torch.zeros((num_target_nodes, T, hidden_dim), device=device)

        for t in range(T):
            snap_emb = self.encode_snapshot(seq_x[t], seq_edges[t])
            idx_map = align_indices[t]
            valid_mask = idx_map >= 0
            temporal_seq[valid_mask, t, :] = snap_emb[idx_map[valid_mask]]

        gru_out, _ = self.gru(temporal_seq)
        final_temporal_emb = gru_out[:, -1, :]

        combined = torch.cat([final_temporal_emb, seq_x[-1]], dim=-1)
        return self.classifier(combined).squeeze(-1)


def build_temporal_windows(
    df: pd.DataFrame, graph_root: str, scaler: StandardScaler, window_len: int = 3
) -> list[dict]:
    """Construct rolling T-snapshot graph sequences (t-2, t-1, t) per repository."""
    sequences = []

    for repo, repo_df in df.groupby("repo"):
        snaps = (
            repo_df[["snapshot_id", "commit_date"]]
            .drop_duplicates()
            .sort_values("snapshot_id")
            .reset_index(drop=True)
        )
        if len(snaps) < window_len:
            continue

        snap_cache = {}
        for row in snaps.itertuples():
            sid = int(row.snapshot_id)
            c_date = row.commit_date
            g_path = os.path.join(graph_root, repo, f"snapshot_{sid:03d}_{c_date}.graphml")
            if not os.path.exists(g_path):
                continue

            sub_df = repo_df[repo_df["snapshot_id"] == sid].reset_index(drop=True)
            G_nx = nx.read_graphml(g_path)
            mod_to_idx = {m: i for i, m in enumerate(sub_df["module"])}

            edges = []
            for u, v in G_nx.edges():
                if u in mod_to_idx and v in mod_to_idx:
                    edges.append([mod_to_idx[u], mod_to_idx[v]])
                    edges.append([mod_to_idx[v], mod_to_idx[u]])

            edge_index = (
                torch.tensor(edges, dtype=torch.long).t().contiguous()
                if edges
                else torch.empty((2, 0), dtype=torch.long)
            )
            x_scaled = scaler.transform(sub_df[GNN_NODE_FEATURES].fillna(0).values)
            x = torch.tensor(x_scaled, dtype=torch.float)
            y = torch.tensor(sub_df["decay_label"].values, dtype=torch.float)

            snap_cache[sid] = {
                "x": x,
                "edge_index": edge_index,
                "y": y,
                "mod_to_idx": mod_to_idx,
                "modules": sub_df["module"].tolist(),
            }

        ordered_sids = sorted(snap_cache.keys())
        for i in range(window_len - 1, len(ordered_sids)):
            win_sids = ordered_sids[i - window_len + 1 : i + 1]
            target_snap = snap_cache[win_sids[-1]]
            target_mods = target_snap["modules"]

            align_indices = []
            for s in win_sids:
                m_map = snap_cache[s]["mod_to_idx"]
                idx_list = [m_map.get(m, -1) for m in target_mods]
                align_indices.append(torch.tensor(idx_list, dtype=torch.long))

            sequences.append({
                "repo": repo,
                "target_sid": win_sids[-1],
                "seq_x": [snap_cache[s]["x"] for s in win_sids],
                "seq_edges": [snap_cache[s]["edge_index"] for s in win_sids],
                "align_indices": align_indices,
                "y": target_snap["y"],
            })

    return sequences


def main():
    master_csv = "./extracted_data/MASTER_multi_repo_dataset.csv"
    graph_root = "./extracted_data/graphs"
    bench_csv = "./extracted_data/model_benchmark_results.csv"

    if not os.path.exists(master_csv):
        raise FileNotFoundError(f"Could not find {master_csv}. Run 4_multi_repo_miner.py first!")

    df = pd.read_csv(master_csv)
    repos = sorted(df["repo"].unique())
    test_repos = repos[-3:]
    train_repos = [r for r in repos if r not in test_repos]

    train_df = df[df["repo"].isin(train_repos)].copy()
    test_df = df[df["repo"].isin(test_repos)].copy()

    scaler = StandardScaler()
    scaler.fit(train_df[GNN_NODE_FEATURES].fillna(0).values)

    print("Building 3-snapshot spatio-temporal sequences (t-2, t-1, t)...")
    train_seqs = build_temporal_windows(train_df, graph_root, scaler, window_len=3)
    test_seqs = build_temporal_windows(test_df, graph_root, scaler, window_len=3)
    print(f"Train windows: {len(train_seqs)} | Test windows: {len(test_seqs)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = len(GNN_NODE_FEATURES)
    model = SpatioTemporalGraphSAGE_GRU(in_channels=in_dim, hidden_channels=48).to(device)

    all_y = torch.cat([s["y"] for s in train_seqs])
    pos_count = max(all_y.sum().item(), 1.0)
    neg_count = max(len(all_y) - pos_count, 1.0)
    pos_weight = torch.tensor([min(neg_count / pos_count, 15.0)], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0025, weight_decay=1e-4)

    print("Training SpatioTemporalGraphSAGE_GRU (30 epochs)...")
    for epoch in range(1, 31):
        model.train()
        random.shuffle(train_seqs)
        total_loss = 0.0
        for seq in train_seqs:
            seq_x = [t.to(device) for t in seq["seq_x"]]
            seq_edges = [e.to(device) for e in seq["seq_edges"]]
            align_idx = [a.to(device) for a in seq["align_indices"]]
            y = seq["y"].to(device)

            optimizer.zero_grad()
            logits = model(seq_x, seq_edges, align_idx)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:02d}/30 | Loss: {total_loss / max(len(train_seqs), 1):.4f}")

    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for seq in test_seqs:
            seq_x = [t.to(device) for t in seq["seq_x"]]
            seq_edges = [e.to(device) for e in seq["seq_edges"]]
            align_idx = [a.to(device) for a in seq["align_indices"]]
            probs = torch.sigmoid(model(seq_x, seq_edges, align_idx)).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(seq["y"].numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)
    thresh = np.quantile(y_prob, 0.92)
    y_pred = (y_prob >= thresh).astype(int)

    gru_row = {
        "Model": "Temporal GraphSAGE + GRU (T=3)",
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
        "Precision@Top8%": precision_score(y_true, y_pred, zero_division=0),
        "Recall@Top8%": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }

    print("\n" + "=" * 72)
    print("ABLATION RESULT: SPATIO-TEMPORAL GRAPHSAGE + GRU (T=3 SNAPSHOTS)")
    print("=" * 72)
    for k, v in gru_row.items():
        if k != "Model":
            print(f"  {k:<18}: {v:.3f}")

    if os.path.exists(bench_csv):
        bench_df = pd.read_csv(bench_csv)
        bench_df = bench_df[bench_df["Model"] != gru_row["Model"]]
        bench_df = pd.concat([bench_df, pd.DataFrame([gru_row])], ignore_index=True)
    else:
        bench_df = pd.DataFrame([gru_row])

    bench_df.to_csv(bench_csv, index=False)
    print("\nUpdated ./extracted_data/model_benchmark_results.csv")
    print("\n" + bench_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()