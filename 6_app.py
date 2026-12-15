import ast
import os
import re
import subprocess
import warnings
from collections import Counter
import numpy as np
import pandas as pd
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=SyntaxWarning)

st.set_page_config(
    page_title="ArchGuard AI | Architectural Decay Predictor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS FOR SLEEK DASHBOARD STYLING ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f766e 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 1.2rem;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .badge-pill {
        display: inline-block;
        background: rgba(20, 184, 166, 0.18);
        color: #5eead4;
        border: 1px solid rgba(94, 234, 212, 0.35);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.6rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.18);
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.15);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.05rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BUG_KEYWORDS = re.compile(r"\b(fix|fixes|fixed|bug|bugs|issue|patch|error|crash|hotfix)\b", re.IGNORECASE)

FEATURE_COLS = [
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

FEATURE_LABELS = {
    "loc": "Lines of Code (LOC)",
    "fan_in": "Fan-In (Incoming Dependents)",
    "fan_out": "Fan-Out (Outgoing Imports)",
    "total_coupling": "Total Coupling (Fan-In + Out)",
    "instability": "Instability Index (Ce / (Ca + Ce))",
    "in_cycle": "Circular Dependency Membership",
    "betweenness": "Graph Betweenness Centrality",
    "pagerank": "Graph PageRank Centrality",
    "commits_in_window": "Recent Commit Frequency",
    "churn_in_window": "Recent Code Churn (Lines)",
    "bug_fixes_in_window": "Recent Bug-Fix Commits",
    "coupling_delta_prev": "Coupling Growth vs. Prior Snapshot",
    "loc_delta_prev": "Size Growth vs. Prior Snapshot",
    "avg_neighbor_coupling": "1-Hop Neighbor Avg Coupling",
    "neighbor_cycle_ratio": "1-Hop Neighbor Cycle Ratio",
}


@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    master_path = os.path.join(base_dir, "extracted_data", "MASTER_multi_repo_dataset.csv")
    bench_path = os.path.join(base_dir, "extracted_data", "model_benchmark_results.csv")
    df = pd.read_csv(master_path) if os.path.exists(master_path) else pd.DataFrame()
    bench = pd.read_csv(bench_path) if os.path.exists(bench_path) else pd.DataFrame()
    return df, bench


@st.cache_resource
def train_risk_scorer(df: pd.DataFrame):
    X = df[FEATURE_COLS].fillna(0)
    y = df["decay_label"].values
    clf = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X, y)
    healthy_median = df[df["decay_label"] == 0][FEATURE_COLS].median()
    return clf, healthy_median


def recompute_graph_metrics_and_scores(base_df: pd.DataFrame, G_sim: nx.DiGraph, clf: RandomForestClassifier) -> pd.DataFrame:
    """Recompute structural graph metrics and model risk probabilities on a modified dependency graph."""
    nodes_in_cycles = set()
    for scc in nx.strongly_connected_components(G_sim):
        if len(scc) > 1:
            nodes_in_cycles.update(scc)

    betweenness = nx.betweenness_centrality(G_sim) if len(G_sim) > 0 else {}
    pagerank = nx.pagerank(G_sim) if len(G_sim) > 0 else {}

    sim_df = base_df.copy()
    for idx, row in sim_df.iterrows():
        node = row["module"]
        if node not in G_sim:
            continue
        fan_in = G_sim.in_degree(node)
        fan_out = G_sim.out_degree(node)
        total_coupling = fan_in + fan_out
        instability = round(fan_out / total_coupling, 4) if total_coupling > 0 else 0.0

        neighbors = set(G_sim.predecessors(node)).union(set(G_sim.successors(node)))
        if neighbors:
            avg_nc = sum(G_sim.in_degree(n) + G_sim.out_degree(n) for n in neighbors) / len(neighbors)
            nc_ratio = sum(1 for n in neighbors if n in nodes_in_cycles) / len(neighbors)
        else:
            avg_nc = 0.0
            nc_ratio = 0.0

        sim_df.at[idx, "fan_in"] = fan_in
        sim_df.at[idx, "fan_out"] = fan_out
        sim_df.at[idx, "total_coupling"] = total_coupling
        sim_df.at[idx, "instability"] = instability
        sim_df.at[idx, "in_cycle"] = int(node in nodes_in_cycles)
        sim_df.at[idx, "betweenness"] = round(betweenness.get(node, 0.0), 6)
        sim_df.at[idx, "pagerank"] = round(pagerank.get(node, 0.0), 6)
        sim_df.at[idx, "avg_neighbor_coupling"] = round(avg_nc, 4)
        sim_df.at[idx, "neighbor_cycle_ratio"] = round(nc_ratio, 4)

    sim_df["predicted_risk"] = clf.predict_proba(sim_df[FEATURE_COLS].fillna(0))[:, 1]
    return sim_df


def explain_module_risk(row: pd.Series, clf: RandomForestClassifier, healthy_median: pd.Series) -> pd.DataFrame:
    base_prob = float(row["predicted_risk"])
    impacts = []
    for feat in FEATURE_COLS:
        counterfactual = row[FEATURE_COLS].copy()
        counterfactual[feat] = healthy_median[feat]
        cf_df = pd.DataFrame([counterfactual.values], columns=FEATURE_COLS).fillna(0)
        cf_prob = float(clf.predict_proba(cf_df)[0, 1])
        delta = (base_prob - cf_prob) * 100.0
        impacts.append({
            "Factor": FEATURE_LABELS.get(feat, feat),
            "Module Value": round(float(row[feat]), 3),
            "Healthy Median": round(float(healthy_median[feat]), 3),
            "Risk Contribution (%)": round(delta, 2),
        })
    impact_df = pd.DataFrame(impacts)
    impact_df["abs_val"] = impact_df["Risk Contribution (%)"].abs()
    return impact_df.sort_values("abs_val", ascending=False).drop(columns=["abs_val"])


def generate_refactoring_advice(row: pd.Series, G: nx.DiGraph | None) -> list[dict]:
    advice = []
    mod = row["module"]

    if int(row.get("in_cycle", 0)) == 1:
        cycle_str = "Circular import loop detected."
        if G is not None and mod in G:
            try:
                cycle_edges = nx.find_cycle(G, source=mod, orientation="original")
                path_nodes = [e[0] for e in cycle_edges] + [cycle_edges[-1][1]]
                cycle_str = " → ".join(path_nodes)
            except nx.NetworkXNoCycle:
                pass
        advice.append({
            "Severity": "HIGH",
            "Smell / Bottleneck": "Circular Dependency Cycle",
            "Evidence": f"Cycle path: {cycle_str}",
            "Recommended Refactoring": "Apply Dependency Inversion: extract shared data models or interfaces into a lower-level base module so neither module imports the other directly.",
        })

    if row.get("fan_out", 0) >= 6 and row.get("instability", 0) >= 0.70:
        advice.append({
            "Severity": "HIGH",
            "Smell / Bottleneck": "Unstable God Coordinator (High Fan-Out)",
            "Evidence": f"Fan-out = {int(row['fan_out'])}, Instability = {row['instability']:.2f}",
            "Recommended Refactoring": "Split responsibilities using the Facade or Mediator pattern; group outgoing dependencies behind cohesive sub-service interfaces.",
        })

    if row.get("fan_in", 0) >= 6 and row.get("churn_in_window", 0) >= 80:
        advice.append({
            "Severity": "HIGH",
            "Smell / Bottleneck": "Volatile Core Hub (High Fan-In + Heavy Churn)",
            "Evidence": f"Fan-in = {int(row['fan_in'])} dependents, Recent Churn = {int(row['churn_in_window'])} lines",
            "Recommended Refactoring": "Freeze public function signatures behind an explicit abstraction layer (Stable Abstractions Principle) to insulate downstream callers.",
        })

    if row.get("bus_factor", 2) == 1 and row.get("total_coupling", 0) >= 4:
        advice.append({
            "Severity": "HIGH",
            "Smell / Bottleneck": "Socio-Technical Knowledge Silo (Bus Factor = 1)",
            "Evidence": f"Primary owner holds {row.get('top_owner_share', 1.0):.0%} of commits with Coupling = {int(row['total_coupling'])}",
            "Recommended Refactoring": "Enforce mandatory cross-developer code reviews and pair-refactoring to eliminate single-author architectural bottlenecks.",
        })

    if row.get("neighbor_cycle_ratio", 0) >= 0.35 or row.get("avg_neighbor_coupling", 0) >= 10:
        advice.append({
            "Severity": "MEDIUM",
            "Smell / Bottleneck": "Neighbor Coupling Contagion",
            "Evidence": f"Avg Neighbor Coupling = {row['avg_neighbor_coupling']:.1f}, Neighbor Cycle Ratio = {row['neighbor_cycle_ratio']:.0%}",
            "Recommended Refactoring": "Introduce an Anti-Corruption Layer or narrow adapter imports so local modules do not absorb cascading changes from tightly coupled neighbors.",
        })

    if row.get("loc", 0) >= 500:
        advice.append({
            "Severity": "MEDIUM",
            "Smell / Bottleneck": "Monolithic Module Size",
            "Evidence": f"LOC = {int(row['loc'])} lines",
            "Recommended Refactoring": "Decompose cohesive helper functions/classes into dedicated submodules before additional features accrue.",
        })

    if not advice:
        advice.append({
            "Severity": "LOW",
            "Smell / Bottleneck": "Healthy Structural Profile",
            "Evidence": f"Total Coupling = {int(row['total_coupling'])}, Instability = {row['instability']:.2f}",
            "Recommended Refactoring": "No immediate structural refactoring required; maintain current module boundaries.",
        })

    return advice


def path_to_module(filepath: str) -> str:
    norm = filepath.replace("\\", "/")
    if norm.endswith("/__init__.py"):
        norm = norm[: -len("/__init__.py")]
    elif norm.endswith(".py"):
        norm = norm[: -len(".py")]
    return norm.replace("/", ".")


def resolve_relative_import(current_module: str, level: int, target_module: str | None) -> str:
    parts = current_module.split(".")
    if level > len(parts):
        return ""
    base_parts = parts[:-level]
    if target_module:
        base_parts.extend(target_module.split("."))
    return ".".join(base_parts)


def extract_imports_from_code(source_code: str, current_module: str) -> set[str]:
    imports = set()
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                resolved = resolve_relative_import(current_module, node.level, node.module)
                if resolved:
                    imports.add(resolved)
                for alias in node.names:
                    if resolved:
                        imports.add(f"{resolved}.{alias.name}")
            elif node.module:
                imports.add(node.module)
                for alias in node.names:
                    imports.add(f"{node.module}.{alias.name}")
    return imports


def compute_bus_factor(author_counter: Counter) -> tuple[int, float, int]:
    """Return (bus_factor, top_owner_share, unique_authors) using 50% cumulative commit threshold."""
    total = sum(author_counter.values())
    if total == 0:
        return 1, 1.0, 1
    ranked = author_counter.most_common()
    top_share = ranked[0][1] / total
    cum = 0
    bf = 0
    for _, cnt in ranked:
        cum += cnt
        bf += 1
        if cum / total >= 0.50:
            break
    return bf, round(top_share, 4), len(ranked)


def analyze_custom_git_repo(repo_input: str) -> tuple[pd.DataFrame, nx.DiGraph, str]:
    repo_input = repo_input.strip()
    if repo_input.startswith(("http://", "https://", "git@")):
        repo_name = repo_input.rstrip("/").split("/")[-1].replace(".git", "")
        local_path = os.path.join("./custom_repos", repo_name)
        os.makedirs("./custom_repos", exist_ok=True)
        if not os.path.exists(local_path):
            subprocess.run(["git", "clone", "--depth", "200", "--quiet", repo_input, local_path], check=True)
        else:
            subprocess.run(["git", "-C", local_path, "pull", "--quiet"], check=False)
    else:
        local_path = repo_input
        repo_name = os.path.basename(os.path.abspath(local_path))
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Local directory not found: {local_path}")

    module_to_file = {}
    file_sources = {}

    for root, _, files in os.walk(local_path):
        if any(skip in root.split(os.sep) for skip in [".git", "venv", ".venv", "__pycache__"]):
            continue
        for file in files:
            if file.endswith(".py"):
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, local_path).replace("\\", "/")
                if "/tests/" in f"/{rel_path}" or rel_path.startswith("tests/") or os.path.basename(rel_path).startswith("test_"):
                    continue
                mod_name = path_to_module(rel_path)
                if not mod_name:
                    continue
                try:
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        code = f.read()
                    module_to_file[mod_name] = rel_path
                    file_sources[mod_name] = code
                except OSError:
                    continue

    G = nx.DiGraph()
    known_modules = set(module_to_file.keys())
    for mod_name, rel_path in module_to_file.items():
        G.add_node(mod_name, file_path=rel_path, loc=len(file_sources[mod_name].splitlines()))

    for mod_name, code in file_sources.items():
        for imp in extract_imports_from_code(code, mod_name):
            if imp in known_modules and imp != mod_name:
                G.add_edge(mod_name, imp)
            else:
                parent = imp.rsplit(".", 1)[0] if "." in imp else ""
                if parent in known_modules and parent != mod_name:
                    G.add_edge(mod_name, parent)

    churn_stats = {
        m: {"commits_in_window": 0, "churn_in_window": 0, "bug_fixes_in_window": 0, "authors": Counter()}
        for m in known_modules
    }
    path_to_mod = {v: k for k, v in module_to_file.items()}

    if os.path.exists(os.path.join(local_path, ".git")):
        cmd = ["git", "-C", local_path, "log", "-n", "200", "--no-merges", "--pretty=format:COMMIT|%ae|%s", "--numstat"]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        is_bug = 0
        curr_author = "unknown"
        for line in res.stdout.splitlines():
            if line.startswith("COMMIT|"):
                parts = line.split("|", 2)
                curr_author = parts[1].strip() if len(parts) > 1 else "unknown"
                subj = parts[2] if len(parts) > 2 else ""
                is_bug = int(bool(BUG_KEYWORDS.search(subj)))
            elif "\t" in line:
                parts = line.split("\t")
                if len(parts) == 3:
                    added, deleted, fp = parts
                    mod = path_to_mod.get(fp.replace("\\", "/"))
                    if mod:
                        churn_stats[mod]["commits_in_window"] += 1
                        churn_stats[mod]["churn_in_window"] += (int(added) if added.isdigit() else 0) + (int(deleted) if deleted.isdigit() else 0)
                        churn_stats[mod]["bug_fixes_in_window"] += is_bug
                        churn_stats[mod]["authors"][curr_author] += 1

    nodes_in_cycles = set()
    for scc in nx.strongly_connected_components(G):
        if len(scc) > 1:
            nodes_in_cycles.update(scc)

    betweenness = nx.betweenness_centrality(G) if len(G) > 0 else {}
    pagerank = nx.pagerank(G) if len(G) > 0 else {}

    rows = []
    for node, attrs in G.nodes(data=True):
        fan_in = G.in_degree(node)
        fan_out = G.out_degree(node)
        total_coupling = fan_in + fan_out
        instability = round(fan_out / total_coupling, 4) if total_coupling > 0 else 0.0

        neighbors = set(G.predecessors(node)).union(set(G.successors(node)))
        if neighbors:
            avg_neighbor_coupling = sum(G.in_degree(n) + G.out_degree(n) for n in neighbors) / len(neighbors)
            neighbor_cycle_ratio = sum(1 for n in neighbors if n in nodes_in_cycles) / len(neighbors)
        else:
            avg_neighbor_coupling = 0.0
            neighbor_cycle_ratio = 0.0

        c_info = churn_stats[node]
        bf, top_share, n_authors = compute_bus_factor(c_info["authors"])
        primary_author = c_info["authors"].most_common(1)[0][0] if c_info["authors"] else "N/A"

        rows.append({
            "module": node,
            "file_path": attrs.get("file_path", ""),
            "loc": attrs.get("loc", 0),
            "fan_in": fan_in,
            "fan_out": fan_out,
            "total_coupling": total_coupling,
            "instability": instability,
            "in_cycle": int(node in nodes_in_cycles),
            "betweenness": round(betweenness.get(node, 0.0), 6),
            "pagerank": round(pagerank.get(node, 0.0), 6),
            "commits_in_window": c_info["commits_in_window"],
            "churn_in_window": c_info["churn_in_window"],
            "bug_fixes_in_window": c_info["bug_fixes_in_window"],
            "coupling_delta_prev": 0,
            "loc_delta_prev": 0,
            "avg_neighbor_coupling": round(avg_neighbor_coupling, 4),
            "neighbor_cycle_ratio": round(neighbor_cycle_ratio, 4),
            "bus_factor": bf,
            "top_owner_share": top_share,
            "unique_authors": n_authors,
            "primary_author": primary_author,
        })

    return pd.DataFrame(rows), G, repo_name


def render_health_gauge(score: float, repo_label: str):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score, 1),
            number={"suffix": "/100", "font": {"size": 28}},
            title={"text": f"<b>{repo_label}</b><br><span style='font-size:12px;color:#94a3b8'>Architectural Health Index</span>"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#14b8a6"},
                "bgcolor": "rgba(15, 23, 42, 0.4)",
                "steps": [
                    {"range": [0, 45], "color": "rgba(239, 68, 68, 0.25)"},
                    {"range": [45, 75], "color": "rgba(234, 179, 8, 0.25)"},
                    {"range": [75, 100], "color": "rgba(34, 197, 94, 0.25)"},
                ],
            },
        )
    )
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")


def render_plotly_graph(G: nx.DiGraph, risk_map: dict):
    if len(G.nodes) == 0:
        st.info("No internal Python module imports found in this repository.")
        return

    if len(G.nodes) > 55:
        top_nodes = sorted(G.nodes, key=lambda n: G.degree(n), reverse=True)[:55]
        G = G.subgraph(top_nodes).copy()

    pos = nx.spring_layout(G, seed=42, k=0.65)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=1.1, color="rgba(148, 163, 184, 0.45)"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_color, node_text, node_size = [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        risk = risk_map.get(node, 0.0)
        node_color.append(risk)
        deg = G.degree(node)
        node_size.append(min(13 + deg * 2.5, 38))
        node_text.append(f"<b>{node}</b><br>Decay Risk: {risk:.1%}<br>Connections: {deg}")

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=[n.split(".")[-1] for n in G.nodes()],
        textposition="top center",
        textfont=dict(size=9.5),
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(
            showscale=True,
            colorscale="RdYlGn_r",
            color=node_color,
            cmin=0.0,
            cmax=1.0,
            size=node_size,
            colorbar=dict(title="Decay Risk", thickness=12),
            line=dict(width=1.5, color="#0f172a"),
        ),
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            showlegend=False,
            hovermode="closest",
            margin=dict(b=10, l=10, r=10, t=15),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=450,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        ),
    )
    st.plotly_chart(fig, width="stretch")


def render_hotspot_quadrant(target_df: pd.DataFrame):
    plot_df = target_df.copy()
    plot_df["Cycle Status"] = plot_df["in_cycle"].map({1: "In Circular Cycle", 0: "Acyclic"})
    fig = px.scatter(
        plot_df,
        x="total_coupling",
        y="predicted_risk",
        size="loc",
        color="Cycle Status",
        hover_name="module",
        color_discrete_map={"In Circular Cycle": "#ef4444", "Acyclic": "#14b8a6"},
        labels={
            "total_coupling": "Total Structural Coupling (Fan-In + Fan-Out)",
            "predicted_risk": "Predicted Architectural Decay Risk",
        },
        title="Architectural Hotspot Quadrant (Top-Right = High Coupling + High Decay Risk)",
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color="#eab308", annotation_text="50% Risk Threshold")
    fig.update_layout(height=350, margin=dict(l=15, r=15, t=40, b=15), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")


def render_what_if_simulator(target_df: pd.DataFrame, G: nx.DiGraph | None, clf: RandomForestClassifier, key_prefix: str):
    """Interactive What-If Refactoring Sandbox: simulate removing dependency edges and observe risk reduction."""
    if G is None or len(G.edges) == 0:
        return

    st.divider()
    st.subheader("🧪 What-If Refactoring Simulator (Dependency Decoupling Sandbox)")
    st.write("Select one or more import dependencies below to simulate breaking circular dependencies or decoupling tight hubs before writing code.")

    # Prioritize edges involved in cycles or connected to highest-risk modules
    risk_map = dict(zip(target_df["module"], target_df["predicted_risk"]))
    cycle_nodes = set(target_df[target_df["in_cycle"] == 1]["module"])

    edge_candidates = []
    for u, v in G.edges():
        both_in_cycle = (u in cycle_nodes) and (v in cycle_nodes)
        score = (10.0 if both_in_cycle else 0.0) + risk_map.get(u, 0.0) + risk_map.get(v, 0.0)
        tag = " [CYCLE EDGE]" if both_in_cycle else ""
        edge_candidates.append((score, f"{u}  →  {v}{tag}", (u, v)))

    edge_candidates.sort(key=lambda x: x[0], reverse=True)
    label_to_edge = {item[1]: item[2] for item in edge_candidates}

    selected_labels = st.multiselect(
        "Choose Import Edges to Cut / Invert:",
        options=[item[1] for item in edge_candidates[:60]],
        default=[edge_candidates[0][1]] if edge_candidates else [],
        key=f"{key_prefix}_whatif_edges",
    )

    if selected_labels:
        G_sim = G.copy()
        for lbl in selected_labels:
            u, v = label_to_edge[lbl]
            if G_sim.has_edge(u, v):
                G_sim.remove_edge(u, v)

        sim_df = recompute_graph_metrics_and_scores(target_df, G_sim, clf)

        orig_health = max(0.0, (1.0 - float(target_df["predicted_risk"].mean())) * 100.0)
        new_health = max(0.0, (1.0 - float(sim_df["predicted_risk"].mean())) * 100.0)

        orig_cycles = int(target_df["in_cycle"].sum())
        new_cycles = int(sim_df["in_cycle"].sum())

        orig_high = int((target_df["predicted_risk"] >= 0.5).sum())
        new_high = int((sim_df["predicted_risk"] >= 0.5).sum())

        s1, s2, s3 = st.columns(3)
        s1.metric("Simulated Health Score", f"{new_health:.1f}/100", delta=f"{new_health - orig_health:+.2f} pts")
        s2.metric("Modules in Cycles", f"{new_cycles}", delta=f"{new_cycles - orig_cycles:+d} modules", delta_color="inverse")
        s3.metric("High-Risk Modules (>50%)", f"{new_high}", delta=f"{new_high - orig_high:+d} modules", delta_color="inverse")

        comp = target_df[["module", "predicted_risk", "in_cycle"]].merge(
            sim_df[["module", "predicted_risk", "in_cycle"]],
            on="module",
            suffixes=("_before", "_after"),
        )
        comp["risk_reduction"] = (comp["predicted_risk_after"] - comp["predicted_risk_before"]) * 100.0
        improved = comp[comp["risk_reduction"] < -0.5].sort_values("risk_reduction").head(10)

        if not improved.empty:
            st.markdown("**Top Modules Benefiting from This Refactoring:**")
            improved_disp = improved[["module", "predicted_risk_before", "predicted_risk_after", "risk_reduction", "in_cycle_before", "in_cycle_after"]].copy()
            improved_disp.columns = ["Module", "Before Risk", "After Risk", "Risk Change (%)", "Cycle Before", "Cycle After"]
            st.dataframe(
                improved_disp.style.format({"Before Risk": "{:.1%}", "After Risk": "{:.1%}", "Risk Change (%)": "{:+.1f}%"}),
                width="stretch",
            )


def render_xai_and_advisor_panel(target_df: pd.DataFrame, G: nx.DiGraph | None, clf, healthy_median, key_prefix: str):
    st.divider()
    st.subheader("Explainable AI (XAI) & Automated Refactoring Advisor")

    selected_mod = st.selectbox(
        "Select Module to Inspect Risk Drivers & Refactoring Prescription",
        target_df["module"].tolist(),
        key=f"{key_prefix}_mod_select",
    )
    mod_row = target_df[target_df["module"] == selected_mod].iloc[0]

    left_xai, right_adv = st.columns([1.05, 1.15])

    with left_xai:
        st.markdown(f"**Feature Attribution for `{selected_mod}` ({mod_row['predicted_risk']:.1%} Risk):**")
        attr_df = explain_module_risk(mod_row, clf, healthy_median).head(7)
        fig_attr = px.bar(
            attr_df.iloc[::-1],
            x="Risk Contribution (%)",
            y="Factor",
            orientation="h",
            color="Risk Contribution (%)",
            color_continuous_scale=["#22c55e", "#eab308", "#ef4444"],
            color_continuous_midpoint=0,
            hover_data=["Module Value", "Healthy Median"],
        )
        fig_attr.update_layout(
            height=310,
            margin=dict(l=10, r=10, t=10, b=10),
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_attr, width="stretch")

    with right_adv:
        st.markdown(f"**Prescriptive Refactoring Plan for `{selected_mod}`:**")
        prescriptions = generate_refactoring_advice(mod_row, G)
        for item in prescriptions:
            badge = "🔴" if item["Severity"] == "HIGH" else ("🟠" if item["Severity"] == "MEDIUM" else "🟢")
            with st.container(border=True):
                st.markdown(f"{badge} **{item['Smell / Bottleneck']}** (`{item['Severity']}`)")
                st.caption(item["Evidence"])
                st.write(item["Recommended Refactoring"])


def main():
    df, bench = load_data()

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown("### 🛡️ ArchGuard AI")
        st.caption("Spatio-Temporal Graph Learning for Software Architecture Erosion")
        st.divider()
        st.markdown("**Dataset & Empirical Findings**")
        st.markdown(
            """
            - **Corpus:** 24,414 module-snapshots across 9 Python repositories
            - **Decay Events:** 530 structural erosion instances
            - **RQ2 Proof:** Decaying modules suffer **7.8× higher** future code churn ($p = 7.30 \\times 10^{-243}$)
            """
        )
        st.divider()
        st.markdown("**Quick-Test GitHub Repos**")
        st.code("https://github.com/psf/requests.git", language="text")
        st.code("https://github.com/tornadoweb/tornado.git", language="text")
        st.code("https://github.com/aio-libs/aiohttp.git", language="text")

    # --- HERO HEADER ---
    st.markdown(
        """
        <div class="hero-banner">
            <p class="hero-title">🛡️ Predictive Software Architecture Erosion Dashboard</p>
            <p class="hero-sub">Forecasting Module-Level Coupling Spikes, Circular Dependencies & Maintenance Burden Using Spatio-Temporal Graph Neural Networks</p>
            <div>
                <span class="badge-pill">AST Static Dependency Graphs</span>
                <span class="badge-pill">Temporal GraphSAGE + GRU</span>
                <span class="badge-pill">What-If Refactoring Simulator</span>
                <span class="badge-pill">Bus Factor & XAI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df.empty:
        st.error("Could not find MASTER_multi_repo_dataset.csv in ./extracted_data/.")
        return

    clf, healthy_median = train_risk_scorer(df)
    df["predicted_risk"] = clf.predict_proba(df[FEATURE_COLS].fillna(0))[:, 1]

    tab_live, tab1, tab_cmp, tab2, tab3 = st.tabs([
        "🔍 Analyze Any Git Repo (Live)",
        "🗂️ Pre-Mined Repo Explorer",
        "⚔️ Compare Two Repos",
        "📊 RQ1: Model Benchmarks",
        "📈 RQ2: Developer Maintenance Impact",
    ])

    # --- TAB 0: LIVE CUSTOM GIT REPO ANALYZER ---
    with tab_live:
        col_in, col_btn = st.columns([4.2, 1])
        with col_in:
            repo_input = st.text_input(
                "GitHub URL or Local Path",
                value="https://github.com/psf/requests.git",
                placeholder="Paste any public GitHub URL (https://github.com/...) or local folder path...",
                label_visibility="collapsed",
            )
        with col_btn:
            run_scan = st.button("🚀 Analyze Repo", type="primary", width="stretch")

        if run_scan and repo_input:
            with st.spinner(f"Cloning & parsing Python AST dependencies + Git author ownership for {repo_input}..."):
                try:
                    custom_df, custom_G, r_name = analyze_custom_git_repo(repo_input)
                    if not custom_df.empty:
                        custom_df["predicted_risk"] = clf.predict_proba(custom_df[FEATURE_COLS].fillna(0))[:, 1]
                        custom_df = custom_df.sort_values("predicted_risk", ascending=False).reset_index(drop=True)
                        st.session_state["live_scan"] = (custom_df, custom_G, r_name)
                    else:
                        st.warning("No Python modules found in that repository.")
                except Exception as e:
                    st.error(f"Could not analyze repository: {e}")

        if "live_scan" in st.session_state:
            custom_df, custom_G, r_name = st.session_state["live_scan"]
            health_score = max(0.0, (1.0 - float(custom_df["predicted_risk"].mean())) * 100.0)
            silo_count = int(((custom_df["bus_factor"] == 1) & (custom_df["total_coupling"] >= 4)).sum())

            g_head, k_head = st.columns([1.1, 2.5])
            with g_head:
                render_health_gauge(health_score, r_name)
            with k_head:
                st.markdown("#### Live Architectural & Socio-Technical Telemetry")
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Modules", len(custom_df))
                k2.metric("High-Risk (>50%)", int((custom_df["predicted_risk"] >= 0.5).sum()))
                k3.metric("In Cycles", int(custom_df["in_cycle"].sum()))
                k4.metric("Avg Coupling", f"{custom_df['total_coupling'].mean():.2f}")
                k5.metric("Bus Factor=1 Silos", silo_count)

                csv_bytes = custom_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Full Architectural & Bus-Factor Audit CSV",
                    data=csv_bytes,
                    file_name=f"{r_name}_architectural_audit.csv",
                    mime="text/csv",
                )

            g_col, t_col = st.columns([1.15, 1])
            with g_col:
                st.subheader("Live Module Dependency Graph")
                risk_map = dict(zip(custom_df["module"], custom_df["predicted_risk"]))
                render_plotly_graph(custom_G, risk_map)
            with t_col:
                st.subheader("Highest Decay-Risk Modules & Ownership")
                show_cols = ["module", "predicted_risk", "total_coupling", "in_cycle", "bus_factor", "top_owner_share"]
                st.dataframe(
                    custom_df[show_cols].head(20).style.format({"predicted_risk": "{:.1%}", "top_owner_share": "{:.0%}"}),
                    width="stretch",
                    height=430,
                )

            render_hotspot_quadrant(custom_df)
            render_what_if_simulator(custom_df, custom_G, clf, key_prefix="live")
            render_xai_and_advisor_panel(custom_df, custom_G, clf, healthy_median, key_prefix="live")

    # --- TAB 1: PRE-MINED REPO EXPLORER + EVOLUTION TIMELINE ---
    with tab1:
        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            selected_repo = st.selectbox("Select Repository", sorted(df["repo"].unique()))
        repo_df = df[df["repo"] == selected_repo].copy()

        snap_options = repo_df[["snapshot_id", "commit_date"]].drop_duplicates().sort_values("snapshot_id")
        snap_labels = [f"Snapshot {r.snapshot_id} ({r.commit_date})" for r in snap_options.itertuples()]
        with col_sel2:
            chosen_label = st.selectbox("Select Historical Snapshot", snap_labels, index=len(snap_labels) - 1)
        chosen_snap_id = int(chosen_label.split()[1])

        snap_df = repo_df[repo_df["snapshot_id"] == chosen_snap_id].sort_values("predicted_risk", ascending=False).reset_index(drop=True)
        chosen_date = snap_df["commit_date"].iloc[0]
        snap_health = max(0.0, (1.0 - float(snap_df["predicted_risk"].mean())) * 100.0)

        g_p1, k_p1 = st.columns([1.1, 2.4])
        with g_p1:
            render_health_gauge(snap_health, f"{selected_repo} ({chosen_date})")
        with k_p1:
            st.markdown("#### Snapshot Structural Metrics")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Modules", len(snap_df))
            m2.metric("High-Risk (>50%)", int((snap_df["predicted_risk"] >= 0.5).sum()))
            m3.metric("In Circular Cycles", int(snap_df["in_cycle"].sum()))
            m4.metric("Avg Coupling", f"{snap_df['total_coupling'].mean():.2f}")

        base_dir = os.path.dirname(os.path.abspath(__file__))
        graph_file = os.path.join(base_dir, "extracted_data", "graphs", selected_repo, f"snapshot_{chosen_snap_id:03d}_{chosen_date}.graphml")
        G_snap = nx.read_graphml(graph_file) if os.path.exists(graph_file) else None

        left_col, right_col = st.columns([1.15, 1])
        with left_col:
            st.subheader("Interactive Module Dependency Graph")
            if G_snap is not None:
                risk_lookup = dict(zip(snap_df["module"], snap_df["predicted_risk"]))
                render_plotly_graph(G_snap, risk_lookup)
        with right_col:
            st.subheader("Top At-Risk Modules")
            display_cols = ["module", "predicted_risk", "total_coupling", "in_cycle", "churn_in_window", "decay_label"]
            st.dataframe(
                snap_df[display_cols].head(15).style.format({"predicted_risk": "{:.1%}"}),
                width="stretch",
                height=430,
            )

        # --- TEMPORAL DRIFT EVOLUTION TIMELINE ---
        st.divider()
        st.subheader("⏳ Temporal Architectural Drift Timeline (Multi-Snapshot Evolution)")
        st.write("Track how an individual module's coupling and predicted decay risk evolved across quarterly Git snapshots.")

        timeline_mod = st.selectbox(
            "Select Module to Plot Historical Erosion Trajectory:",
            snap_df["module"].tolist(),
            key="timeline_mod_select",
        )
        mod_hist = repo_df[repo_df["module"] == timeline_mod].sort_values("snapshot_id")

        if len(mod_hist) > 1:
            fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ts.add_trace(
                go.Scatter(
                    x=mod_hist["commit_date"],
                    y=mod_hist["predicted_risk"] * 100.0,
                    name="Predicted Decay Risk (%)",
                    mode="lines+markers",
                    line=dict(color="#ef4444", width=3),
                    marker=dict(size=8),
                ),
                secondary_y=False,
            )
            fig_ts.add_trace(
                go.Bar(
                    x=mod_hist["commit_date"],
                    y=mod_hist["total_coupling"],
                    name="Total Coupling (Fan-In + Out)",
                    marker_color="rgba(20, 184, 166, 0.45)",
                ),
                secondary_y=True,
            )
            fig_ts.update_layout(
                title=f"Evolution of `{timeline_mod}` Across Historical Snapshots",
                height=340,
                margin=dict(l=15, r=15, t=45, b=15),
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            fig_ts.update_yaxes(title_text="Predicted Decay Risk (%)", range=[0, 105], secondary_y=False)
            fig_ts.update_yaxes(title_text="Total Coupling", secondary_y=True)
            st.plotly_chart(fig_ts, width="stretch")

        render_hotspot_quadrant(snap_df)
        render_what_if_simulator(snap_df, G_snap, clf, key_prefix="premined")
        render_xai_and_advisor_panel(snap_df, G_snap, clf, healthy_median, key_prefix="premined")

    # --- TAB 2: SIDE-BY-SIDE REPOSITORY COMPARISON ---
    with tab_cmp:
        st.subheader("⚔️ Cross-Repository Architectural Health Comparison")
        st.write("Compare the latest structural snapshots of any two repositories side-by-side.")

        all_repos = sorted(df["repo"].unique())
        c_left, c_right = st.columns(2)
        with c_left:
            repo_a = st.selectbox("Repository A", all_repos, index=0, key="cmp_a")
        with c_right:
            repo_b = st.selectbox("Repository B", all_repos, index=min(1, len(all_repos) - 1), key="cmp_b")

        def get_latest_snap(r_name: str) -> pd.DataFrame:
            sub = df[df["repo"] == r_name]
            max_sid = sub["snapshot_id"].max()
            return sub[sub["snapshot_id"] == max_sid].copy()

        df_a = get_latest_snap(repo_a)
        df_b = get_latest_snap(repo_b)

        summary_rows = []
        for name, sub in [(repo_a, df_a), (repo_b, df_b)]:
            health = max(0.0, (1.0 - float(sub["predicted_risk"].mean())) * 100.0)
            summary_rows.append({
                "Repository": name,
                "Snapshot Date": sub["commit_date"].iloc[0],
                "Total Modules": len(sub),
                "Health Index (0-100)": round(health, 1),
                "High-Risk Modules (>50%)": int((sub["predicted_risk"] >= 0.5).sum()),
                "Cycle Density (%)": round(float(sub["in_cycle"].mean()) * 100.0, 1),
                "Mean Coupling": round(float(sub["total_coupling"].mean()), 2),
                "Mean Instability": round(float(sub["instability"].mean()), 2),
            })

        cmp_table = pd.DataFrame(summary_rows)
        st.dataframe(cmp_table, width="stretch")

        col_ga, col_gb = st.columns(2)
        with col_ga:
            render_health_gauge(summary_rows[0]["Health Index (0-100)"], repo_a)
            st.markdown(f"**Top 5 Risk Hotspots in `{repo_a}`**")
            st.dataframe(
                df_a.sort_values("predicted_risk", ascending=False)[["module", "predicted_risk", "total_coupling", "in_cycle"]]
                .head(5)
                .style.format({"predicted_risk": "{:.1%}"}),
                width="stretch",
            )
        with col_gb:
            render_health_gauge(summary_rows[1]["Health Index (0-100)"], repo_b)
            st.markdown(f"**Top 5 Risk Hotspots in `{repo_b}`**")
            st.dataframe(
                df_b.sort_values("predicted_risk", ascending=False)[["module", "predicted_risk", "total_coupling", "in_cycle"]]
                .head(5)
                .style.format({"predicted_risk": "{:.1%}"}),
                width="stretch",
            )

    # --- TAB 3: MODEL BENCHMARKS ---
    with tab2:
        st.subheader("Cross-Repository Decay Prediction Performance (RQ1)")
        st.write("Trained on 6 repositories and evaluated on 3 completely unseen repositories.")
        if not bench.empty:
            st.dataframe(
                bench.style.format({c: "{:.3f}" for c in bench.columns if c != "Model"}).highlight_max(
                    subset=[c for c in bench.columns if c != "Model"], color="rgba(20, 184, 166, 0.3)"
                ),
                width="stretch",
            )
            fig_bench = px.bar(
                bench.melt(id_vars="Model", value_vars=["ROC-AUC", "PR-AUC", "F1"]),
                x="Model", y="value", color="variable", barmode="group",
                color_discrete_sequence=["#14b8a6", "#3b82f6", "#f59e0b"],
                labels={"value": "Score", "variable": "Metric"},
                title="Tabular Baselines vs. Spatio-Temporal Graph Neural Networks",
            )
            fig_bench.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_bench, width="stretch")

    # --- TAB 4: RQ2 MAINTENANCE IMPACT ---
    with tab3:
        st.subheader("Empirical Impact of Architectural Decay on Developers (RQ2)")
        st.write(f"Analyzed across **{len(df):,}** module-snapshot observations (**{int(df['decay_label'].sum())}** decay events).")

        c1, c2 = st.columns(2)
        with c1:
            fig_bugs = px.bar(
                df.groupby("decay_label", as_index=False)["future_bug_fixes"].mean(),
                x="decay_label", y="future_bug_fixes",
                color="decay_label",
                color_continuous_scale=["#14b8a6", "#ef4444"],
                labels={"decay_label": "Architectural Decay (0 = Healthy, 1 = Decaying)", "future_bug_fixes": "Avg Future Bug-Fix Commits"},
                title="Future Bug-Fix Commits (Next 6 Months)",
            )
            fig_bugs.update_layout(coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_bugs, width="stretch")

        with c2:
            fig_churn = px.bar(
                df.groupby("decay_label", as_index=False)["future_churn"].mean(),
                x="decay_label", y="future_churn",
                color="decay_label",
                color_continuous_scale=["#14b8a6", "#ef4444"],
                labels={"decay_label": "Architectural Decay (0 = Healthy, 1 = Decaying)", "future_churn": "Avg Future Code Churn (Lines)"},
                title="Future Code Churn Burden (Next 6 Months)",
            )
            fig_churn.update_layout(coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_churn, width="stretch")


if __name__ == "__main__":
    main()