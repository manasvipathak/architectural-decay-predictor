import ast
import os
import re
import subprocess
import warnings
from datetime import timedelta
import networkx as nx
import pandas as pd
from pydriller import Repository, Git

warnings.filterwarnings("ignore", category=SyntaxWarning)

BUG_KEYWORDS = re.compile(r"\b(fix|fixes|fixed|bug|bugs|issue|patch|error|crash|hotfix)\b", re.IGNORECASE)

# 10 active, well-structured Python repositories with rich commit histories
TARGET_REPOS = [
    "https://github.com/pallets/flask.git",
    "https://github.com/encode/httpx.git",
    "https://github.com/Textualize/rich.git",
    "https://github.com/tiangolo/fastapi.git",
    "https://github.com/psf/black.git",
    "https://github.com/pallets/click.git",
    "https://github.com/pallets/jinja.git",
    "https://github.com/pydantic/pydantic.git",
    "https://github.com/encode/starlette.git",
    "https://github.com/pytest-dev/pluggy.git",
]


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


def select_snapshot_commits(repo_path: str, interval_days: int = 90) -> list:
    snapshots = []
    next_snapshot_date = None
    for commit in Repository(repo_path, only_no_merge=True).traverse_commits():
        commit_date = commit.committer_date
        if next_snapshot_date is None or commit_date >= next_snapshot_date:
            snapshots.append(commit)
            next_snapshot_date = commit_date + timedelta(days=interval_days)
    return snapshots


def build_dependency_graph(repo_path: str, commit_hash: str) -> nx.DiGraph:
    git_repo = Git(repo_path)
    git_repo.checkout(commit_hash)

    module_to_file = {}
    file_sources = {}

    for root, _, files in os.walk(repo_path):
        if ".git" in root.split(os.sep):
            continue
        for file in files:
            if file.endswith(".py"):
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, repo_path).replace("\\", "/")
                # Skip test files to focus on core software architecture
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
        loc = len(file_sources[mod_name].splitlines())
        G.add_node(mod_name, file_path=rel_path, loc=loc)

    for mod_name, code in file_sources.items():
        raw_imports = extract_imports_from_code(code, mod_name)
        for imp in raw_imports:
            if imp in known_modules and imp != mod_name:
                G.add_edge(mod_name, imp)
            else:
                parent = imp.rsplit(".", 1)[0] if "." in imp else ""
                if parent in known_modules and parent != mod_name:
                    G.add_edge(mod_name, parent)

    return G


def compute_snapshot_metrics(G: nx.DiGraph, snapshot_idx: int, commit, repo_name: str) -> list[dict]:
    # Linear-time cycle detection via strongly connected components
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

        # Neighborhood structural features (1-hop neighbor coupling averages)
        neighbors = set(G.predecessors(node)).union(set(G.successors(node)))
        if neighbors:
            avg_neighbor_coupling = sum(G.in_degree(n) + G.out_degree(n) for n in neighbors) / len(neighbors)
            neighbor_cycle_ratio = sum(1 for n in neighbors if n in nodes_in_cycles) / len(neighbors)
        else:
            avg_neighbor_coupling = 0.0
            neighbor_cycle_ratio = 0.0

        rows.append({
            "repo": repo_name,
            "snapshot_id": snapshot_idx,
            "commit_hash": commit.hash,
            "commit_date": commit.committer_date.strftime("%Y-%m-%d"),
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
            "avg_neighbor_coupling": round(avg_neighbor_coupling, 4),
            "neighbor_cycle_ratio": round(neighbor_cycle_ratio, 4),
        })

    return rows


def add_fast_commit_churn(repo_path: str, df: pd.DataFrame) -> pd.DataFrame:
    snapshots = (
        df[["snapshot_id", "commit_date"]]
        .drop_duplicates()
        .sort_values("snapshot_id")
        .reset_index(drop=True)
    )
    snapshots["commit_date"] = pd.to_datetime(snapshots["commit_date"])
    snap_dates = snapshots["commit_date"].tolist()
    snap_ids = snapshots["snapshot_id"].tolist()

    path_to_mod = (
        df[["file_path", "module"]]
        .dropna()
        .drop_duplicates()
        .set_index("file_path")["module"]
        .to_dict()
    )

    cmd = [
        "git", "-C", repo_path, "log", "--no-merges",
        "--date=short", "--pretty=format:COMMIT|%ad|%s", "--numstat"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")

    records = []
    current_snap_id = snap_ids[0]
    is_bug_fix = 0

    for line in result.stdout.splitlines():
        if line.startswith("COMMIT|"):
            parts = line.split("|", 2)
            if len(parts) == 3:
                c_date = pd.Timestamp(parts[1])
                is_bug_fix = int(bool(BUG_KEYWORDS.search(parts[2])))
                matched_idx = 0
                for i, s_date in enumerate(snap_dates):
                    if s_date <= c_date:
                        matched_idx = i
                    else:
                        break
                current_snap_id = snap_ids[matched_idx]
        elif "\t" in line:
            parts = line.split("\t")
            if len(parts) == 3:
                added, deleted, filepath = parts
                filepath = filepath.replace("\\", "/")
                mod_name = path_to_mod.get(filepath)
                if not mod_name:
                    continue
                add_int = int(added) if added.isdigit() else 0
                del_int = int(deleted) if deleted.isdigit() else 0
                records.append({
                    "snapshot_id": current_snap_id,
                    "module": mod_name,
                    "commits_in_window": 1,
                    "churn_in_window": add_int + del_int,
                    "bug_fixes_in_window": is_bug_fix,
                })

    if not records:
        for col in ["commits_in_window", "churn_in_window", "bug_fixes_in_window"]:
            df[col] = 0
        return df

    agg = pd.DataFrame(records).groupby(["snapshot_id", "module"], as_index=False).sum()
    merged = df.merge(agg, on=["snapshot_id", "module"], how="left")
    for col in ["commits_in_window", "churn_in_window", "bug_fixes_in_window"]:
        merged[col] = merged[col].fillna(0).astype(int)
    return merged


def label_decay(df: pd.DataFrame, horizon: int = 2) -> pd.DataFrame:
    df = df.sort_values(["module", "snapshot_id"]).reset_index(drop=True)

    df["prev_coupling"] = df.groupby("module")["total_coupling"].shift(1).fillna(df["total_coupling"])
    df["coupling_delta_prev"] = df["total_coupling"] - df["prev_coupling"]
    df["loc_delta_prev"] = df["loc"] - df.groupby("module")["loc"].shift(1).fillna(df["loc"])

    df["future_coupling"] = df.groupby("module")["total_coupling"].shift(-horizon)
    df["future_in_cycle"] = df.groupby("module")["in_cycle"].shift(-horizon)
    df["future_bug_fixes"] = (
        df.groupby("module")["bug_fixes_in_window"]
        .transform(lambda s: s.shift(-1).rolling(horizon, min_periods=1).sum().shift(-(horizon - 1)))
    )
    df["future_churn"] = (
        df.groupby("module")["churn_in_window"]
        .transform(lambda s: s.shift(-1).rolling(horizon, min_periods=1).sum().shift(-(horizon - 1)))
    )

    labeled = df.dropna(subset=["future_coupling", "future_in_cycle"]).copy()
    coupling_increase = labeled["future_coupling"] - labeled["total_coupling"]
    pct_increase = coupling_increase / labeled["total_coupling"].replace(0, 1)

    entered_cycle = (labeled["in_cycle"] == 0) & (labeled["future_in_cycle"] == 1)
    sharp_coupling_jump = (coupling_increase >= 2) & (pct_increase >= 0.25)

    labeled["decay_label"] = (entered_cycle | sharp_coupling_jump).astype(int)
    return labeled.drop(columns=["prev_coupling", "future_coupling", "future_in_cycle"])


def process_single_repo(repo_url: str, clone_dir: str, output_dir: str, interval_days: int = 90) -> pd.DataFrame:
    repo_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
    local_path = os.path.join(clone_dir, repo_name)
    repo_graph_dir = os.path.join(output_dir, "graphs", repo_name)
    os.makedirs(repo_graph_dir, exist_ok=True)

    if not os.path.exists(local_path):
        print(f"\n[Cloning] {repo_url}...")
        subprocess.run(["git", "clone", "--quiet", repo_url, local_path], check=True)

    snapshots = select_snapshot_commits(local_path, interval_days=interval_days)
    print(f"[{repo_name}] Found {len(snapshots)} snapshots. Extracting dependency graphs...")

    rows = []
    default_branch = subprocess.run(
        ["git", "-C", local_path, "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True
    ).stdout.strip() or "main"

    try:
        for idx, commit in enumerate(snapshots):
            date_str = commit.committer_date.strftime("%Y-%m-%d")
            G = build_dependency_graph(local_path, commit.hash)
            nx.write_graphml(G, os.path.join(repo_graph_dir, f"snapshot_{idx:03d}_{date_str}.graphml"))
            rows.extend(compute_snapshot_metrics(G, idx, commit, repo_name))
    finally:
        subprocess.run(["git", "-C", local_path, "checkout", "-f", "-q", default_branch], check=False)

    df = pd.DataFrame(rows)
    df = add_fast_commit_churn(local_path, df)
    labeled_df = label_decay(df, horizon=2)

    repo_csv = os.path.join(output_dir, f"{repo_name}_labeled_dataset.csv")
    labeled_df.to_csv(repo_csv, index=False)
    pos = int(labeled_df["decay_label"].sum())
    print(f"[{repo_name}] Saved {len(labeled_df)} rows ({pos} decay cases, {pos/max(len(labeled_df),1)*100:.1f}%)")
    return labeled_df


def main():
    clone_dir = "./cloned_repos"
    output_dir = "./extracted_data"
    os.makedirs(clone_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    all_dfs = []
    for repo_url in TARGET_REPOS:
        try:
            df_repo = process_single_repo(repo_url, clone_dir, output_dir, interval_days=90)
            all_dfs.append(df_repo)
        except Exception as e:
            print(f"[Error] Skipping {repo_url}: {e}")

    if all_dfs:
        master_df = pd.concat(all_dfs, ignore_index=True)
        master_path = os.path.join(output_dir, "MASTER_multi_repo_dataset.csv")
        master_df.to_csv(master_path, index=False)
        total = len(master_df)
        pos = int(master_df["decay_label"].sum())
        print("\n" + "=" * 65)
        print(f"MULTI-REPO EXTRACTION COMPLETE!")
        print(f"Total Dataset: {total} module-snapshot rows across {len(all_dfs)} repositories")
        print(f"Total Decay Cases: {pos} ({pos / max(total, 1) * 100:.1f}%)")
        print(f"Saved to: {master_path}")
        print("=" * 65)


if __name__ == "__main__":
    main()