import ast
import os
import warnings
from datetime import timedelta
import networkx as nx
import pandas as pd
from pydriller import Repository, Git

# Suppress harmless SyntaxWarnings caused by old docstrings in target repositories
warnings.filterwarnings("ignore", category=SyntaxWarning)


def path_to_module(filepath: str) -> str:
    """Convert a relative file path (e.g., 'pkg/sub/mod.py') into a dotted module name."""
    norm = filepath.replace("\\", "/")
    if norm.endswith("/__init__.py"):
        norm = norm[: -len("/__init__.py")]
    elif norm.endswith(".py"):
        norm = norm[: -len(".py")]
    return norm.replace("/", ".")


def resolve_relative_import(current_module: str, level: int, target_module: str | None) -> str:
    """Resolve relative imports (e.g., 'from ..utils import helper') to full internal module names."""
    parts = current_module.split(".")
    if level > len(parts):
        return ""
    base_parts = parts[:-level]
    if target_module:
        base_parts.extend(target_module.split("."))
    return ".".join(base_parts)


def extract_imports_from_code(source_code: str, current_module: str) -> set[str]:
    """Parse Python source code with AST and return all imported module names."""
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


def select_snapshot_commits(repo_url: str, interval_days: int = 90) -> list:
    """Walk commit history and pick one representative commit every `interval_days`."""
    snapshots = []
    next_snapshot_date = None

    print(f"Scanning commit timeline for {repo_url}...")
    for commit in Repository(repo_url, only_no_merge=True).traverse_commits():
        commit_date = commit.committer_date
        if next_snapshot_date is None or commit_date >= next_snapshot_date:
            snapshots.append(commit)
            next_snapshot_date = commit_date + timedelta(days=interval_days)

    return snapshots


def build_dependency_graph(repo_path: str, commit_hash: str) -> nx.DiGraph:
    """Checkout a specific commit and construct a directed internal dependency graph."""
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


def compute_snapshot_metrics(G: nx.DiGraph, snapshot_idx: int, commit) -> list[dict]:
    """Compute structural coupling and cycle metrics for every module in the graph."""
    nodes_in_cycles = set()
    for cycle in nx.simple_cycles(G):
        nodes_in_cycles.update(cycle)

    betweenness = nx.betweenness_centrality(G) if len(G) > 0 else {}
    rows = []

    for node, attrs in G.nodes(data=True):
        fan_in = G.in_degree(node)
        fan_out = G.out_degree(node)
        total_coupling = fan_in + fan_out
        instability = round(fan_out / total_coupling, 4) if total_coupling > 0 else 0.0

        rows.append({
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
        })

    return rows


def run_pipeline(repo_url: str, clone_dir: str, output_dir: str, interval_days: int = 90):
    os.makedirs(clone_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "graphs"), exist_ok=True)

    repo_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
    local_repo_path = os.path.join(clone_dir, repo_name)

    if not os.path.exists(local_repo_path):
        print(f"Cloning {repo_url} into {local_repo_path}...")
        os.system(f"git clone {repo_url} {local_repo_path}")

    snapshots = select_snapshot_commits(local_repo_path, interval_days=interval_days)
    print(f"Selected {len(snapshots)} snapshots (every {interval_days} days).")

    all_metrics = []

    try:
        for idx, commit in enumerate(snapshots):
            date_str = commit.committer_date.strftime("%Y-%m-%d")
            print(f"[{idx + 1}/{len(snapshots)}] Extracting snapshot {date_str} ({commit.hash[:7]})...")

            G = build_dependency_graph(local_repo_path, commit.hash)

            graph_file = os.path.join(output_dir, "graphs", f"snapshot_{idx:03d}_{date_str}.graphml")
            nx.write_graphml(G, graph_file)

            snapshot_rows = compute_snapshot_metrics(G, idx, commit)
            all_metrics.extend(snapshot_rows)
    finally:
        # Safely return cloned repo back to main branch
        try:
            Git(local_repo_path).repo.git.checkout("-f", "main")
        except Exception:
            pass

    df = pd.DataFrame(all_metrics)
    csv_path = os.path.join(output_dir, f"{repo_name}_node_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nDone! Extracted {len(df)} module-snapshot records to {csv_path}")


if __name__ == "__main__":
    REPO_URL = "https://github.com/psf/requests.git"
    run_pipeline(
        repo_url=REPO_URL,
        clone_dir="./cloned_repos",
        output_dir="./extracted_data",
        interval_days=90,
    )