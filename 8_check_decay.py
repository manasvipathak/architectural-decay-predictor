import argparse
import ast
import os
import re
import subprocess
import sys
import warnings
import networkx as nx
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=SyntaxWarning)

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


def extract_imports(source_code: str, current_module: str) -> set[str]:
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


def scan_repository(repo_path: str) -> tuple[pd.DataFrame, nx.DiGraph]:
    module_to_file = {}
    file_sources = {}

    for root, _, files in os.walk(repo_path):
        if any(skip in root.split(os.sep) for skip in [".git", "venv", ".venv", "__pycache__"]):
            continue
        for file in files:
            if file.endswith(".py"):
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, repo_path).replace("\\", "/")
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
        for imp in extract_imports(code, mod_name):
            if imp in known_modules and imp != mod_name:
                G.add_edge(mod_name, imp)
            else:
                parent = imp.rsplit(".", 1)[0] if "." in imp else ""
                if parent in known_modules and parent != mod_name:
                    G.add_edge(mod_name, parent)

    churn_stats = {m: {"commits_in_window": 0, "churn_in_window": 0, "bug_fixes_in_window": 0} for m in known_modules}
    path_to_mod = {v: k for k, v in module_to_file.items()}

    if os.path.exists(os.path.join(repo_path, ".git")):
        cmd = ["git", "-C", repo_path, "log", "-n", "150", "--no-merges", "--pretty=format:COMMIT|%s", "--numstat"]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        is_bug = 0
        for line in res.stdout.splitlines():
            if line.startswith("COMMIT|"):
                is_bug = int(bool(BUG_KEYWORDS.search(line.split("|", 1)[1])))
            elif "\t" in line:
                parts = line.split("\t")
                if len(parts) == 3:
                    added, deleted, fp = parts
                    mod = path_to_mod.get(fp.replace("\\", "/"))
                    if mod:
                        churn_stats[mod]["commits_in_window"] += 1
                        churn_stats[mod]["churn_in_window"] += (int(added) if added.isdigit() else 0) + (int(deleted) if deleted.isdigit() else 0)
                        churn_stats[mod]["bug_fixes_in_window"] += is_bug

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
        })

    return pd.DataFrame(rows), G


def get_actionable_tip(row: pd.Series, G: nx.DiGraph) -> str:
    mod = row["module"]
    if int(row["in_cycle"]) == 1:
        try:
            cycle_edges = nx.find_cycle(G, source=mod, orientation="original")
            path_str = " -> ".join([e[0] for e in cycle_edges] + [cycle_edges[-1][1]])
            return f"Break circular dependency ({path_str}) via Dependency Inversion."
        except nx.NetworkXNoCycle:
            return "Break circular dependency by extracting shared interfaces."
    if row["fan_out"] >= 6 and row["instability"] >= 0.70:
        return "High fan-out coordinator: decouple outgoing imports behind a Facade."
    if row["fan_in"] >= 6 and row["churn_in_window"] >= 80:
        return "Volatile core hub: freeze public API contract to protect callers."
    return "Monitor coupling growth and decompose cohesive submodules."


def main():
    parser = argparse.ArgumentParser(description="CI/CD Architectural Decay Gatekeeper")
    parser.add_argument("--repo", required=True, help="Path to local Python Git repository")
    parser.add_argument("--threshold", type=float, default=0.55, help="Decay risk threshold (0.0 to 1.0)")
    args = parser.parse_args()

    master_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extracted_data", "MASTER_multi_repo_dataset.csv")
    if not os.path.exists(master_csv):
        print(f"[ERROR] Training dataset not found at {master_csv}")
        sys.exit(2)

    train_df = pd.read_csv(master_csv)
    clf = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(train_df[FEATURE_COLS].fillna(0), train_df["decay_label"].values)

    scan_df, G = scan_repository(args.repo)
    if scan_df.empty:
        print("[OK] No Python modules found to analyze.")
        sys.exit(0)

    scan_df["decay_risk"] = clf.predict_proba(scan_df[FEATURE_COLS].fillna(0))[:, 1]
    flagged = scan_df[scan_df["decay_risk"] >= args.threshold].sort_values("decay_risk", ascending=False)

    print("=" * 74)
    print(f"ARCHITECTURAL DECAY CI/CD GATEKEEPER | Repo: {os.path.abspath(args.repo)}")
    print(f"Modules Scanned: {len(scan_df)} | Threshold: {args.threshold:.0%} | Flagged: {len(flagged)}")
    print("=" * 74)

    if flagged.empty:
        print("[PASS] No modules exceed the architectural decay risk threshold.")
        sys.exit(0)

    for row in flagged.itertuples():
        row_s = pd.Series(row._asdict())
        tip = get_actionable_tip(row_s, G)
        print(f"  [RISK {row.decay_risk:5.1%}] {row.module} (Coupling={row.total_coupling}, Cycle={row.in_cycle})")
        print(f"               -> Advice: {tip}")

    print("\n[FAIL] Architectural decay risk threshold exceeded. Refactor flagged modules before merge.")
    sys.exit(1)


if __name__ == "__main__":
    main()