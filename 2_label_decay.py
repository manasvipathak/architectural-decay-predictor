import os
import re
import pandas as pd
from pydriller import Repository

BUG_KEYWORDS = re.compile(r"\b(fix|fixes|fixed|bug|bugs|issue|patch|error|crash|hotfix)\b", re.IGNORECASE)


def mine_commit_churn_and_bugs(repo_path: str, df: pd.DataFrame) -> pd.DataFrame:
    """Walk Git commit history and count commits, code churn, and bug-fix commits per module per snapshot window."""
    snapshots = (
        df[["snapshot_id", "commit_date"]]
        .drop_duplicates()
        .sort_values("snapshot_id")
        .reset_index(drop=True)
    )
    snapshots["commit_date"] = pd.to_datetime(snapshots["commit_date"])

    # Map file_path -> module name from extracted snapshots
    path_to_mod = (
        df[["file_path", "module"]]
        .dropna()
        .drop_duplicates()
        .set_index("file_path")["module"]
        .to_dict()
    )

    records = []
    print(f"Mining commit churn and bug-fix history from {repo_path}...")

    for commit in Repository(repo_path, only_no_merge=True).traverse_commits():
        c_date = pd.Timestamp(commit.committer_date.replace(tzinfo=None))
        is_bug_fix = int(bool(BUG_KEYWORDS.search(commit.msg or "")))

        # Find which snapshot interval this commit falls into
        matched = snapshots[snapshots["commit_date"] <= c_date]
        if matched.empty:
            snap_id = int(snapshots["snapshot_id"].iloc[0])
        else:
            snap_id = int(matched["snapshot_id"].iloc[-1])

        for mod_file in commit.modified_files:
            rel_path = (mod_file.new_path or mod_file.old_path or "").replace("\\", "/")
            if not rel_path.endswith(".py"):
                continue

            mod_name = path_to_mod.get(rel_path)
            if not mod_name:
                continue

            churn = (mod_file.added_lines or 0) + (mod_file.deleted_lines or 0)
            records.append({
                "snapshot_id": snap_id,
                "module": mod_name,
                "commits_in_window": 1,
                "churn_in_window": churn,
                "bug_fixes_in_window": is_bug_fix,
            })

    if not records:
        df["commits_in_window"] = 0
        df["churn_in_window"] = 0
        df["bug_fixes_in_window"] = 0
        return df

    agg = (
        pd.DataFrame(records)
        .groupby(["snapshot_id", "module"], as_index=False)
        .sum()
    )

    merged = df.merge(agg, on=["snapshot_id", "module"], how="left")
    for col in ["commits_in_window", "churn_in_window", "bug_fixes_in_window"]:
        merged[col] = merged[col].fillna(0).astype(int)

    return merged


def generate_decay_labels(df: pd.DataFrame, horizon: int = 2) -> pd.DataFrame:
    """
    Create ground-truth architectural decay labels by looking `horizon` snapshots ahead.
    A module is labeled as decaying (1) if in snapshot t + horizon:
      - Its total coupling increases by >= 2 edges AND >= 25%, OR
      - It enters a new circular dependency (in_cycle goes from 0 -> 1).
    Also tracks future bug-fix burden for RQ2 (maintenance impact validation).
    """
    df = df.sort_values(["module", "snapshot_id"]).reset_index(drop=True)

    # Historical delta features (what changed from previous snapshot t-1 to t)
    df["prev_coupling"] = df.groupby("module")["total_coupling"].shift(1).fillna(df["total_coupling"])
    df["coupling_delta_prev"] = df["total_coupling"] - df["prev_coupling"]
    df["loc_delta_prev"] = df["loc"] - df.groupby("module")["loc"].shift(1).fillna(df["loc"])

    # Future targets at t + horizon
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

    # Drop trailing snapshots where future horizon does not exist yet
    labeled = df.dropna(subset=["future_coupling", "future_in_cycle"]).copy()

    coupling_increase = labeled["future_coupling"] - labeled["total_coupling"]
    pct_increase = coupling_increase / labeled["total_coupling"].replace(0, 1)

    entered_cycle = (labeled["in_cycle"] == 0) & (labeled["future_in_cycle"] == 1)
    sharp_coupling_jump = (coupling_increase >= 2) & (pct_increase >= 0.25)

    labeled["decay_label"] = (entered_cycle | sharp_coupling_jump).astype(int)

    # Drop temporary helper columns
    labeled = labeled.drop(columns=["prev_coupling", "future_coupling", "future_in_cycle"])
    return labeled


def main():
    repo_name = "requests"
    repo_path = os.path.join("./cloned_repos", repo_name)
    input_csv = os.path.join("./extracted_data", f"{repo_name}_node_metrics.csv")
    output_csv = os.path.join("./extracted_data", f"{repo_name}_labeled_dataset.csv")

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Could not find {input_csv}. Run 1_mine_graphs.py first!")

    df = pd.read_csv(input_csv)
    df = mine_commit_churn_and_bugs(repo_path, df)
    labeled_df = generate_decay_labels(df, horizon=2)

    labeled_df.to_csv(output_csv, index=False)

    total = len(labeled_df)
    positives = int(labeled_df["decay_label"].sum())
    print(f"\nDone! Saved {total} labeled rows to {output_csv}")
    print(f"Decay cases (decay_label=1): {positives} ({positives / max(total, 1) * 100:.1f}%)")


if __name__ == "__main__":
    main()