import os
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score


FEATURE_COLS = [
    "loc",
    "fan_in",
    "fan_out",
    "total_coupling",
    "instability",
    "in_cycle",
    "betweenness",
    "commits_in_window",
    "churn_in_window",
    "bug_fixes_in_window",
    "coupling_delta_prev",
    "loc_delta_prev",
]


def evaluate_rq1_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Train and evaluate baseline ML models using a chronological 75/25 snapshot split."""
    df = df.sort_values("snapshot_id").reset_index(drop=True)

    # Chronological split: train on older history, test on recent future snapshots
    unique_snaps = sorted(df["snapshot_id"].unique())
    split_idx = int(len(unique_snaps) * 0.75)
    cutoff_snap = unique_snaps[split_idx]

    train_df = df[df["snapshot_id"] < cutoff_snap].copy()
    test_df = df[df["snapshot_id"] >= cutoff_snap].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df["decay_label"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["decay_label"]

    print("=" * 65)
    print("RQ1: ARCHITECTURAL DECAY PREDICTION (CHRONOLOGICAL SPLIT)")
    print("=" * 65)
    print(f"Train snapshots: < {cutoff_snap} ({len(train_df)} rows, {y_train.sum()} decay cases)")
    print(f"Test  snapshots: >= {cutoff_snap} ({len(test_df)} rows, {y_test.sum()} decay cases)\n")

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }

    best_model = None
    best_auc = -1.0
    best_name = ""

    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        # Use a 0.35 probability threshold to account for ~6-7% class imbalance
        preds = (probs >= 0.35).astype(int)

        auc = roc_auc_score(y_test, probs) if y_test.nunique() > 1 else 0.0
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)

        print(f"{name:<22} | ROC-AUC: {auc:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f}")

        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_name = name

    print(f"\nBest Tabular Baseline: {best_name} (ROC-AUC = {best_auc:.3f})")

    # Show top predictive features if tree-based model won
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
        print("\nTop 5 Most Important Structural Features:")
        for feat, val in importances.head(5).items():
            print(f"  - {feat:<22}: {val:.4f}")

    # Save test predictions for inspection / dashboard later
    test_df["predicted_decay_risk"] = np.round(best_model.predict_proba(X_test)[:, 1], 4)
    return test_df


def evaluate_rq2_maintenance_impact(df: pd.DataFrame):
    """Test whether modules experiencing architectural decay suffer higher future bug-fix burden."""
    print("\n" + "=" * 65)
    print("RQ2: DOES ARCHITECTURAL DECAY INCREASE MAINTENANCE DIFFICULTY?")
    print("=" * 65)

    decayed = df[df["decay_label"] == 1]
    healthy = df[df["decay_label"] == 0]

    for metric, label in [
        ("future_bug_fixes", "Future Bug-Fix Commits (Next 6 Mos)"),
        ("future_churn", "Future Code Churn Lines (Next 6 Mos)"),
    ]:
        mean_dec = decayed[metric].mean()
        mean_hea = healthy[metric].mean()
        med_dec = decayed[metric].median()
        med_hea = healthy[metric].median()

        stat, p_val = mannwhitneyu(decayed[metric], healthy[metric], alternative="greater")
        rho, sp_p = spearmanr(df["decay_label"], df[metric])

        print(f"\nMetric: {label}")
        print(f"  Decaying Modules (n={len(decayed)}): Mean = {mean_dec:.2f}, Median = {med_dec:.1f}")
        print(f"  Healthy  Modules (n={len(healthy)}): Mean = {mean_hea:.2f}, Median = {med_hea:.1f}")
        print(f"  Mann-Whitney U p-value: {p_val:.4e} | Spearman r: {rho:.3f}")


def main():
    input_csv = os.path.join("./extracted_data", "requests_labeled_dataset.csv")
    output_preds = os.path.join("./extracted_data", "requests_test_predictions.csv")

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Could not find {input_csv}. Run 2_label_decay.py first!")

    df = pd.read_csv(input_csv)
    test_preds = evaluate_rq1_prediction(df)
    evaluate_rq2_maintenance_impact(df)

    test_preds.sort_values("predicted_decay_risk", ascending=False).to_csv(output_preds, index=False)
    print(f"\nSaved test predictions to {output_preds}")


if __name__ == "__main__":
    main()