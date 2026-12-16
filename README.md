# 🛡️ ArchGuard AI: Predictive Software Architecture Erosion & CI/CD Gatekeeper

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch Geometric](https://img.shields.io/badge/GNN-PyTorch%20Geometric-EE4C2C?logo=pytorch&logoColor=white)](https://pyg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

**ArchGuard AI** is an end-to-end static analysis, spatio-temporal graph learning, and developer decision-support framework designed to **forecast module-level architectural decay** before severe structural degradation occurs.

Unlike traditional linters that only flag existing violations, ArchGuard AI mines historical Abstract Syntax Tree (AST) dependency graphs and Git evolution metrics to predict upcoming coupling spikes and circular dependencies, explain *why* a module is degrading, simulate refactoring fixes, and block high-risk pull requests in CI/CD pipelines.

---

## 📊 Key Empirical Highlights

* **Longitudinal Corpus:** Mined **24,414 module-snapshots** sampled at quarterly intervals across **9 open-source Python repositories**, capturing **530 labeled architectural decay events**.
* **Maintenance Impact Proof (RQ2):** Mann-Whitney U statistical testing confirms that modules experiencing architectural decay suffer **7.8× higher future code churn** ($p = 7.30 \times 10^{-243}$) over subsequent 6-month maintenance windows.
* **Spatio-Temporal Graph Learning (RQ1):** Benchmarked inductive **Temporal GraphSAGE** and a rolling 3-snapshot **Spatio-Temporal GraphSAGE + GRU** model against tabular baselines under strict cross-repository generalization (trained on 6 repositories, evaluated on 3 unseen repositories).
* **Real-World Validation:** Automatically detected active circular dependency loops in **Flask** (`src.flask.globals` $\leftrightarrow$ `src.flask.ctx` and `src.flask.sansio.app` $\leftrightarrow$ `src.flask.logging`) and generated Dependency Inversion refactoring prescriptions.

---

## 🏗️ System Architecture & Pipeline

```text
[Git Repositories (9 Repos)]
       │
       ├──► 1. AST Static Dependency & Git Miner (1_mine_graphs.py, 4_multi_repo_miner.py)
       │         └── Extracts directed import graphs + LOC, churn, bug-fix commits, author history
       │
       ├──► 2. Decay Labeling & Graph Feature Engineering (2_label_decay.py)
       │         └── 24,414 module-snapshots | 530 decay events | 15 structural & contagion features
       │
       ├──► 3. Spatio-Temporal GNN & ML Training (3_train_and_validate.py, 5_gnn_vs_baselines.py, 7_temporal_gru_gnn.py)
       │         └── Cross-repo split (6 train / 3 unseen test) | GraphSAGE + GRU vs. Tabular Baselines
       │
       └──► 4. Interactive Dashboard & CI/CD Gatekeeper (6_app.py, 8_check_decay.py)
                 └── Counterfactual XAI | What-If Edge Simulator | Bus Factor | CLI PR Gatekeeper