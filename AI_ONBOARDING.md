# AI Agent Onboarding Document: QSDO-Optimized Cardiovascular Disease (CAD) Prediction Project

## 1. Problem Statement & Project Description

**Objective:**
The primary goal of this project is to develop, evaluate, and compare multiple machine learning models and advanced optimization-based Neuro-Fuzzy models for **Cardiovascular Disease (CAD) prediction**. The project emphasizes not just predictive accuracy but also the **interpretability** of the models using a Self-Constructing Adaptive Neuro-Fuzzy Inference System (SC-ANFIS).

**Core Approach:**
We are predicting the presence of cardiovascular disease (binary target) using clinical features (age, sex, chest pain type, blood pressure, cholesterol, etc.). The project compares classical machine learning baselines against advanced meta-heuristic optimized ANFIS models.

## 2. Project Evolution & Stages

### Stage 1: Baseline Machine Learning
- **What we did:** We started by preprocessing three key datasets (Cleveland, Statlog, Indian Cardiovascular). Features were normalized (StandardScaler) and harmonized.
- **Models:** Trained standard ML models including Logistic Regression, SVM, Random Forest, KNN, and XGBoost using Stratified K-Fold CV.
- **Results:** Established baseline performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC) saved in `results/baseline_v1/`.

### Stage 2: Legacy Exploration & Transition to QSDO
- **Note:** An earlier exploratory experiment investigated the Firefly Algorithm (FA). This has been completely deprecated and removed from all thesis submissions and final publications.
- **Rule:** Do NOT use or re-introduce the Firefly Algorithm (`fa_hybrid_anfis.m`).

### Stage 3 (Latest Work): Novel QSDO & Multi-Optimizer Benchmarking
- **What we did:** The project centers around our novel **Quorum Sensing Dependent Optimization (QSDO)** algorithm (`qsdo_hybrid_anfis.m`).
- **How:** We implemented meta-heuristic baselines for rigorous comparison:
  - Random Search (`rs_hybrid_anfis.m`)
  - Particle Swarm Optimization (`pso_hybrid_anfis.m`)
  - Genetic Algorithm (`ga_hybrid_anfis.m`)
  - QSDO (`qsdo_hybrid_anfis.m`)
- **Current Evaluation:** We created `evaluate_optimizers.m` to perform a rigorous, **budget-matched 25-seed evaluation** comparing Random Search, PSO, and our novel QSDO model on the Indian dataset, including Wilcoxon signed-rank statistical tests to validate QSDO's superiority.

## 3. Repository Structure & Navigation Context

For an AI agent parsing this repository, here is the functional map:

```text
CAD-SC/
├── original-data/                 # Raw datasets (Cleveland, Statlog, Indian)
├── processed-data/                # Cleaned, standardized CSVs ready for modeling
├── results/                       # Outputs, CSV predictions, MAT workspaces
├── analysis_images/               # Visualizations (heatmaps, ROC, fuzzy MF plots)
├── QSDO-methodology.pdf           # Core reference document for the novel QSDO math/logic
├── README.md                      # High-level overview of the project and QSDO integration
└── scripts/                       # CORE CODEBASE
    ├── processing.py              # Python script for initial data cleaning
    ├── model_training.py          # Python script for baseline ML models
    ├── statistical_tests.py       # Python script for McNemar's tests
    ├── evaluate_optimizers.m      # [CRITICAL] MATLAB script running 25-seed comparative evaluation
    ├── qsdo_hybrid_anfis.m        # [CRITICAL] MATLAB implementation of novel QSDO algorithm
    ├── pso_hybrid_anfis.m         # MATLAB implementation of PSO baseline
    ├── rs_hybrid_anfis.m          # MATLAB implementation of Random Search baseline
    ├── fa_hybrid_anfis.m          # MATLAB implementation of Firefly Algorithm
    ├── ga_hybrid_anfis.m          # MATLAB implementation of Genetic Algorithm
    └── run_optimizer_ablation.m   # MATLAB script for ablation studies
```

### Context for Code Interactions:
- **Python (Scikit-learn/Pandas):** Used exclusively for data preprocessing, classical baselines, and visualization.
- **MATLAB (Fuzzy Logic Toolbox):** Used exclusively for the ANFIS implementations, Subtractive Clustering (`genfis`), and meta-heuristic optimization loops.

## 4. Latest Work & Results

- **The QSDO Algorithm:** `qsdo_hybrid_anfis.m` is fully implemented, featuring continuous bounds mapping, exploration/exploitation phases, and quorum update logic to prevent premature convergence (noise-aware incumbent handling).
- **Evaluation:** `evaluate_optimizers.m` is actively used to run a 25-seed evaluation using an 80-20 Holdout on the Indian dataset.
- **Results:** The script calculates Mean +/- SD for Accuracy, AUC, and F1 across 25 seeds and explicitly calculates the Wilcoxon signed-rank p-values comparing QSDO directly against PSO.

## 5. Further Improvements & Pending Work

For the incoming AI agent/user, here is where development needs to proceed:

1. **Expanding `evaluate_optimizers.m`:**
   - Currently, it only evaluates RS, PSO, and QSDO.
   - **Task:** Integrate the existing `ga_hybrid_anfis.m` into this 25-seed loop so we have a full 4-way statistical comparison (RS vs PSO vs GA vs QSDO). Do not integrate FA.

2. **Cross-Dataset Validation:**
   - The current `evaluate_optimizers.m` only runs on `indian_processed.csv`.
   - **Task:** Extend the evaluation to run the exact same 25-seed pipeline on `cleveland_processed.csv` and `statlog_processed.csv` to prove QSDO's robustness across datasets.

3. **Ablation Studies Execution:**
   - There is a `run_optimizer_ablation.m` script.
   - **Task:** Ensure it effectively tests the components of the QSDO algorithm (e.g., turning off the quorum sensing or dynamic dispersal) to justify the architectural choices in the manuscript.

4. **Fuzzy Rule Extraction & Interpretability:**
   - QSDO finds the best configuration, but we need to demonstrate *why* it's interpretable.
   - **Task:** Use `extract_rules_only.m` and `plot_mfs.m` on the final QSDO model to generate human-readable medical rules and visualize membership functions for the final manuscript.

5. **Manuscript Updates:**
   - The original manuscript drafts may still be centered around FA-OPT-SC-ANFIS.
   - **Task:** Update the `manuscript/` files to re-center the narrative around QSDO and its superior statistical performance.
