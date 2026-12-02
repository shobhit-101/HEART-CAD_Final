# CLAUDE.md - Heart-CAD Project Knowledge Base

## Project Overview
This repository implements **QSDO-SC-ANFIS**, an interpretable, self-constructing Adaptive Neuro-Fuzzy Inference System optimized via a novel **Quorum-Sensing Distribution Optimizer (QSDO)** for Coronary Artery Disease (CAD) diagnosis.

The core motivation is solving the medical "black-box" dilemma: while models like XGBoost, SVM, and Random Forest achieve ~80-85% accuracy, their decision paths are hard to audit case-by-case, and post-hoc tools (SHAP/LIME) only provide local approximations. QSDO-SC-ANFIS builds an inherently interpretable, compact Takagi-Sugeno-Kang (TSK) rule base without sacrificing predictive performance.

---

## The Three-Actor Architecture
1. **QSDO (The Architect - Optimizer):**
   - Implemented in `scripts/qsdo_hybrid_anfis.m`.
   - Solves a mixed binary-continuous search problem simultaneously under tiny evaluation budgets ($N_{eval} \le 300$).
   - **Binary model:** Bernoulli marginals give each of the 13 clinical features a selection probability.
   - **Continuous model:** Conditioned truncated Gaussians tune 4 subtractive clustering dials: cluster radius ($r_a$), squash factor ($\eta$), accept ratio ($\epsilon_{up}$), and reject ratio ($\epsilon_{down}$).
   - **Quorum dynamics:** Biological autoinducer progress signal $Q \in [0, 1]$ narrows search (exploitation) during success or triggers dispersal/Lévy jumps when stalled (exploration).
   - **Noise-Aware Incumbent Handling:** Champions are re-evaluated across CV splits to eliminate lucky evaluation noise, cutting F1 variance by 61% compared to PSO.

2. **Subtractive Clustering (The Draftsman - Rule Generator):**
   - Uses QSDO's continuous dials to measure patient data density ($P_i$) and iteratively suppress surrounding points to place cluster centers.
   - Converts cluster centers into rough antecedent Gaussian membership functions and rough IF-THEN rules, preventing exponential rule explosion.

3. **ANFIS (The Tuner - 5-Layer TSK Network):**
   - Layer 1: Fuzzification (Gaussian MFs).
   - Layer 2: Rule firing strength (product/AND gate).
   - Layer 3: Firing strength normalization.
   - Layer 4: Linear TSK consequent parameters (tuned via hybrid least-squares and gradient descent).
   - Layer 5: Aggregation to a single scalar diagnosis risk score $\in [0, 1]$.

---

## STRICT Rules & Anti-Patterns (Crucial for Any Agent)
- **NO Firefly Algorithm (FA):** The Firefly Algorithm was an earlier legacy exploratory method and has been completely **scrapped and removed** from all thesis reports and current work. **Never** mention, resurrect, or recommend FA.
- **Experiment Status:**
  - **Experiment A (Local Benchmark):** Completed and locked. Compares QSDO against PSO and Random Search on standard cohorts (Cleveland, Statlog, Indian).
  - **Experiment B (Global Cohort Harmonization):** Explicitly framed as **ongoing/future work**. Do NOT claim Experiment B is completed.
- **Ground-Truth Selected Features:** QSDO selected **4 features** on the benchmark dataset: `ca` (major vessels), `cp` (chest pain), `slope` (ST segment), and `trestbps` (resting blood pressure). The resulting model uses **only 2 rules**.
- **Membership Function Assets:** Always use `analysis_images/qsdo_mfs/`. **Never** use `analysis_images/anfis_mfs/` (legacy FA plots).

---

## Data & Preprocessing Pipeline
- **Datasets:**
  - `original-data/`: Contains raw CSVs for Cleveland (USA), Statlog (Europe), and Indian (South Asia) cohorts.
  - `processed-data/`: Harmonized and cleaned CSVs.
  - **New prospective cohorts for Experiment B:**
    - `CAIR-CVD-2025 .../`: Bangladesh CVD dataset (2025).
    - `z+alizadeh+sani/`: Iranian CAD dataset (2013).
- **Preprocessing Standards:**
  - **Outlier Capping:** Winsorization strictly at the 99th percentile for continuous physiological variables (e.g., `trestbps`, `chol`).
  - **Normalization:** Fold-specific z-score standardization (`StandardScaler`) applied **strictly inside** cross-validation splits to prevent data leakage.
  - **Cross-Continental Covariate Shift:** Western datasets (Cleveland, Statlog) peak around older age (60) with moderate hypertension; the Indian cohort exhibits younger onset, higher male skew, higher exercise angina (`exang`), and severe hypertension/cholesterol.

---

## Tech Stack & Code Execution
- **Python (3.9+) - Data, Baselines & Analytics:**
  - Dependencies: `pandas`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `scipy`, `statsmodels`.
  - `scripts/processing.py`: Data harmonization and pipeline.
  - `scripts/model_training.py`: Classical ML baselines (SVM, RF, KNN, LR, XGBoost).
  - `scripts/statistical_tests.py`: McNemar's tests and Wilcoxon signed-rank tests.
  - `scripts/distribution_analysis.py`: Cross-cohort KDE and covariate shift visualizations.
- **MATLAB (Fuzzy Logic Toolbox) - Optimization & ANFIS:**
  - `scripts/qsdo_hybrid_anfis.m`: Core QSDO algorithm.
  - `scripts/evaluate_optimizers.m`: 25-seed benchmark evaluation comparing RS, PSO, and QSDO.
  - `scripts/extract_rules_only.m`: Extracts linguistic TSK rules from the trained ANFIS model.
  - `scripts/plot_mfs.m`: Generates membership function plots.

---

## Active Roadmap & Next Tasks
1. **Experiment B Implementation (Global Harmonization Pipeline):**
   - Harmonize features across Cleveland, Indian, Bangladesh (`CAIR-CVD-2025`), and Iran (`z+alizadeh+sani`).
   - Create a clean merging script aligning column schemas, categorical encodings, and clinical ranges.
2. **Extended Benchmark Script:**
   - Incorporate Genetic Algorithm (`ga_hybrid_anfis.m`) into `evaluate_optimizers.m` for complete 4-way statistical benchmarking (RS vs PSO vs GA vs QSDO).
3. **Manuscript Alignment:**
   - Review and update files in `manuscript/` to guarantee 100% alignment with QSDO (and eliminate any remaining historical mentions of FA).
