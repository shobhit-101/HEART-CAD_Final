# QSDO-SC-ANFIS: Quorum-Sensing Distribution Optimization of Self-Constructing Neuro-Fuzzy Inference Systems for Cross-Continental CAD Diagnosis

[![Methodology](https://img.shields.io/badge/Architecture-White--Box%20SC--ANFIS-2b6cb0.svg)](#architecture-overview)
[![Optimizer](https://img.shields.io/badge/Optimizer-QSDO%20(Noise--Aware%20EDA)-d9534f.svg)](#qsdo-algorithm)
[![Cohorts](https://img.shields.io/badge/Cohorts-4%20Continents%20(N%3D1%2C870)-2e8b57.svg)](#four-continent-clinical-harmonization)
[![Manuscript](https://img.shields.io/badge/Manuscript-Springer%20Nature%20PDF-orange.svg)](manuscript/sn-article.pdf)

> **Authors:** Pranshu Gupta (`2023UIT3145`), Shobhit Singhal (`2023UIT3135`), and Dr. Mohit Sajwan — Department of Information Technology, Netaji Subhas University of Technology (NSUT), New Delhi, India.  
> **For AI Agents & Evaluators:** See [`PROJECT_COMPLETE_REPORT.md`](PROJECT_COMPLETE_REPORT.md) for the complete technical walkthrough, file map, and viva/reviewer defense guide.

---

## Overview

Automated Coronary Artery Disease (CAD) risk assessment faces three major barriers in real-world cardiology:
1. **Black-Box Opacity:** Tree ensembles (Random Forest, XGBoost) and RBF-SVMs cannot be audited rule-by-rule by clinicians, and post-hoc explainers (SHAP, LIME) only offer unstable local approximations.
2. **Cross-Continental Covariate Shift:** Models trained on a single Western hospital (e.g., UCI Cleveland) collapse when deployed zero-shot across South Asian or Middle Eastern populations—with Random Forest and XGBoost sensitivity plunging to **40.74%** and **36.57%** on Iranian patients.
3. **Small-Budget Instability in ANFIS Optimization:** Tuning joint discrete feature masks and continuous Subtractive Clustering hyperparameters under realistic computational budgets ($N_{\text{eval}} = 100$) causes standard metaheuristics (RS, PSO, GA, SA) to overfit split noise and exhibit high run-to-run variance.

**QSDO-SC-ANFIS** resolves all three challenges by introducing the **Quorum-Sensing Distribution Optimizer (QSDO)**: a noise-aware, mixed binary–continuous Estimation of Distribution Algorithm (EDA) that optimizes an inherently interpretable 5-layer Takagi–Sugeno–Kang (TSK) neuro-fuzzy system.

---

## Key Verified Results

Across **25 independent random seeds** ($N_{\text{eval}} = 100$ per run) spanning four regional cohorts and the unified **1,870-patient Global CAD Cohort**:

| Experiment & Cohort | $N$ | Best Baseline (Acc / AUC) | **QSDO-SC-ANFIS (Acc / AUC / F1)** | Rules | Holm $p$-value (Acc / AUC) |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **Exp. A:** Cleveland (USA, 3-Opt) | 297 | PSO: 79.66% / 85.62% | 76.61% / 82.68% / 73.75% *(v1 NFL boundary)* | 2.3 ± 0.5 | — |
| **Exp. A:** Statlog (UK, 3-Opt) | 270 | PSO: 74.44% / 80.61% | **75.85%** / **82.18%** / **73.02%** *(−60.8% F1 SD)* | 2.2 ± 0.4 | — |
| **Exp. A:** Indian (India, 3-Opt) | 1,000 | RS: 94.22% / 98.66% | **94.30%** / 98.39% / **94.99%** *(−91.1% F1 SD)* | 2.0 ± 0.2 | — |
| **Exp. B:** Z-Alizadeh Sani (Iran, 5-Opt) | 303 | GA: 81.87% / 86.79% | **84.27% ± 3.47%** / **88.99%** / **88.63%** | **2.1 ± 0.3** | $p < 0.02$ vs RS, PSO, GA, SA |
| **Exp. B:** **Global CAD Cohort** (4 Continents, 5-Opt) | **1,870** | RS: 81.25% / 88.64% | **86.76% ± 1.30%** / **93.69% ± 0.93%** / **88.03% ± 1.32%** | **4.4 ± 1.0** | **$4.89\times 10^{-5}$ / $2.38\times 10^{-7}$** |

- **Wins 25/25 seeds on ROC-AUC** against Random Search, PSO, GA, and Simulated Annealing on the Global CAD Cohort.
- **Outperforms all 5 Classical ML Baselines** (Logistic Regression `83.21%`, KNN `83.64%`, RBF-SVM `84.33%`, Random Forest `84.81%`, XGBoost `84.97%`) on the four selected physiological markers (`ca`, `cp`, `slope`, `trestbps`) while maintaining a completely transparent, demographic-bias-free TSK rule base.

---

## Architecture Overview

1. **QSDO (`scripts/qsdo_hybrid_anfis.m`):**
   - **Chaotic Logistic Map** initialization + repair of clustering parameter constraints.
   - **Bernoulli Feature Marginals** ($P_{\text{prob}}$) paired with **3 dimensionality-conditioned truncated Gaussians** (`<=4`, `5–7`, `>=8` active features).
   - **Bacterial Quorum-Sensing Signal ($Q \in [0,1]$):** Adaptively balances distribution exploitation ($Q$) against archive bit-flip + **Mantegna Lévy flight dispersal** ($\beta = 1.5$) and stagnation dispersal resets.
   - **Noise-Aware 3-Fold Incumbent Verification:** Screens candidates rapidly on Fold 1 and verifies top challengers via 3-fold stratified fitness ($\text{mean} - 0.25 \cdot \text{SD}$) with MDL rule and feature regularization and training-fold **Youden's $J$** threshold calibration.
2. **SC-ANFIS (`scripts/evaluate_optimizers.m`):**
   - Extracts compact cluster centers via Subtractive Clustering (`genfis`) and refines antecedent Gaussian membership functions + linear TSK consequents via hybrid LSE + gradient descent (`anfis`).

---

## Four-Continent Clinical Harmonization

`scripts/harmonize_global_cohort.py` unifies four international cohorts into `processed-data/global_cad_cohort.csv` ($N = 1,870$, 10 shared clinical features + `target`) without synthetic imputation:
- **Cleveland (USA, 1988, $n=297$)**
- **Statlog (UK, 1993, $n=270$)**
- **Indian Cardiovascular (India, 2021, $n=1,000$)**
- **Z-Alizadeh Sani (Iran, 2013, $n=303$)** — Fractionated lipid panels (`LDL`, `HDL`, `TG`) harmonized via the **Friedewald Equation** ($\text{Chol}_{\text{total}} = \text{LDL} + \text{HDL} + 0.20 \times \text{TG}$) alongside mapped ST-segment and `RWMA` clinical encodings, 99th-percentile Winsorization, and strict fold-wise $z$-score normalization.

---

## Repository Structure

```text
Heart-CAD/
├── PROJECT_COMPLETE_REPORT.md        # Master report, AI onboarding & viva defense guide
├── RESEARCH_HANDOFF.md               # Concise experimental summary & verified numbers
├── original-data/                    # Raw Cleveland, Statlog, Indian datasets
├── z+alizadeh+sani/                  # Raw Z-Alizadeh Sani clinical Excel dataset
├── processed-data/                   # Regional processed CSVs & global_cad_cohort.csv (N=1,870)
├── scripts/
│   ├── harmonize_global_cohort.py    # 4-continent clinical harmonization & Friedewald pipeline
│   ├── evaluate_global_cohort.py     # Zero-shot covariate shift & 10-fold classical ML baselines
│   ├── evaluate_optimizers.m         # MATLAB 25-seed 5-optimizer suite (RS, PSO, GA, SA, QSDO)
│   ├── qsdo_hybrid_anfis.m           # QSDO optimizer implementation
│   ├── rs_hybrid_anfis.m / pso_hybrid_anfis.m / ga_hybrid_anfis.m / sa_hybrid_anfis.m
│   ├── extract_rules.m / extract_rules_only.m
│   └── generate_final_thesis_results.py  # Holm-Bonferroni Wilcoxon tests & publication figures
├── results/
│   ├── master_5optimizer_5cohort_benchmark.csv
│   ├── wilcoxon_holm_bonferroni_global_cohort.csv
│   ├── cross_regional_generalization.csv
│   ├── baseline_v1/global_cohort_baselines.csv
│   └── ablation_workspace_*.mat & optimizer_evaluation_*.txt
├── analysis_images/
│   ├── qsdo_mfs/                     # Optimized QSDO Gaussian membership functions
│   ├── baseline_v1/                  # 4-cohort KDE shift distributions
│   └── comparison/                   # Benchmark, covariate shift, ML & rule-scaling plots
└── manuscript/
    ├── sn-article.pdf                # Compiled 20-page Springer Nature manuscript
    ├── sn-article.tex                # Springer Nature LaTeX source
    ├── Springer_1Column_Overleaf.zip # Ready-to-upload Overleaf package
    └── QSDO_SC_ANFIS_Research_Paper.md
```

---

## Quick Start & Reproducibility

### 1. Python Pipeline (Harmonization, Covariate Shift & Figures)
```bash
pip install -r requirements.txt
cd scripts
python harmonize_global_cohort.py
python evaluate_global_cohort.py
python generate_final_thesis_results.py
```

### 2. MATLAB 25-Seed Multi-Optimizer Benchmark
Requires MATLAB with **Fuzzy Logic Toolbox** and **Statistics and Machine Learning Toolbox**:
```matlab
cd('scripts')
evaluate_optimizers({'zalizadeh', 'global_cad_cohort'}, 25)
```

### 3. Manuscript Compilation
Upload [`manuscript/Springer_1Column_Overleaf.zip`](manuscript/Springer_1Column_Overleaf.zip) directly to Overleaf, or view the pre-compiled paper at [`manuscript/sn-article.pdf`](manuscript/sn-article.pdf).
