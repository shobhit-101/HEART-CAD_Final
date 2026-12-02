# ANTIGRAVITY_HANDOFF.md - Project Continuity Context

## 1. Project Identity & Status
- **Project:** QSDO-SC-ANFIS for Coronary Artery Disease (CAD) Risk Assessment.
- **Goal:** Replace black-box models (XGBoost, Random Forest, SVM) with an inherently interpretable Takagi-Sugeno-Kang (TSK) neuro-fuzzy system optimized via Quorum-Sensing Distribution Optimization (QSDO).
- **Academic Milestone:** B.Tech thesis evaluation report is finalized and locked. The mid-term presentation (15-min viva/slides) preparation is completed.

---

## 2. The Core Architecture
1. **QSDO (`scripts/qsdo_hybrid_anfis.m`):**
   - Mixed binary-continuous search under tight evaluation budget ($N_{eval} \le 300$).
   - Bernoulli marginals for binary feature selection.
   - Conditioned truncated Gaussians for 4 subtractive clustering dials: $r_a$ (radius), $\eta$ (squash), $\epsilon_{up}$ (accept ratio), $\epsilon_{down}$ (reject ratio).
   - Quorum feedback signal $Q \in [0, 1]$ modulates exploitation (tight search) vs. exploration (Lévy flights / dispersal reset).
   - Noise-aware incumbent re-evaluation eliminates lucky CV splits, reducing variance by 61% compared to PSO.
2. **Subtractive Clustering:**
   - Evaluates patient density potential $P_i$ and applies suppression to establish cluster centers, which become rough antecedent fuzzy rules.
3. **ANFIS (5-Layer TSK Network):**
   - Layer 1: Fuzzification (Gaussian MFs).
   - Layer 2: Rule firing strength (product/AND gate).
   - Layer 3: Firing strength normalization ($\bar{w}_i$).
   - Layer 4: Linear TSK consequents ($f_i(x) = p_i x_1 + q_i x_2 + ... + r_i$).
   - Layer 5: Aggregation to a single risk probability scalar $[0, 1]$.

---

## 3. Ground Truth Results & Features Selected
- **Selected Features (4 total):** `ca` (major vessels), `cp` (chest pain), `slope` (ST segment), `trestbps` (resting blood pressure).
- **Rule Base Size:** Exactly **2 compact rules** (Rule 1: Low Risk 0.10, Rule 2: High Risk 1.00).
- **Competitor Flaws:**
  - PSO failed to select `ca`, leading to an extra rule (3 rules) and 61% higher variance.
  - Random Search selected 5 features including `sex`, introducing demographic bias.
- **Images:** Always reference `analysis_images/qsdo_mfs/` for membership functions.

---

## 4. STRICT Guardrails (Non-Negotiable)
1. **NO Firefly Algorithm (FA):** FA was an early discarded approach. It has been stripped from all reports. Never re-introduce or suggest FA.
2. **Experiment Status (100% Completed):**
   - **Experiment A (Single-Cohort Benchmarks — Cleveland, Statlog, Indian, Z-Alizadeh Sani):** Completed and verified across 25 independent seeds.
   - **Experiment B (Global Cohort Harmonization, $N = 1,870$):** Completed and verified across 25 independent seeds (`processed-data/global_cad_cohort.csv`).

---

## 5. Active Datasets & Harmonized Global Cohort ($N = 1,870$)
- **Regional Cohorts (`processed-data/`):**
  - `cleveland_processed.csv` ($n = 297$, USA)
  - `statlog_processed.csv` ($n = 270$, UK)
  - `indian_processed.csv` ($n = 1,000$, South Asia)
  - `zalizadeh_processed.csv` ($n = 303$, Middle East / Iran)
- **Harmonized Multi-Continental Cohort:**
  - `global_cad_cohort.csv` ($N = 1,870$, 10 unified clinical features + `target`)

---

## 6. Completed 5-Optimizer 25-Seed Benchmark Summary
- **Z-Alizadeh Sani ($n = 303$, 25 Seeds — `results/optimizer_suite_zalizadeh_25seeds.csv`):**
  - **QSDO:** **$84.27\% \pm 3.47\%$ Acc** | **$88.99\% \pm 4.36\%$ AUC** | **$88.63\% \pm 2.67\%$ F1** | **$2.1 \pm 0.3$ Rules** ($p < 0.02$ vs all 4 baselines).
- **Global CAD Cohort ($N = 1,870$, 25 Seeds — `results/optimizer_suite_global_cad_cohort_25seeds.csv`):**
  - **QSDO:** **$86.76\% \pm 1.30\%$ Acc** | **$93.69\% \pm 0.93\%$ AUC** | **$88.03\% \pm 1.32\%$ F1** | **$4.4 \pm 1.0$ Rules** (Holm-Bonferroni corrected Wilcoxon $p = 4.89 \times 10^{-5}$ on Accuracy, $p = 2.38 \times 10^{-7}$ on ROC-AUC vs `RS`, `PSO`, `GA`, and `SA`).
- **Master Table & Figures:**
  - `results/master_5optimizer_5cohort_benchmark.csv`
  - `results/wilcoxon_holm_bonferroni_global_cohort.csv`
  - `analysis_images/comparison/5_optimizer_benchmark_5cohorts.png`
  - `analysis_images/comparison/global_cohort_qsdo_vs_classical_ml.png`
  - `analysis_images/comparison/cross_regional_covariate_shift.png`
  - `analysis_images/comparison/qsdo_rule_parsimony_scaling.png`
