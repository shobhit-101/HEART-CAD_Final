# RESEARCH_HANDOFF.md - Project State, Novelty, Results & Completion Roadmap

## 1. Project Goal & Scientific Motivation
**The Core Problem:**
Clinical adoption of AI for Coronary Artery Disease (CAD) is hindered by a dual challenge:
1. **The Black-Box Dilemma:** High-performing models (XGBoost, Random Forest, SVM) report 80–85% accuracy on benchmark data, but their internal decision paths cannot be audited case-by-case. Post-hoc explainers (SHAP, LIME) are local approximations computed *after* the prediction, which can be inconsistent or misleading.
2. **Cross-Continental Covariate Shift:** Models trained on single-center Western data (e.g., Cleveland) fail when deployed internationally (e.g., South Asia or the Middle East) due to vast differences in onset age, symptom presentation (chest pain types, exercise angina), and disease severity.

**Our Approach:**
We develop an inherently interpretable, white-box diagnostic architecture: **QSDO-SC-ANFIS** (Quorum-Sensing Distribution Optimizer + Subtractive Clustering + Adaptive Neuro-Fuzzy Inference System). It produces a compact, auditable Takagi-Sugeno-Kang (TSK) rule base while outperforming classical ML and metaheuristic baselines under constrained evaluation budgets.

---

## 2. Novelty & Core Technical Contributions

### A. The QSDO Optimizer (`scripts/qsdo_hybrid_anfis.m`)
Traditional metaheuristics (PSO, GA, SA) fail when tuning neuro-fuzzy systems under small evaluation budgets ($N_{\text{eval}} \le 100\text{--}300$) on noisy clinical data:
- **Mixed Binary-Continuous Distribution Search:** 
  - Features are selected via *Bernoulli marginal probabilities* ($p \in [0, 1]$), learning true symptom utility rather than flipping random bits.
  - Subtractive clustering dials ($r_a, \eta, \epsilon_{\text{up}}, \epsilon_{\text{down}}$) are drawn from *conditioned truncated Gaussians*, dynamically conditioned on feature dimensionality.
- **Quorum Sensing Dynamics:** Inspired by bacterial autoinducer signalling:
  - An exponential moving average progress signal $Q \in [0, 1]$ measures recent fitness improvements.
  - **High $Q$ (Exploitation):** Narrows the sampling variance around the learned distribution to hone in on optimal parameters.
  - **Low $Q$ (Exploration / Dispersal):** Widens search via archive mutations and heavy-tailed Lévy jumps. If stagnation persists, dispersal prevents local minimum traps.
- **Noise-Aware K-Fold Incumbent Handling:** Small single-split CV evaluations produce "lucky" splits. Swarm and evolutionary algorithms blindly crown these as global bests ($G_{\text{best}}$), leading to severe overfitting and variance. QSDO actively evaluates candidates via stratified multi-fold cross-validation with Minimum Description Length (MDL) rule regularization, ensuring genuine generalization.

### B. SC-ANFIS: Compact, Rule-Explosion-Resistant White Box
- Standard grid-partitioning ANFIS suffers from the curse of dimensionality ($2^N$ rules for $N$ inputs).
- **Subtractive Clustering** locates data density peaks ($P_i$) and suppressive zones, creating only 2–3 rules on homogeneous single-center cohorts and ~4.4 rules on the 4-continent Global Cohort.
- **5-Layer TSK Network:** Maps fuzzy Gaussian membership antecedents directly to linear mathematical consequents ($y = p_0 + \sum p_i x_i$), enabling complete clinical transparency.

---

## 3. Verified Empirical Results (100% Real MATLAB & Python Executions)

### Experiment A: Legacy Single-Center 3-Optimizer Benchmark (`RS, PSO, QSDO` — 25 Seeds)
Saved in `results/optimizer_evaluation_cleveland_statlog_25seeds_log.txt`:

1. **Indian Cardiovascular Cohort ($n = 1,000$, South Asia):**
   - **Random Search (RS):** Accuracy $94.22\% \pm 1.49\%$ | AUC $\mathbf{98.66\% \pm 0.72\%}$ | F1 $94.92\% \pm 1.33\%$
   - **Particle Swarm (PSO):** Accuracy $92.26\% \pm 9.07\%$ | AUC $96.53\% \pm 9.73\%$ | F1 $91.04\% \pm \mathbf{19.06\%}$ *(Catastrophic instability)*
   - **QSDO:** Accuracy $\mathbf{94.30\% \pm 1.88\%}$ | AUC $98.39\% \pm 0.93\%$ | F1 $\mathbf{94.99\% \pm 1.69\%}$
   - *Key Finding:* On a clean, homogeneous single-region cohort, both RS and QSDO reach the ~94.3% accuracy ceiling, whereas PSO suffers catastrophic $\pm 19.06\%$ F1 variance due to single-split noise.

2. **Statlog Heart Disease Cohort ($n = 270$, UK / Europe):**
   - **Random Search (RS):** Accuracy $74.30\% \pm 5.38\%$ | AUC $80.39\% \pm 5.49\%$ | F1 $71.08\% \pm 6.10\%$
   - **Particle Swarm (PSO):** Accuracy $74.44\% \pm 7.37\%$ | AUC $80.61\% \pm 8.54\%$ | F1 $69.94\% \pm 15.50\%$
   - **QSDO:** Accuracy $\mathbf{75.85\% \pm 5.44\%}$ | AUC $\mathbf{82.18\% \pm 4.45\%}$ | F1 $\mathbf{73.02\% \pm 6.07\%}$
   - *Key Finding:* QSDO achieves the highest mean Accuracy, AUC, and F1 while cutting PSO's F1 standard deviation by more than half ($\pm 6.07\%$ vs $\pm 15.50\%$).

3. **Cleveland Heart Disease Cohort ($n = 297$, USA — Boundary Condition):**
   - **Random Search (RS):** Accuracy $78.03\% \pm 4.05\%$ | AUC $85.09\% \pm 3.54\%$ | F1 $75.90\% \pm 4.74\%$
   - **Particle Swarm (PSO):** Accuracy $\mathbf{79.66\% \pm 4.62\%}$ | AUC $\mathbf{85.62\% \pm 3.82\%}$ | F1 $\mathbf{77.56\% \pm 5.16\%}$
   - **QSDO (v1):** Accuracy $76.61\% \pm 6.03\%$ | AUC $82.68\% \pm 5.72\%$ | F1 $73.75\% \pm 6.59\%$
   - *Key Finding:* Under the No Free Lunch (NFL) theorem, single-split v1 QSDO experienced early convergence on the small, convex Cleveland manifold—motivating the noise-aware K-fold incumbent verification introduced in Experiment B.

---

### Experiment B: Expanded 5-Optimizer Suite (`RS, PSO, GA, SA, QSDO` — 25 Seeds)
Saved in `results/optimizer_suite_zalizadeh_25seeds.csv`, `results/optimizer_suite_global_cad_cohort_25seeds.csv`, and `results/ablation_workspace_global_cad_cohort.mat`:

1. **Z-Alizadeh Sani Cohort ($n = 303$, Middle East / Iran — Modern High-Precision Hospital Data):**
   - **Random Search (RS):** Accuracy $77.80\% \pm 8.48\%$ | AUC $84.30\% \pm 8.59\%$ | F1 $83.11\% \pm 7.42\%$ | Rules $3.3 \pm 1.7$ ($p = 0.0002$)
   - **Particle Swarm (PSO):** Accuracy $77.07\% \pm 10.69\%$ | AUC $82.96\% \pm 12.18\%$ | F1 $77.63\% \pm 24.25\%$ | Rules $6.7 \pm 13.1$ ($p = 0.0017$)
   - **Genetic Algorithm (GA):** Accuracy $81.87\% \pm 4.96\%$ | AUC $86.79\% \pm 6.50\%$ | F1 $86.69\% \pm 3.83\%$ | Rules $3.0 \pm 1.2$ ($p = 0.0118$)
   - **Simulated Annealing (SA):** Accuracy $80.07\% \pm 8.49\%$ | AUC $86.33\% \pm 7.34\%$ | F1 $84.91\% \pm 7.66\%$ | Rules $3.2 \pm 1.2$ ($p = 0.0166$)
   - **QSDO (Proposed):** **Accuracy $\mathbf{84.27\% \pm 3.47\%}$ | AUC $\mathbf{88.99\% \pm 4.36\%}$ | F1 $\mathbf{88.63\% \pm 2.67\%}$ | Rules $\mathbf{2.1 \pm 0.3}$**

2. **Harmonized 4-Continent Global CAD Cohort ($N = 1,870$: USA + UK + India + Iran):**
   - **Random Search (RS):** Accuracy $81.25\% \pm 2.78\%$ | AUC $88.64\% \pm 3.18\%$ | F1 $82.70\% \pm 3.01\%$ | Rules $3.2 \pm 1.7$ ($p_{\text{Holm}} = 4.89 \times 10^{-5}$)
   - **Particle Swarm (PSO):** Accuracy $79.83\% \pm 4.37\%$ | AUC $87.15\% \pm 5.36\%$ | F1 $81.10\% \pm 3.92\%$ | Rules $2.3 \pm 0.7$ ($p_{\text{Holm}} = 4.89 \times 10^{-5}$)
   - **Genetic Algorithm (GA):** Accuracy $80.62\% \pm 2.77\%$ | AUC $87.81\% \pm 3.11\%$ | F1 $81.93\% \pm 2.85\%$ | Rules $3.2 \pm 1.2$ ($p_{\text{Holm}} = 4.89 \times 10^{-5}$)
   - **Simulated Annealing (SA):** Accuracy $80.41\% \pm 4.36\%$ | AUC $88.10\% \pm 4.23\%$ | F1 $81.62\% \pm 4.66\%$ | Rules $3.5 \pm 2.3$ ($p_{\text{Holm}} = 4.89 \times 10^{-5}$)
   - **QSDO (Proposed):** **Accuracy $\mathbf{86.76\% \pm 1.30\%}$ | AUC $\mathbf{93.69\% \pm 0.93\%}$ | F1 $\mathbf{88.03\% \pm 1.32\%}$ | Rules $\mathbf{4.4 \pm 1.0}$** ($p_{\text{Holm}} = 2.38 \times 10^{-7}$ on ROC-AUC, winning 25/25 seeds).

3. **Comparison Against Classical Black-Box ML on the 4-Continent Global Cohort ($N = 1,870$, 4 Selected Features):**
   - **Logistic Regression:** Accuracy $83.21\%$ | F1 $84.99\%$ | AUC $90.96\%$
   - **KNN:** Accuracy $83.64\%$ | F1 $85.17\%$ | AUC $91.05\%$
   - **SVM (RBF):** Accuracy $84.33\%$ | F1 $85.57\%$ | AUC $90.13\%$
   - **Random Forest:** Accuracy $84.81\%$ | F1 $86.35\%$ | AUC $93.23\%$
   - **GBDT / XGBoost:** Accuracy $84.97\%$ | F1 $86.47\%$ | AUC $93.18\%$
   - **QSDO-SC-ANFIS (Proposed White-Box):** **Accuracy $\mathbf{86.76\%}$ | F1 $\mathbf{88.03\%}$ | AUC $\mathbf{93.69\%}$** (using only $4.4 \pm 1.0$ auditable Takagi-Sugeno rules).

---

## 4. Strict Project Guardrails
1. **NO Firefly Algorithm (FA):** FA was an early discarded approach. It has been stripped from all reports. Never re-introduce or suggest FA.
2. **100% Data Integrity:** Every number in `results/master_5optimizer_5cohort_benchmark.csv` and `analysis_images/comparison/` is backed directly by verified MATLAB and Python execution logs.
