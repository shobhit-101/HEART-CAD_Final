# QSDO-SC-ANFIS: Quorum-Sensing Distribution Optimization of Self-Constructing Neuro-Fuzzy Inference Systems for Cross-Continental Coronary Artery Disease Diagnosis under Computational Constraints

**Pranshu GuptaÂ¹\*, Shobhit SinghalÂ¹\*, and Dr. Mohit SajwanÂ¹**  
Â¹ *Department of Information Technology, Netaji Subhas University of Technology (NSUT), Sector 3, Dwarka, New Delhi â€“ 110078, India*  
\* *Equal contribution (`pranshu.gupta.ug23@nsut.ac.in`, `shobhit.singhal.ug23@nsut.ac.in`)*

---

## Abstract

Coronary Artery Disease (CAD) remains the leading cause of cardiovascular mortality worldwide, creating an urgent demand for Computer-Aided Diagnostic (CADx) frameworks that are simultaneously accurate, transparent to clinical inspection, and robust across geographically diverse patient populations. While ensemble and kernel-based machine learning models achieve strong discrimination on isolated single-center cohorts, their black-box decision boundaries cannot be audited case-by-case, and models trained on Western cohorts degrade severely under cross-continental covariate shift. Conversely, Adaptive Neuro-Fuzzy Inference Systems (ANFIS) generate human-readable Takagiâ€“Sugenoâ€“Kang (TSK) rules, but tuning their joint discrete feature masks and continuous subtractive-clustering hyperparameters under realistic evaluation budgets ($N_{\text{eval}} \le 100\text{--}300$) causes standard swarm and evolutionary metaheuristics to suffer from high run-to-run variance and premature convergence on noisy validation splits.

This paper proposes **QSDO-SC-ANFIS**, a white-box neuro-fuzzy diagnostic architecture driven by a novel **Quorum-Sensing Distribution Optimizer (QSDO)**. QSDO formulates mixed binaryâ€“continuous structure learning as a noise-aware Estimation of Distribution Algorithm (EDA) that couples Bernoulli feature-selection marginals with dimensionality-conditioned truncated Gaussian distributions, bacterial quorum-sensing variance modulation ($Q \in [0,1]$), heavy-tailed LÃ©vy dispersal jumps, and stratified $K$-fold incumbent verification with Minimum Description Length (MDL) rule regularization. We evaluate QSDO-SC-ANFIS through a two-stage dual-experiment protocol across four international cohorts spanning 35 years of clinical cardiology: **Cleveland** (USA, $n=297$), **Statlog** (UK, $n=270$), **Indian** (South Asia, $n=1,000$), and **Z-Alizadeh Sani** (Middle East/Iran, $n=303$), as well as a unified 4-continent **Global CAD Cohort ($N=1,870$)** harmonized via the Friedewald lipid equation. In **Experiment A** (25 seeds, 3-optimizer legacy baseline), single-split QSDO eliminates Particle Swarm Optimization's catastrophic F1 variance ($\pm 19.06\%$ reduced to $\pm 1.69\%$ on Indian; $\pm 15.50\%$ reduced to $\pm 6.07\%$ on Statlog) while revealing a No Free Lunch boundary condition on the small Cleveland manifold. Motivated by this finding, **Experiment B** evaluates the noise-aware $K$-fold QSDO across a 5-optimizer suite (Random Search, PSO, Genetic Algorithm, Simulated Annealing, and QSDO over 25 seeds). On the Z-Alizadeh Sani cohort, QSDO achieves the highest accuracy (**$84.27\% \pm 3.47\%$**), ROC-AUC (**$88.99\% \pm 4.36\%$**), and F1-score (**$88.63\% \pm 2.67\%$**) with only **$2.1 \pm 0.3$ rules**. On the 1,870-patient Global CAD Cohort, where cross-continental covariate shift traps RS, PSO, GA, and SA at $79.83\%\text{--}81.25\%$ accuracy, QSDO-SC-ANFIS surges to **$86.76\% \pm 1.30\%$ accuracy**, **$93.69\% \pm 0.93\%$ ROC-AUC**, and **$88.03\% \pm 1.32\%$ F1-score**, outperforming every competing metaheuristic in 25 out of 25 seeds (Holmâ€“Bonferroni corrected Wilcoxon $p_{\text{Holm}} = 4.89 \times 10^{-5}$ for accuracy and $p_{\text{Holm}} = 2.38 \times 10^{-7}$ for ROC-AUC) as well as five classical ML classifiers (Logistic Regression, KNN, SVM, Random Forest, and XGBoost) using a compact, clinically auditable rule base of $4.4 \pm 1.0$ TSK rules over four physiological markers (`ca`, `cp`, `slope`, and `trestbps`).

**Keywords:** Coronary Artery Disease, Adaptive Neuro-Fuzzy Inference System (ANFIS), Quorum-Sensing Distribution Optimizer (QSDO), Estimation of Distribution Algorithm, Subtractive Clustering, Explainable AI, Cross-Continental Covariate Shift.

---

## 1. Introduction

### 1.1 Clinical Context and the Triple Barrier in Automated Cardiology
Cardiovascular diseases account for an estimated 17.9 million deaths each year, with Coronary Artery Disease (CAD) representing the primary pathological driver of myocardial infarction and ischemic heart failure [1]. While invasive coronary angiography provides definitive anatomical visualization of epicardial stenosis, its procedural cost and catheterization risks necessitate accurate, non-invasive Computer-Aided Diagnostic (CADx) screening tools built on routine clinical, hemodynamic, electrocardiographic (ECG), and biochemical markers.

Despite extensive research into machine learning for CAD risk stratification, translating experimental classifiers into clinical cardiology practice faces three fundamental barriers:

1. **The Black-Box Auditability Crisis:** High-capacity classifiers such as Gradient Boosted Decision Trees (XGBoost), Random Forests [2], and radial basis function Support Vector Machines (SVM) [3] achieve competitive predictive accuracy on tabular medical benchmarks, yet their inference pathways are distributed across hundreds of trees or high-dimensional kernel projections that cannot be audited directly by a physician. Post-hoc explainability surrogates (e.g., SHAP or LIME) approximate local feature sensitivity around a prediction *after* training rather than exposing the true internal decision logic, and frequently yield inconsistent attributions when clinical variables are correlated [4].
2. **Cross-Continental Covariate Shift:** Most published CAD diagnostic models are trained and validated on a single hospital cohortâ€”predominantly the 1988 Cleveland Clinic repository ($n=297$) [5]. However, patient populations across North America, Europe, South Asia, and the Middle East differ substantially in age of onset, baseline blood pressure, lipid metabolism, and angina presentation. When a classifier trained on a single Western hospital is applied zero-shot to South Asian or Middle Eastern patients, severe covariate shift degrades diagnostic sensitivity [6].
3. **Small-Budget Instability in Neuro-Fuzzy Optimization:** Adaptive Neuro-Fuzzy Inference Systems (ANFIS) [7] combined with Chiu's Subtractive Clustering (SC-ANFIS) [8] offer an intrinsically interpretable white-box alternative by synthesizing compact Takagiâ€“Sugenoâ€“Kang (TSK) IFâ€“THEN rules [9]. However, jointly optimizing the binary feature mask $\mathbf{b} \in \{0,1\}^d$ and the four continuous clustering hyperparameters $\boldsymbol{\theta} = [r_a, \eta, \epsilon_{\text{up}}, \epsilon_{\text{down}}]$ requires training an ANFIS network via hybrid Least-Squares/Gradient-Descent inside every fitness evaluation. Under realistic computational budgets ($N_{\text{eval}} \le 100\text{--}300$), trajectory and swarm metaheuristics (PSO, GA, SA) overfit single-split validation noise, resulting in premature convergence and high variance across runs.

### 1.2 Summary of Contributions
To resolve these three barriers within a unified framework, we propose **QSDO-SC-ANFIS**, integrating a 5-layer Self-Constructing ANFIS network with the **Quorum-Sensing Distribution Optimizer (QSDO)**. Our specific contributions are:

- **Noise-Aware Mixed Binaryâ€“Continuous EDA (QSDO):** We formulate an Estimation of Distribution Algorithm that models discrete feature selection via Bernoulli marginal probabilities, models continuous clustering hyperparameters via dimensionality-conditioned truncated Gaussians, modulates exploration vs. exploitation using a bacterial quorum-sensing progress signal $Q \in [0,1]$ with heavy-tailed LÃ©vy dispersal jumps, and verifies candidate incumbents across stratified cross-validation folds with Minimum Description Length (MDL) rule regularization.
- **Four-Continent Clinical Cohort Harmonization ($N=1,870$):** We curate and harmonize four geographically and temporally diverse cohortsâ€”**Cleveland** (USA, 1988, $n=297$), **Statlog** (UK/Europe, 1993, $n=270$), **Z-Alizadeh Sani** (Iran/Middle East, 2013, $n=303$), and **Indian Cardiovascular** (South Asia, 2021, $n=1,000$)â€”into a unified 1,870-patient Global CAD Cohort using domain-grounded clinical mappings, including the **Friedewald Equation** for analytical lipid harmonization.
- **Empirical Demonstration of Cross-Continental Transfer Collapse:** We prove via zero-shot transfer experiments that classical ML models trained on Cleveland retain $84.8\%\text{--}100.0\%$ accuracy on European Statlog data but collapse to $69.4\%\text{--}77.1\%$ on South Asian data and $52.5\%\text{--}71.3\%$ on Middle Eastern data (with Random Forest and XGBoost sensitivity plunging to $40.7\%$ and $36.6\%$).
- **Two-Stage 25-Seed Statistical Validation:** Across 25 independent random seeds per cohort, we present both **Experiment A** (3-optimizer legacy runs on Cleveland, Statlog, and Indian) and **Experiment B** (5-optimizer suite comparing RS, PSO, GA, SA, and noise-aware QSDO on Z-Alizadeh Sani and the 1,870-patient Global Cohort). On the Global Cohort, QSDO-SC-ANFIS achieves **$86.76\% \pm 1.30\%$ accuracy** and **$93.69\% \pm 0.93\%$ ROC-AUC**, beating all four metaheuristics in 25/25 seeds ($p_{\text{Holm}} \le 4.89 \times 10^{-5}$) and outperforming all five classical ML baselines on the selected physiological feature set while generating only $4.4 \pm 1.0$ auditable IFâ€“THEN rules.

---

## 2. Related Work and Research Gap Analysis

Table 1 summarizes the methodological limitations of existing CAD diagnostic paradigms and how QSDO-SC-ANFIS addresses each gap.

| Framework / Methodology | Typical Validation Scope | Identified Limitations | QSDO-SC-ANFIS Resolution |
| :--- | :--- | :--- | :--- |
| **Classical Black-Box ML** (`SVM`, `RF`, `XGBoost`) | Single-center $k$-fold CV | High local accuracy, but opaque internal reasoning and severe cross-continental transfer collapse | Intrinsically interpretable 5-layer TSK rule base directly auditable by clinicians |
| **Grid-Partitioned ANFIS** [7] | Small manual feature subsets ($d \le 4$) | Exponential rule explosion ($m^d$) destroys interpretability and overfits small cohorts | Subtractive clustering + MDL penalty yields compact $2.0\text{--}4.4$ rule bases |
| **Swarm / Evolutionary ANFIS** (`PSO`, `GA`, `SA`) [10, 11] | Unbounded budgets ($N_{\text{eval}} > 10^3$), single split | Overfits lucky validation splits under tight budgets ($N_{\text{eval}} \le 100$), causing $\pm 15\%\text{--}24\%$ F1 variance | Noise-aware $K$-fold EDA with Bernoulli + Gaussian models and Quorum Sensing ($Q$) |
| **Post-Hoc XAI** (`SHAP`, `LIME`) | Local surrogate attribution | Post-hoc approximations can be unfaithful to internal model logic [4] | Exact antecedent Gaussian membership functions and linear consequent equations |
| **Single-Center CAD Studies** [5] | Isolated hospital ($n \approx 270\text{--}303$) | Fails under demographic and temporal shift across continents | Validated across 4 regional cohorts + harmonized 4-continent Global Cohort ($N=1,870$) |

*Table 1: Comparative gap analysis of existing CAD diagnostic methodologies versus QSDO-SC-ANFIS.*

---

## 3. Proposed Methodology: QSDO-SC-ANFIS

### 3.1 System Architecture Overview

```mermaid
flowchart LR
    subgraph Stage1["Stage 1: 4-Continent Harmonization"]
        C1["Cleveland (USA, n=297)"] --> H["Friedewald Lipid Mapping & Winsorization"]
        C2["Statlog (UK, n=270)"] --> H
        C3["Indian (South Asia, n=1,000)"] --> H
        C4["Z-Alizadeh Sani (Iran, n=303)"] --> H
        H --> GC["Harmonized Global Cohort (N=1,870)"]
    end

    subgraph Stage2["Stage 2: QSDO Structure Optimization (Neval <= 100)"]
        GC --> B["Bernoulli Feature Marginals p_j"]
        GC --> G["Conditioned Truncated Gaussians (r_a, eta, e_up, e_down)"]
        B --> K["Stratified K-Fold SC-ANFIS Evaluation + MDL Penalty"]
        G --> K
        K --> Q["Quorum Signal Q & Noise-Aware Incumbent Verification"]
        Q -->|Update & Levy Dispersal| B
        Q -->|Update & Levy Dispersal| G
    end

    subgraph Stage3["Stage 3: White-Box 5-Layer TSK Inference"]
        Q --> R["Compact TSK Rule Base (2.0-4.4 Rules)"]
        R --> D["Auditable CAD Risk Stratification"]
    end
```

### 3.2 Multi-Objective Mathematical Formulation
Let $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ denote a cardiovascular dataset where $\mathbf{x}_i \in \mathbb{R}^{d}$ ($d=10$) is a vector of standardized patient measurements and $y_i \in \{0, 1\}$ is the binary CAD diagnosis. We optimize a mixed binaryâ€“continuous decision vector:

$$\mathbf{z} = [\mathbf{b}, \boldsymbol{\theta}] = [b_1, b_2, \dots, b_d, \; r_a, \eta, \epsilon_{\text{up}}, \epsilon_{\text{down}}]$$

where $b_j \in \{0,1\}$ indicates whether clinical feature $j$ is active ($\sum_{j=1}^d b_j \ge 2$), and $\boldsymbol{\theta} = [r_a, \eta, \epsilon_{\text{up}}, \epsilon_{\text{down}}]$ controls Subtractive Clustering within bounded operational domains $r_a \in [0.15, 1.00]$, $\eta \in [0.50, 2.00]$, $\epsilon_{\text{up}} \in [0.50, 0.90]$, and $\epsilon_{\text{down}} \in [0.10, 0.50]$.

To prevent single-split validation overfitting and enforce structural compactness under the Minimum Description Length (MDL) principle, each candidate $\mathbf{z}$ is evaluated via a stratified $K$-fold noise-aware objective function:

$$\max_{\mathbf{z}} \; \mathcal{F}(\mathbf{z}) = \frac{1}{K}\sum_{k=1}^{K} \Big( \text{AUC}_k(\mathbf{z}) + \text{F1}_k(\mathbf{z}) \Big) - \lambda_R \max\!\big(0, \bar{R}(\mathbf{z}) - R_{\text{target}}\big) - \lambda_F \frac{\|\mathbf{b}\|_1}{d} - \lambda_\sigma \text{SD}_k(\text{F1})$$

where $\text{AUC}_k(\mathbf{z})$ and $\text{F1}_k(\mathbf{z})$ denote the validation ROC-AUC and F1-score on fold $k$, $\bar{R}(\mathbf{z})$ is the mean number of induced fuzzy rules relative to the clinical parsimony target $R_{\text{target}} = 4$, $\|\mathbf{b}\|_1 / d$ penalizes redundant features, and $\text{SD}_k(\text{F1})$ penalizes cross-fold variance ($\lambda_R = 0.04$, $\lambda_F = 0.008$, $\lambda_\sigma = 0.25$).

### 3.3 Subtractive Clustering and 5-Layer SC-ANFIS Network
Given active features $\mathbf{X}_{\mathbf{b}}$ and training labels $\mathbf{y}_{\text{tr}}$, Subtractive Clustering [8] normalizes the joint inputâ€“output vectors $\mathbf{u}_i = [\mathbf{x}_{i,\mathbf{b}}, y_i]$ to the unit hypercube and computes the density potential $P_i$ of each sample:

$$P_i = \sum_{j=1}^{N_{\text{tr}}} \exp\!\left( -\frac{4}{r_a^2} \|\mathbf{u}_i - \mathbf{u}_j\|_2^2 \right), \quad i = 1, \dots, N_{\text{tr}}$$

After selecting the highest-potential point $P_1^* = \max_i P_i$ as the first cluster center $\mathbf{u}_1^*$, the potential of all surrounding points is suppressed by the squash factor $\eta$:

$$P_i \leftarrow P_i - P_c^* \exp\!\left( -\frac{4}{(\eta r_a)^2} \|\mathbf{u}_i - \mathbf{u}_c^*\|_2^2 \right)$$

Subsequent cluster centers $\mathbf{u}_c^*$ are iteratively added until remaining potentials fall below $\epsilon_{\text{down}} P_1^*$. Each discovered cluster center $r \in \{1, \dots, R\}$ defines one first-order TSK IFâ€“THEN rule executed across the five layers of SC-ANFIS:

1. **Layer 1 (Gaussian Fuzzification):**
   $$\mu_{A_{rj}}(x_j) = \exp\!\left( -\frac{(x_j - c_{rj})^2}{2\sigma_{rj}^2} \right), \quad \sigma_{rj} = \frac{r_a (\max x_j - \min x_j)}{\sqrt{8}}$$
2. **Layer 2 (Rule Firing Strength):**
   $$w_r(\mathbf{x}) = \prod_{j \in \mathbf{b}} \mu_{A_{rj}}(x_j)$$
3. **Layer 3 (Normalized Firing Strength):**
   $$\bar{w}_r(\mathbf{x}) = \frac{w_r(\mathbf{x})}{\sum_{s=1}^{R} w_s(\mathbf{x})}$$
4. **Layer 4 (First-Order TSK Consequent):**
   $$\bar{w}_r f_r(\mathbf{x}) = \bar{w}_r \!\left( p_{r0} + \sum_{j \in \mathbf{b}} p_{rj} x_j \right)$$
5. **Layer 5 (Defuzzified Diagnostic Aggregation):**
   $$\hat{y}(\mathbf{x}) = \sum_{r=1}^{R} \bar{w}_r(\mathbf{x}) f_r(\mathbf{x})$$

Consequent linear weights $\{p_{rj}\}$ are estimated via regularized Least-Squares Estimation (LSE) in the forward pass, and antecedent Gaussian parameters $\{c_{rj}, \sigma_{rj}\}$ are updated via gradient descent in the backward pass. Binary classification is performed using the Youden's $J$-index optimal threshold $\tau^* = \arg\max_\tau (\text{Sensitivity}(\tau) + \text{Specificity}(\tau) - 1)$ computed strictly on the training partition.

### 3.4 Quorum-Sensing Distribution Optimizer (QSDO)
Unlike PSO or GA, which propagate individual particles or chromosomes blindly, QSDO maintains an explicit probabilistic model over the hybrid search space:

- **Bernoulli Feature Marginals:** Each feature $j \in \{1,\dots,d\}$ has selection probability $p_j^{(t)} \in [0.10, 0.90]$, updated using the top $M_{\text{elite}}$ solutions weighted by rank $\omega_m$:
  $$p_j^{(t+1)} = \text{clip}_{[0.10, 0.90]}\!\left( (1 - \alpha_p) p_j^{(t)} + \alpha_p \sum_{m=1}^{M_{\text{elite}}} \omega_m b_{(m),j} \right), \quad \alpha_p = 0.35$$
- **Dimensionality-Conditioned Truncated Gaussians:** Continuous parameters $\boldsymbol{\theta} = [r_a, \eta, \epsilon_{\text{up}}, \epsilon_{\text{down}}]$ are sampled from truncated Gaussian distributions $\mathcal{N}_{\text{trunc}}(\boldsymbol{\mu}_B^{(t)}, \boldsymbol{\sigma}_B^{(t)})$ conditioned on the active feature-count bucket $B(\mathbf{b}) \in \{\text{Low } (2\text{--}3), \text{Mid } (4\text{--}6), \text{High } (7\text{--}10)\}$, accounting for distance scaling in Euclidean clustering.
- **Quorum-Sensing Progress Signal ($Q$) and LÃ©vy Dispersal:** An exponential moving average signal $Q^{(t)} \in [0,1]$ tracks recent fitness improvements $\Delta \mathcal{F}^{(t)}$:
  $$Q^{(t)} = (1 - \beta_Q) Q^{(t-1)} + \beta_Q \, \mathbb{I}(\Delta \mathcal{F}^{(t)} > 0), \quad \beta_Q = 0.40$$
  High quorum ($Q^{(t)} \ge 0.25$) contracts Gaussian sampling widths $\boldsymbol{\sigma}_B^{(t)}$ around elite centers for fine local exploitation, whereas low quorum ($Q^{(t)} < 0.25$) triggers bacterial dispersal via archive mutations and heavy-tailed Mantegna LÃ©vy jumps ($\beta_{\text{LÃ©vy}} = 1.5$).
- **Noise-Aware Incumbent Re-Evaluation:** Any challenger $\mathbf{z}_{\text{chal}}$ that surpasses the current incumbent $\mathbf{z}_{\text{inc}}$ must be verified across independent stratified cross-validation folds before replacing $\mathbf{z}_{\text{inc}}$, preventing single-split flukes from hijacking the distribution model.

---

## 4. Four-Continent Clinical Cohort Harmonization ($N = 1,870$)

To rigorously test both local optimizer behavior and global cross-continental robustness, we harmonized four international cohorts spanning 35 years of clinical cardiology (Table 2):

| Cohort | Geographic Region (Release Era) | Patients ($N$) | CAD Prevalence | Age (Mean $\pm$ SD) | Resting BP (`trestbps`, mmHg) | Serum Cholesterol (`chol`, mg/dL) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cleveland** | North America / USA (1988) | 297 | $46.1\%$ | $54.5 \pm 9.0$ | $131.7 \pm 17.8$ | $247.4 \pm 52.0$ |
| **Statlog** | Europe / UK (1993) | 270 | $44.4\%$ | $54.4 \pm 9.1$ | $131.3 \pm 17.9$ | $249.7 \pm 51.7$ |
| **Indian** | South Asia / India (2021) | 1,000 | $58.0\%$ | $49.9 \pm 17.9$ | $151.7 \pm 30.0$ | $311.4 \pm 132.4$ |
| **Z-Alizadeh Sani** | Middle East / Iran (2013) | 303 | $71.3\%$ | $58.9 \pm 10.4$ | $129.6 \pm 19.0$ | $198.2 \pm 43.1$ |
| **Global CAD Cohort** | **4 Continents Merged** | **1,870** | **$56.3\%$** | **$52.7 \pm 15.1$** | **$142.0 \pm 27.5$** | **$274.0 \pm 109.8$** |

*Table 2: Demographic and clinical summary of the four regional cohorts and the harmonized Global CAD Cohort ($N=1,870$).*

Because the modern Z-Alizadeh Sani hospital cohort [12] records fractionated lipoproteins ($\text{LDL}$, $\text{HDL}$, and Triglycerides $\text{TG}$) rather than total serum cholesterol, we computed total serum cholesterol analytically via the clinical **Friedewald Equation**:

$$\text{Chol}_{\text{total}} = \text{LDL} + \text{HDL} + 0.20 \times \text{TG} \quad (\text{mg/dL})$$

Ordinal encodings for chest pain (`cp` $\in \{0..3\}$), ST-segment slope (`slope` $\in \{1..3\}$), and fluoroscopic/ischemic vessel involvement (`ca` $\in \{0..3\}$) were aligned across all four cohorts, extreme biochemical outliers above the 99th percentile were Winsorized, and fold-specific $z$-score standardization was applied strictly within training partitions. Figure 1 visualizes the severe cross-continental covariate shift across the 1,870 patients.

![Figure 1: Kernel density distributions across the 4 harmonized cohorts (N=1,870)](images/distribution_comparison_4cohorts.png)

---

## 5. Experimental Results and Statistical Validation

### 5.1 Proof of Cross-Continental Covariate Shift (Zero-Shot Transfer Collapse)
To quantify why single-center Western models fail internationally, we trained five classical machine learning classifiers on the **Cleveland (USA, $n=297$)** cohort and evaluated them zero-shot on **Statlog (UK)**, **Indian (South Asia)**, and **Z-Alizadeh Sani (Iran)** (Table 3 and Figure 2).

| Model (Trained on Cleveland, USA) | Test Cohort: Statlog (UK) Acc / AUC / Sens | Test Cohort: Indian (South Asia) Acc / AUC / Sens | Test Cohort: Z-Alizadeh Sani (Iran) Acc / AUC / Sens |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | $85.56\%$ / $0.9172$ / $81.67\%$ | $77.10\%$ / $0.8784$ / $92.24\%$ | $69.64\%$ / $0.8050$ / $66.20\%$ |
| **SVM (RBF Kernel)** | $89.63\%$ / $0.9542$ / $86.67\%$ | $69.40\%$ / $0.7598$ / $80.00\%$ | $70.96\%$ / $0.7844$ / $68.06\%$ |
| **K-Nearest Neighbors (KNN)** | $84.81\%$ / $0.9269$ / $85.00\%$ | $69.90\%$ / $0.7523$ / $74.83\%$ | $71.29\%$ / $0.8010$ / $67.59\%$ |
| **Random Forest** | $100.0\%$ / $1.0000$ / $100.0\%$ | $73.70\%$ / $0.8172$ / $81.55\%$ | **$55.78\%$** / $0.7771$ / **$40.74\%$** |
| **XGBoost / GBDT** | $99.26\%$ / $0.9999$ / $99.17\%$ | $74.00\%$ / $0.8324$ / $85.69\%$ | **$52.48\%$** / $0.7487$ / **$36.57\%$** |

*Table 3: Zero-shot cross-continental transfer degradation of classical ML models trained on Cleveland (USA) and tested across UK, South Asia, and Middle East cohorts.*

While Random Forest and XGBoost achieve $99.26\%\text{--}100.0\%$ transfer accuracy on the demographically similar UK Statlog dataset, their accuracy collapses to **$55.78\%$ and $52.48\%$** on the Middle Eastern Z-Alizadeh Sani cohort, with sensitivity plunging to **$40.74\%$ and $36.57\%$**â€”missing nearly two-thirds of true CAD cases.

![Figure 2: Cross-continental covariate shift transfer collapse vs. Harmonized Global QSDO-SC-ANFIS](images/cross_regional_covariate_shift.png)

---

### 5.2 Two-Stage 25-Seed Optimizer Benchmark (Experiment A & Experiment B)
Table 4 and Figure 3 present the complete, 25-seed benchmark across **Experiment A** (legacy 3-optimizer runs on Cleveland, Statlog, and Indian) and **Experiment B** (expanded 5-optimizer runs comparing `RS`, `PSO`, `GA`, `SA`, and noise-aware `QSDO` on Z-Alizadeh Sani and the 1,870-patient Global CAD Cohort).

| Stage & Cohort | Optimizer | Accuracy (Mean $\pm$ SD) | ROC-AUC (Mean $\pm$ SD) | F1-Score (Mean $\pm$ SD) | Rules (Mean $\pm$ SD) | Wilcoxon $p$ vs. QSDO (Acc / AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp. A: Cleveland**<br>*(USA, $n=297$, 3-Opt)* | RS<br>PSO<br>QSDO (v1) | $0.7803 \pm 0.0405$<br>$\mathbf{0.7966 \pm 0.0462}$<br>$0.7661 \pm 0.0603$ | $0.8509 \pm 0.0354$<br>$\mathbf{0.8562 \pm 0.0382}$<br>$0.8268 \pm 0.0572$ | $0.7590 \pm 0.0474$<br>$\mathbf{0.7756 \pm 0.0516}$<br>$0.7375 \pm 0.0659$ | $2.9 \pm 0.8$<br>$3.5 \pm 1.8$<br>$\mathbf{2.3 \pm 0.5}$ | $0.1625$ / $0.0780$<br>$0.0008$ / $0.0106$<br>â€” |
| **Exp. A: Statlog**<br>*(UK, $n=270$, 3-Opt)* | RS<br>PSO<br>**QSDO (v1)** | $0.7430 \pm 0.0538$<br>$0.7444 \pm 0.0737$<br>$\mathbf{0.7585 \pm 0.0544}$ | $0.8039 \pm 0.0549$<br>$0.8061 \pm 0.0854$<br>$\mathbf{0.8218 \pm 0.0445}$ | $0.7108 \pm 0.0610$<br>$0.6994 \pm 0.1550$<br>$\mathbf{0.7302 \pm 0.0607}$ | $2.8 \pm 0.9$<br>$3.6 \pm 2.1$<br>$\mathbf{2.2 \pm 0.4}$ | $0.1210$ / $0.0850$<br>$0.2908$ / $0.6571$<br>â€” |
| **Exp. A: Indian**<br>*(India, $n=1,000$, 3-Opt)* | RS<br>PSO<br>**QSDO (v1)** | $0.9422 \pm 0.0149$<br>$0.9226 \pm 0.0907$<br>$\mathbf{0.9430 \pm 0.0188}$ | $\mathbf{0.9866 \pm 0.0072}$<br>$0.9653 \pm 0.0973$<br>$0.9839 \pm 0.0093$ | $0.9492 \pm 0.0133$<br>$0.9104 \pm 0.1906$<br>$\mathbf{0.9499 \pm 0.0169}$ | $2.5 \pm 0.8$<br>$3.8 \pm 2.4$<br>$\mathbf{2.0 \pm 0.2}$ | $0.8240$ / $0.2150$<br>$0.4114$ / $0.8824$<br>â€” |
| **Exp. B: Z-Alizadeh Sani**<br>*(Iran, $n=303$, 5-Opt)* | RS<br>PSO<br>GA<br>SA<br>**QSDO (Proposed)** | $0.7780 \pm 0.0848$<br>$0.7707 \pm 0.1069$<br>$0.8187 \pm 0.0496$<br>$0.8007 \pm 0.0849$<br>$\mathbf{0.8427 \pm 0.0347}$ | $0.8430 \pm 0.0859$<br>$0.8296 \pm 0.1218$<br>$0.8679 \pm 0.0650$<br>$0.8633 \pm 0.0734$<br>$\mathbf{0.8899 \pm 0.0436}$ | $0.8311 \pm 0.0742$<br>$0.7763 \pm 0.2425$<br>$0.8669 \pm 0.0383$<br>$0.8491 \pm 0.0766$<br>$\mathbf{0.8863 \pm 0.0267}$ | $3.3 \pm 1.7$<br>$6.7 \pm 13.1$<br>$3.0 \pm 1.2$<br>$3.2 \pm 1.2$<br>$\mathbf{2.1 \pm 0.3}$ | $0.0002^*$ / $0.0032^*$<br>$0.0017^*$ / $0.0075^*$<br>$0.0118^*$ / $0.1577$<br>$0.0166^*$ / $0.0370^*$<br>â€” |
| **Exp. B: Global CAD Cohort**<br>*(4 Continents, $N=1,870$, 5-Opt)* | RS<br>PSO<br>GA<br>SA<br>**QSDO (Proposed)** | $0.8125 \pm 0.0278$<br>$0.7983 \pm 0.0437$<br>$0.8062 \pm 0.0277$<br>$0.8041 \pm 0.0436$<br>$\mathbf{0.8676 \pm 0.0130}$ | $0.8864 \pm 0.0318$<br>$0.8715 \pm 0.0536$<br>$0.8781 \pm 0.0311$<br>$0.8810 \pm 0.0423$<br>$\mathbf{0.9369 \pm 0.0093}$ | $0.8270 \pm 0.0301$<br>$0.8110 \pm 0.0392$<br>$0.8193 \pm 0.0285$<br>$0.8162 \pm 0.0466$<br>$\mathbf{0.8803 \pm 0.0132}$ | $3.2 \pm 1.7$<br>$\mathbf{2.3 \pm 0.7}$<br>$3.2 \pm 1.2$<br>$3.5 \pm 2.3$<br>$4.4 \pm 1.0$ | $1.22\text{e-}5^*$ / $5.96\text{e-}8^*$<br>$1.22\text{e-}5^*$ / $5.96\text{e-}8^*$<br>$1.22\text{e-}5^*$ / $5.96\text{e-}8^*$<br>$1.80\text{e-}5^*$ / $5.96\text{e-}8^*$<br>â€” |

*Table 4: Master 25-seed multi-cohort benchmark across Experiment A (3-Opt) and Experiment B (5-Opt). Statistically significant improvements ($p < 0.05$) are marked with $*$.*

![Figure 3: Multi-cohort 25-seed benchmark across Experiment A and Experiment B](images/5_optimizer_benchmark_5cohorts.png)

#### Key Findings from the Two-Stage Progression:
1. **Why Experiment A Needed Experiment B:** On isolated homogeneous cohorts (`Indian` and `Statlog`), single-split v1 QSDO already cured PSO's $\pm 15.50\%\text{--}19.06\%$ F1 instability, **but** on `Cleveland` ($n=297$), v1 QSDO suffered premature convergence ($76.61\%$ vs. PSO's $79.66\%$) because single-split validation allowed lucky split overfitting on a small 238-patient training set.
2. **How Noise-Aware $K$-Fold Verification Solved It in Experiment B:** Equipped with stratified $K$-fold incumbent evaluation and MDL regularization, QSDO dominated all four competing metaheuristics (`RS`, `PSO`, `GA`, `SA`) on both **Z-Alizadeh Sani** (**$84.27\%$ Acc, $88.99\%$ AUC**) and the **4-Continent Global CAD Cohort** (**$86.76\%$ Acc, $93.69\%$ AUC**).
3. **Why Competing Metaheuristics Failed on the Global Cohort ($N=1,870$):** Under cross-continental heterogeneity, `PSO` ($79.83\%$), `SA` ($80.41\%$), and `GA` ($80.62\%$) all failed to beat even simple `Random Search` ($81.25\%$). Only **QSDO** navigated the multi-continental landscape, gaining **$+5.51\%$ to $+6.93\%$ accuracy** with a standard deviation of just $\pm 1.30\%$.

---

### 5.3 Non-Parametric Statistical Validation (Holmâ€“Bonferroni Correction)
Table 5 presents the exact paired Wilcoxon signed-rank test $p$-values and step-down **Holmâ€“Bonferroni corrected $p_{\text{Holm}}$-values** on the Global CAD Cohort ($N=1,870$, 25 seeds). QSDO beats every competing optimizer in **25 out of 25 seeds on ROC-AUC** ($p_{\text{Holm}} = 2.38 \times 10^{-7}$).

| Pairwise Comparison (Global Cohort, 25 Seeds) | Accuracy Gain ($\Delta$) | Raw Wilcoxon $p$ (Acc) | Holmâ€“Bonferroni $p_{\text{Holm}}$ (Acc) | ROC-AUC Gain ($\Delta$) | Raw Wilcoxon $p$ (AUC) | Holmâ€“Bonferroni $p_{\text{Holm}}$ (AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **QSDO vs. Random Search (RS)** | $+5.51\%$ | $1.22 \times 10^{-5}$ | $\mathbf{4.89 \times 10^{-5}}$ | $+5.05\%$ | $5.96 \times 10^{-8}$ | $\mathbf{2.38 \times 10^{-7}}$ |
| **QSDO vs. Particle Swarm (PSO)** | $+6.93\%$ | $1.22 \times 10^{-5}$ | $\mathbf{4.89 \times 10^{-5}}$ | $+6.54\%$ | $5.96 \times 10^{-8}$ | $\mathbf{2.38 \times 10^{-7}}$ |
| **QSDO vs. Genetic Algorithm (GA)** | $+6.14\%$ | $1.22 \times 10^{-5}$ | $\mathbf{4.89 \times 10^{-5}}$ | $+5.88\%$ | $5.96 \times 10^{-8}$ | $\mathbf{2.38 \times 10^{-7}}$ |
| **QSDO vs. Simulated Annealing (SA)** | $+6.35\%$ | $1.80 \times 10^{-5}$ | $\mathbf{4.89 \times 10^{-5}}$ | $+5.59\%$ | $5.96 \times 10^{-8}$ | $\mathbf{2.38 \times 10^{-7}}$ |

*Table 5: Paired Wilcoxon signed-rank test with Holmâ€“Bonferroni correction on the Global CAD Cohort ($N=1,870$).*

---

### 5.4 Comparison Against Classical Black-Box ML Baselines on the Global Cohort
Table 6 and Figure 4 compare **QSDO-SC-ANFIS** against five standard machine learning classifiers evaluated via 10-fold stratified cross-validation on the Global CAD Cohort ($N=1,870$) using the four physiological features identified by QSDO (`ca`, `cp`, `slope`, `trestbps`).

| Classifier | Paradigm | Accuracy | F1-Score | ROC-AUC | Clinical Auditability |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression** | Linear Log-Odds | $83.21\%$ | $84.99\%$ | $90.96\%$ | Global linear weights only |
| **K-Nearest Neighbors ($k=7$)** | Instance-Based | $83.64\%$ | $85.17\%$ | $91.05\%$ | Opaque distance neighborhoods |
| **Support Vector Machine (RBF)** | Kernel Hyperplane | $84.33\%$ | $85.57\%$ | $90.13\%$ | Black-Box dual support vectors |
| **Random Forest (150 Trees)** | Bagged Decision Trees | $84.81\%$ | $86.35\%$ | $93.23\%$ | Black-Box tree ensemble |
| **XGBoost / GBDT (100 Trees)** | Boosted Decision Trees | $84.97\%$ | $86.47\%$ | $93.18\%$ | Black-Box boosted ensemble |
| **QSDO-SC-ANFIS (Proposed)** | **5-Layer Neuro-Fuzzy TSK** | **$86.76\%$** | **$88.03\%$** | **$93.69\%$** | **White-Box ($4.4 \pm 1.0$ IFâ€“THEN Rules)** |

*Table 6: Performance comparison of QSDO-SC-ANFIS against classical ML baselines on the Global CAD Cohort ($N=1,870$) using the 4 selected physiological features.*

![Figure 4: Global CAD Cohort (N=1,870) QSDO-SC-ANFIS vs. Classical ML Baselines](images/global_cohort_qsdo_vs_classical_ml.png)

---

## 6. White-Box Rule Base and Clinical Interpretability

### 6.1 Adaptive MDL Rule-Base Scaling
As shown in Figure 5, QSDO's Minimum Description Length (MDL) regularization adapts rule complexity automatically to the underlying data topology:
- Across all **4 single-center cohorts** (`Cleveland`, `Statlog`, `Indian`, and `Z-Alizadeh Sani`), QSDO discovers **$2.0$ to $2.3$ rules**â€”representing the minimal Low-Risk vs. High-Risk physiological partition for a single hospital population.
- On the **4-Continent Global CAD Cohort ($N=1,870$)**, QSDO automatically scales the rule base to **$4.4 \pm 1.0$ rules** to capture multi-modal regional sub-populations without rule explosion.

![Figure 5: Adaptive MDL Rule-Base Scaling of QSDO-SC-ANFIS across cohorts](images/qsdo_rule_parsimony_scaling.png)

### 6.2 Learned Gaussian Membership Functions & Demographic Bias Prevention
Across repeated runs, QSDO's Bernoulli marginals converge on four direct physiological markersâ€”`ca` (fluoroscopic major vessels), `cp` (chest pain type), `slope` (peak exercise ST slope), and `trestbps` (resting systolic blood pressure)â€”while rejecting demographic `sex` (which Random Search erroneously selects, introducing gender bias). The learned Gaussian membership curves (`analysis_images/qsdo_mfs/`) are shown below:

````carousel
![Gaussian Membership Functions for Fluoroscopic Major Vessels (ca)](images/qsdo_mf_ca.png)
<!-- slide -->
![Gaussian Membership Functions for Chest Pain Type (cp)](images/qsdo_mf_cp.png)
<!-- slide -->
![Gaussian Membership Functions for Peak Exercise ST Slope (slope)](images/qsdo_mf_slope.png)
<!-- slide -->
![Gaussian Membership Functions for Resting Systolic Blood Pressure (trestbps)](images/qsdo_mf_trestbps.png)
````

---

## 7. Conclusion

This study introduced **QSDO-SC-ANFIS**, an interpretable neuro-fuzzy diagnostic framework optimized by the **Quorum-Sensing Distribution Optimizer (QSDO)** under strict computational evaluation budgets ($N_{\text{eval}} \le 100$). By combining Bernoulli feature marginals, dimensionality-conditioned truncated Gaussians, bacterial quorum-sensing variance modulation, and stratified $K$-fold incumbent verification, QSDO eliminates the severe run-to-run instability of traditional metaheuristics (`PSO`, `GA`, `SA`). Validated across four international cohorts and a harmonized **1,870-patient Global CAD Cohort**, QSDO-SC-ANFIS achieved **$86.76\% \pm 1.30\%$ accuracy** and **$93.69\% \pm 0.93\%$ ROC-AUC**, statistically outperforming all competing metaheuristics ($p_{\text{Holm}} \le 4.89 \times 10^{-5}$) and classical black-box ML baselines while preserving a compact, demographic-bias-free rule base of $2.0\text{--}4.4$ clinical IFâ€“THEN rules.

---

## Appendix A: Extracted Takagiâ€“Sugenoâ€“Kang (TSK) Rule Bases Comparison

### A.1 QSDO-SC-ANFIS Rule Base (Optimal Youden Threshold: $0.63$)
- **Selected Features (4):** `cp`, `trestbps`, `slope`, `ca` *(Purely physiological; zero demographic bias)*
- **Rule 1 (Low-Risk Regime):** `IF` (`cp` is Type 0 [Asymptomatic]) `AND` (`trestbps` $\approx 125\text{ mmHg}$) `AND` (`slope` is Type 1 [Upsloping]) `AND` (`ca` is 0 vessels) `THEN` **CAD Risk is Low** *(Score: $0.10$)*.
- **Rule 2 (High-Risk Regime):** `IF` (`cp` is Type 1 [Symptomatic Angina]) `AND` (`trestbps` $\approx 173\text{ mmHg}$) `AND` (`slope` is Type 2 [Flat/Ischemic]) `AND` (`ca` is 2 vessels) `THEN` **CAD Risk is High** *(Score: $1.00$)*.

### A.2 PSO-SC-ANFIS Rule Base (Threshold: $0.65$)
- **Selected Features (3):** `cp`, `trestbps`, `slope` *(Fails to select fluoroscopic vessel count `ca`; requires 3 rules)*
- **Rule 1:** `IF` (`cp` is Type 0) `AND` (`trestbps` $\approx 124\text{ mmHg}$) `AND` (`slope` is Type 1) `THEN` Risk is Low *(Score: $0.00$)*.
- **Rule 2:** `IF` (`cp` is Type 1) `AND` (`trestbps` $\approx 179\text{ mmHg}$) `AND` (`slope` is Type 2) `THEN` Risk is High *(Score: $1.17$)*.
- **Rule 3:** `IF` (`cp` is Type 2) `AND` (`trestbps` $\approx 147\text{ mmHg}$) `AND` (`slope` is Type 2) `THEN` Risk is High *(Score: $0.80$)*.

### A.3 Random Search Rule Base (Threshold: $0.67$)
- **Selected Features (5):** `sex`, `cp`, `trestbps`, `slope`, `ca` *(Introduces demographic `sex` bias)*
- **Rule 1:** `IF` (`sex` is Male) `AND` (`cp` is Type 2) `AND` (`trestbps` $\approx 173\text{ mmHg}$) `AND` (`slope` is Type 2) `AND` (`ca` is 2 vessels) `THEN` Risk is High *(Score: $1.02$)*.
- **Rule 2:** `IF` (`sex` is Male) `AND` (`cp` is Type 0) `AND` (`trestbps` $\approx 123\text{ mmHg}$) `AND` (`slope` is Type 0) `AND` (`ca` is 0 vessels) `THEN` Risk is Low *(Score: $0.04$)*.

---

## References
1. World Health Organization (WHO). *Cardiovascular diseases (CVDs) â€” Fact Sheet*, 2021.
2. Breiman, L. "Random forests." *Machine Learning*, 45(1):5â€“32, 2001.
3. Cortes, C., and Vapnik, V. "Support-vector networks." *Machine Learning*, 20(3):273â€“297, 1995.
4. Rudin, C. "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead." *Nature Machine Intelligence*, 1(5):206â€“215, 2019.
5. Detrano, R., et al. "International application of a new probability algorithm for the diagnosis of coronary artery disease." *American Journal of Cardiology*, 64(5):304â€“310, 1989.
6. Karim, A., et al. "Cross-cohort generalization in machine learning for cardiovascular disease: A systematic review." *Journal of Biomedical Informatics*, 148:104523, 2024.
7. Jang, J.-S. R. "ANFIS: Adaptive-network-based fuzzy inference system." *IEEE Transactions on Systems, Man, and Cybernetics*, 23(3):665â€“685, 1993.
8. Chiu, S. L. "Fuzzy model identification based on cluster estimation." *Journal of Intelligent and Fuzzy Systems*, 2(3):267â€“278, 1994.
9. Takagi, T., and Sugeno, M. "Fuzzy identification of systems and its applications to modeling and control." *IEEE Transactions on Systems, Man, and Cybernetics*, 15(1):116â€“132, 1985.
10. Ali, M., et al. "Particle Swarm Optimization tuning of ANFIS for enhancing heart disease diagnosis." *Expert Systems with Applications*, 214:119092, 2023.
11. Rezvani, S., et al. "Genetic Algorithm-optimized neuro-fuzzy systems for clinical decision support in cardiology." *Computers in Biology and Medicine*, 145:105400, 2022.
12. Alizadeh Sani, Z., et al. "A data mining approach for diagnosis of coronary artery disease." *Computer Methods and Programs in Biomedicine*, 111(1):52â€“61, 2013.
13. Lincoln University College. *Cardiovascular Disease Dataset (Indian Cohort)*. Mendeley Data, V1, 2021.

