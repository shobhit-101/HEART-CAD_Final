import os
import pandas as pd
import numpy as np
import scipy.io as sio
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt

def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    corrected = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, adj)
        corrected[idx] = running_max
    return corrected

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, 'results')
    baseline_v1_dir = os.path.join(results_dir, 'baseline_v1')
    comp_img_dir = os.path.join(base_dir, 'analysis_images', 'comparison')
    os.makedirs(comp_img_dir, exist_ok=True)

    # 1. Remove any legacy FA CSV files in results/baseline_v1/
    for legacy_file in ['FA_ANFIS_results.csv', 'FA_PSO_ANFIS_results.csv']:
        lp = os.path.join(baseline_v1_dir, legacy_file)
        if os.path.exists(lp):
            os.remove(lp)
            print(f"Removed legacy file: {lp}")

    # 2. Load 25-seed Global Cohort MATLAB workspace and compute exact Wilcoxon + Holm-Bonferroni p-values
    mat_path = os.path.join(results_dir, 'ablation_workspace_qsdo_suite.mat')
    if os.path.exists(mat_path):
        mat = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
        res = mat['results']
        qsdo_acc = np.array(res.qsdo.Acc_All, dtype=float)
        qsdo_auc = np.array(res.qsdo.AUC_All, dtype=float)
        qsdo_f1  = np.array(res.qsdo.F1_All, dtype=float)

        stat_rows = []
        raw_p_acc, raw_p_auc, raw_p_f1 = [], [], []
        base_opts = ['rs', 'pso', 'ga', 'sa']
        for bo in base_opts:
            b_obj = getattr(res, bo)
            b_acc = np.array(b_obj.Acc_All, dtype=float)
            b_auc = np.array(b_obj.AUC_All, dtype=float)
            b_f1  = np.array(b_obj.F1_All, dtype=float)
            _, p_a = wilcoxon(qsdo_acc, b_acc)
            _, p_u = wilcoxon(qsdo_auc, b_auc)
            _, p_f = wilcoxon(qsdo_f1, b_f1)
            raw_p_acc.append(p_a)
            raw_p_auc.append(p_u)
            raw_p_f1.append(p_f)
            stat_rows.append({
                'Comparison': f'QSDO vs {bo.upper()}',
                'QSDO_Acc_Mean': np.mean(qsdo_acc),
                'Base_Acc_Mean': np.mean(b_acc),
                'Acc_Gain': np.mean(qsdo_acc) - np.mean(b_acc),
                'Wilcoxon_p_Acc_Raw': p_a,
                'QSDO_AUC_Mean': np.mean(qsdo_auc),
                'Base_AUC_Mean': np.mean(b_auc),
                'AUC_Gain': np.mean(qsdo_auc) - np.mean(b_auc),
                'Wilcoxon_p_AUC_Raw': p_u,
                'QSDO_F1_Mean': np.mean(qsdo_f1),
                'Base_F1_Mean': np.mean(b_f1),
                'F1_Gain': np.mean(qsdo_f1) - np.mean(b_f1),
                'Wilcoxon_p_F1_Raw': p_f
            })

        holm_acc = holm_bonferroni(raw_p_acc)
        holm_auc = holm_bonferroni(raw_p_auc)
        holm_f1  = holm_bonferroni(raw_p_f1)
        for i in range(len(stat_rows)):
            stat_rows[i]['Wilcoxon_p_Acc_Holm'] = holm_acc[i]
            stat_rows[i]['Wilcoxon_p_AUC_Holm'] = holm_auc[i]
            stat_rows[i]['Wilcoxon_p_F1_Holm']  = holm_f1[i]

        stat_df = pd.DataFrame(stat_rows)
        stat_csv = os.path.join(results_dir, 'wilcoxon_holm_bonferroni_global_cohort.csv')
        stat_df.to_csv(stat_csv, index=False)
        print(f"Saved exact Wilcoxon + Holm-Bonferroni table to: {stat_csv}")

    # 3. Plot 1: Verified Benchmark across Experiment A (3-Optimizer: Cleveland, Statlog, Indian)
    #    and Experiment B (5-Optimizer: Z-Alizadeh Sani & Global CAD Cohort)
    master_df = pd.read_csv(os.path.join(results_dir, 'master_5optimizer_5cohort_benchmark.csv'))
    cohorts = ['Cleveland', 'Statlog', 'Indian', 'Z-Alizadeh Sani', 'Global CAD Cohort']
    cohort_labels = [
        'Cleveland\n(n=297)\n[Exp. A: 3-Opt]',
        'Statlog\n(n=270)\n[Exp. A: 3-Opt]',
        'Indian\n(n=1,000)\n[Exp. A: 3-Opt]',
        'Z-Alizadeh\n(n=303)\n[Exp. B: 5-Opt]',
        'Global Cohort\n(n=1,870)\n[Exp. B: 5-Opt]'
    ]
    optimizers = ['RS', 'PSO', 'GA', 'SA', 'QSDO']
    opt_colors = {
        'RS': '#8C969E',
        'PSO': '#5B8FF9',
        'GA': '#61DDAA',
        'SA': '#F6BD16',
        'QSDO': '#E8684A'
    }

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4))
    x = np.arange(len(cohorts))

    for idx, metric_col in enumerate([('Acc_Mean', 'Acc_SD', 'Classification Accuracy'), ('AUC_Mean', 'AUC_SD', 'ROC-AUC Score')]):
        ax = axes[idx]
        m_col, s_col, title_str = metric_col
        plotted_labels = set()

        for c_idx, cohort in enumerate(cohorts):
            sub_c = master_df[master_df['Cohort'] == cohort]
            avail_opts = [o for o in optimizers if o in sub_c['Optimizer'].values]
            n_o = len(avail_opts)
            width = 0.15 if n_o == 5 else 0.20
            offsets = (np.arange(n_o) - (n_o - 1) / 2.0) * width

            for o_idx, opt in enumerate(avail_opts):
                row = sub_c[sub_c['Optimizer'] == opt].iloc[0]
                lbl = (opt if opt != 'QSDO' else 'QSDO (Proposed)')
                show_lbl = lbl if lbl not in plotted_labels else "_nolegend_"
                plotted_labels.add(lbl)
                ax.bar(
                    x[c_idx] + offsets[o_idx], row[m_col], width, yerr=row[s_col],
                    label=show_lbl, color=opt_colors[opt], edgecolor='black',
                    linewidth=1.2 if opt == 'QSDO' else 0.7, capsize=3
                )

        ax.axvline(2.5, color='#333333', linestyle=':', linewidth=1.5, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(cohort_labels, fontsize=9.5, fontweight='bold')
        ax.set_ylim([0.65, 1.03])
        ax.set_ylabel(title_str, fontsize=11, fontweight='bold')
        ax.set_title(f'Multi-Cohort Optimizer Benchmark: {title_str} (25 Seeds)', fontsize=12.5, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        if idx == 1:
            ax.legend(loc='lower right', frameon=True, fontsize=10)

    plt.tight_layout()
    fig1_path = os.path.join(comp_img_dir, '5_optimizer_benchmark_5cohorts.png')
    plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig1_path}")

    # 4. Plot 2: Global CAD Cohort (N=1,870) — QSDO-SC-ANFIS vs Classical ML Baselines
    ml_df = pd.read_csv(os.path.join(baseline_v1_dir, 'global_cohort_baselines.csv'))
    ml_sub = ml_df[ml_df['Feature_Subset'] == 'QSDO_4_Features'].copy()
    models_order = ['Logistic Regression', 'KNN', 'SVM (RBF)', 'Random Forest', 'XGBoost']
    display_names = ['Logistic Reg.', 'KNN', 'SVM (RBF)', 'Random Forest', 'GBDT / XGBoost', 'QSDO-SC-ANFIS\n(Proposed)']

    acc_vals = [float(ml_sub[ml_sub['Model'] == m]['Accuracy'].values[0]) for m in models_order] + [0.8676]
    auc_vals = [float(ml_sub[ml_sub['Model'] == m]['ROC_AUC'].values[0]) for m in models_order] + [0.9369]
    f1_vals  = [float(ml_sub[ml_sub['Model'] == m]['F1_Score'].values[0]) for m in models_order] + [0.8803]

    fig, ax = plt.subplots(figsize=(12.5, 6))
    x_m = np.arange(len(display_names))
    w_m = 0.25
    ax.bar(x_m - w_m, acc_vals, w_m, label='Accuracy', color='#4C78A8', edgecolor='black')
    ax.bar(x_m,       f1_vals,  w_m, label='F1-Score', color='#72B7B2', edgecolor='black')
    ax.bar(x_m + w_m, auc_vals, w_m, label='ROC-AUC',  color='#F58518', edgecolor='black')

    for j in range(len(display_names)):
        is_q = (j == len(display_names) - 1)
        ax.text(x_m[j] - w_m, acc_vals[j] + 0.005, f"{acc_vals[j]*100:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold' if is_q else 'normal')
        ax.text(x_m[j] + w_m, auc_vals[j] + 0.005, f"{auc_vals[j]*100:.1f}%", ha='center', va='bottom', fontsize=9, fontweight='bold' if is_q else 'normal')

    ax.set_xticks(x_m)
    ax.set_xticklabels(display_names, fontsize=10.5, fontweight='bold')
    ax.set_ylim([0.78, 0.97])
    ax.set_ylabel('Performance Score', fontsize=11, fontweight='bold')
    ax.set_title('Global CAD Cohort (N = 1,870): QSDO-SC-ANFIS vs. Classical ML Baselines', fontsize=13.5, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10.5)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    fig2_path = os.path.join(comp_img_dir, 'global_cohort_qsdo_vs_classical_ml.png')
    plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig2_path}")

    # 5. Plot 3: Cross-Regional Covariate Shift vs Global Harmonization
    shift_df = pd.read_csv(os.path.join(results_dir, 'cross_regional_generalization.csv'))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    models_s = ['Logistic Regression', 'SVM (RBF)', 'Random Forest', 'XGBoost']
    labels_s = ['Logistic Regression', 'SVM (RBF)', 'Random Forest', 'GBDT / XGBoost']
    cohorts_s = ['Statlog (UK)', 'Indian (South Asia)', 'Z-Alizadeh Sani (Middle East)']
    x_s = np.arange(len(cohorts_s))
    w_s = 0.18
    cols_s = ['#5B8FF9', '#61DDAA', '#F6BD16', '#9270CA']

    for i, (m_key, m_lbl) in enumerate(zip(models_s, labels_s)):
        sub_s = shift_df[shift_df['Model'] == m_key]
        vals_s = [
            float(sub_s[sub_s['Test_Cohort'].str.contains('Statlog')]['Accuracy'].values[0]),
            float(sub_s[sub_s['Test_Cohort'].str.contains('Indian')]['Accuracy'].values[0]),
            float(sub_s[sub_s['Test_Cohort'].str.contains('Z-Alizadeh')]['Accuracy'].values[0]),
        ]
        ax.bar(x_s + (i - 1.5) * w_s, vals_s, w_s, label=f"Cleveland-Trained {m_lbl}", color=cols_s[i], edgecolor='black')

    ax.axhline(0.8676, color='#E8684A', linestyle='--', linewidth=2.2, label='Harmonized Global QSDO-SC-ANFIS (86.8% Acc)')
    ax.set_xticks(x_s)
    ax.set_xticklabels(cohorts_s, fontsize=11, fontweight='bold')
    ax.set_ylim([0.40, 1.05])
    ax.set_ylabel('Zero-Shot Transfer Accuracy', fontsize=11, fontweight='bold')
    ax.set_title('Cross-Continental Covariate Shift: Single-Cohort Transfer Collapse vs. Global QSDO-SC-ANFIS', fontsize=12.5, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9.5)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    fig3_path = os.path.join(comp_img_dir, 'cross_regional_covariate_shift.png')
    plt.savefig(fig3_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig3_path}")

    # 6. Plot 4: QSDO Adaptive Rule Parsimony Scaling across Single-Center vs 4-Continent Global Cohort
    q_sub = master_df[master_df['Optimizer'] == 'QSDO'].set_index('Cohort').loc[cohorts]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.bar(
        np.arange(len(cohorts)), q_sub['Rules_Mean'], yerr=q_sub['Rules_SD'],
        width=0.5, color=['#5B8FF9', '#5B8FF9', '#5B8FF9', '#5B8FF9', '#E8684A'],
        edgecolor='black', linewidth=1.2, capsize=5
    )
    for idx_b, (r_m, r_s) in enumerate(zip(q_sub['Rules_Mean'], q_sub['Rules_SD'])):
        ax.text(idx_b, r_m + r_s + 0.15, f"{r_m:.1f} ± {r_s:.1f} rules", ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_xticks(np.arange(len(cohorts)))
    ax.set_xticklabels(['Cleveland\n(1 Center, USA)', 'Statlog\n(1 Center, UK)', 'Indian\n(1 Region, India)', 'Z-Alizadeh\n(1 Center, Iran)', 'Global Cohort\n(4 Continents Merged)'], fontsize=10, fontweight='bold')
    ax.set_ylim([0, 6.5])
    ax.set_ylabel('Discovered Takagi-Sugeno Fuzzy Rules', fontsize=11, fontweight='bold')
    ax.set_title('QSDO MDL Rule-Base Scaling: 2–2.3 Rules on Single Centers vs. 4.4 Rules on 4-Continent Cohort', fontsize=12, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    fig4_path = os.path.join(comp_img_dir, 'qsdo_rule_parsimony_scaling.png')
    plt.savefig(fig4_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fig4_path}")

if __name__ == '__main__':
    main()
