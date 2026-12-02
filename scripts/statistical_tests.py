import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import os

# --- DeLong's Test Implementation ---
def compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T + 1
    return T2

def fastDeLong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov

def calc_pvalue(aucs, sigma):
    l = np.array([[1, -1]])
    z = np.abs(np.diff(aucs)) / np.sqrt(np.dot(np.dot(l, sigma), l.T))
    import scipy.stats
    return 2 * (1 - scipy.stats.norm.cdf(np.abs(z)))[0][0]

def delong_roc_test(ground_truth, predictions_one, predictions_two):
    order = np.lexsort((ground_truth,))
    ground_truth = ground_truth[order]
    predictions_one = predictions_one[order]
    predictions_two = predictions_two[order]
    
    m = int(ground_truth.sum())
    predictions_sorted_transposed = np.vstack((predictions_one, predictions_two))
    aucs, delongcov = fastDeLong(predictions_sorted_transposed, m)
    return calc_pvalue(aucs, delongcov)

#Bootstrapping CIs
def calculate_metrics_with_ci(y_true, y_pred, y_prob=None, n_resamples=1000):
    def acc_stat(true_labels, pred_labels):
        return accuracy_score(true_labels, pred_labels)
    def sens_stat(true_labels, pred_labels):
        return recall_score(true_labels, pred_labels)
    def spec_stat(true_labels, pred_labels):
        tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels).ravel()
        return tn / (tn + fp)
    def f1_stat(true_labels, pred_labels):
        return f1_score(true_labels, pred_labels)
    def auc_stat(true_labels, prob_labels):
        return roc_auc_score(true_labels, prob_labels)

    rng = np.random.default_rng(42)
    indices = np.arange(len(y_true))
    
    metrics = {
        'Accuracy': acc_stat(y_true, y_pred),
        'Sensitivity': sens_stat(y_true, y_pred),
        'Specificity': spec_stat(y_true, y_pred),
        'F1': f1_stat(y_true, y_pred)
    }
    
    if y_prob is not None:
        metrics['AUC'] = auc_stat(y_true, y_prob)

    cis = {}
    for stat_name, stat_fn in [('Accuracy', acc_stat), ('Sensitivity', sens_stat), 
                               ('Specificity', spec_stat), ('F1', f1_stat)]:
        boot_vals = []
        for _ in range(n_resamples):
            idx = rng.choice(indices, size=len(indices), replace=True)
            try:
                boot_vals.append(stat_fn(y_true.iloc[idx], y_pred.iloc[idx]))
            except:
                pass
        cis[stat_name] = (np.percentile(boot_vals, 2.5), np.percentile(boot_vals, 97.5))

    if y_prob is not None:
        boot_vals = []
        for _ in range(n_resamples):
            idx = rng.choice(indices, size=len(indices), replace=True)
            try:
                if len(np.unique(y_true.iloc[idx])) > 1:
                    boot_vals.append(auc_stat(y_true.iloc[idx], y_prob.iloc[idx]))
            except:
                pass
        cis['AUC'] = (np.percentile(boot_vals, 2.5), np.percentile(boot_vals, 97.5))
        
    return metrics, cis

#Main Test Execution
def run_tests():
    reports_dir = "../results/baseline_v1"
    anfis_pred_file = "../results/anfis_predictions.csv"
    
    if not os.path.exists(anfis_pred_file):
        print("ANFIS predictions file not found. You must run run_fa_opt_anfis.m first to generate it.")
        return

    anfis_df = pd.read_csv(anfis_pred_file).set_index("Row_ID")
    baseline_files = [f for f in os.listdir(reports_dir) if f.endswith("_predictions.csv")]
    
    if not baseline_files:
        print(f"No baseline prediction files found in {reports_dir}.")
        return

    print("METRICS WITH 95% CIs (FA-OPT-SC-ANFIS)")
    has_prob = 'Pred_Prob' in anfis_df.columns
    # Support for both True_Label and y_true column names just in case
    true_label_col = 'True_Label' if 'True_Label' in anfis_df.columns else anfis_df.columns[0]
    
    if true_label_col in anfis_df.columns and 'Pred_Label' in anfis_df.columns:
        metrics, cis = calculate_metrics_with_ci(anfis_df[true_label_col], anfis_df['Pred_Label'], 
                                                 anfis_df['Pred_Prob'] if has_prob else None)
        for k, v in metrics.items():
            print(f"{k:<15}: {v:.3f} (95% CI: [{cis[k][0]:.3f}, {cis[k][1]:.3f}])")
    print("-" * 65)

    print("=== STATISTICAL COMPARISON (McNemar with Holm-Bonferroni & DeLong) ===")
    
    mcnemar_p_values = []
    delong_p_values = []
    models = []
    
    for b_file in baseline_files:
        model_name = b_file.replace("_predictions.csv", "")
        b_df = pd.read_csv(os.path.join(reports_dir, b_file)).set_index("Row_ID")
        
        merged = anfis_df.join(b_df, lsuffix="_anfis", rsuffix="_base", how="inner")
        
        # Determine label columns
        t_col = 'True_Label_anfis' if 'True_Label_anfis' in merged.columns else 'True_Label'
        p_anfis = 'Pred_Label_anfis'
        p_base = 'Pred_Label_base'
        
        merged = merged.dropna(subset=[p_anfis, p_base, t_col])
        
        y_true = merged[t_col]
        y_anfis = merged[p_anfis]
        y_base = merged[p_base]
        
        # McNemar
        anfis_correct = (y_anfis == y_true)
        base_correct = (y_base == y_true)
        a = sum(anfis_correct & base_correct)
        b = sum(anfis_correct & ~base_correct)
        c = sum(~anfis_correct & base_correct)
        d = sum(~anfis_correct & ~base_correct)
        
        contingency_table = [[a, b], [c, d]]
        res = mcnemar(contingency_table, exact=True)
        mcnemar_p_values.append(res.pvalue)
        models.append(model_name)
        
        # DeLong
        prob_anfis = 'Pred_Prob_anfis' if 'Pred_Prob_anfis' in merged.columns else 'Pred_Prob'
        prob_base = 'Pred_Prob_base'
        
        if prob_anfis in merged.columns and prob_base in merged.columns:
            try:
                dp = delong_roc_test(y_true.values, merged[prob_anfis].values, merged[prob_base].values)
                delong_p_values.append(dp)
            except Exception as e:
                delong_p_values.append(np.nan)
        else:
            delong_p_values.append(np.nan)
            
    # Holm-Bonferroni correction
    reject_mcnemar, pvals_corrected_mcnemar, _, _ = multipletests(mcnemar_p_values, alpha=0.05, method='holm')
    
    valid_delong_idx = [i for i, p in enumerate(delong_p_values) if not np.isnan(p)]
    pvals_corrected_delong = np.array([np.nan] * len(delong_p_values))
    if valid_delong_idx:
        _, corrected_dp, _, _ = multipletests([delong_p_values[i] for i in valid_delong_idx], alpha=0.05, method='holm')
        for idx, corr_p in zip(valid_delong_idx, corrected_dp):
            pvals_corrected_delong[idx] = corr_p

    print(f"{'Baseline Model':<20} | {'McNemar (Raw)':<15} | {'McNemar (Holm)':<15} | {'DeLong (Holm)':<15}")
    print("-" * 75)
    for i in range(len(models)):
        m_raw = f"{mcnemar_p_values[i]:.4e}"
        m_holm = f"{pvals_corrected_mcnemar[i]:.4e}"
        d_holm = f"{pvals_corrected_delong[i]:.4e}" if not np.isnan(pvals_corrected_delong[i]) else "N/A"
        
        # Add a marker if significant
        m_holm += "*" if pvals_corrected_mcnemar[i] < 0.05 else " "
        d_holm += "*" if not np.isnan(pvals_corrected_delong[i]) and pvals_corrected_delong[i] < 0.05 else " "
        
        print(f"{models[i]:<20} | {m_raw:<15} | {m_holm:<15} | {d_holm:<15}")

if __name__ == "__main__":
    run_tests()
