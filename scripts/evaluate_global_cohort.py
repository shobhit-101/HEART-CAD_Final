import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from harmonize_global_cohort import main as run_harmonization, MODEL_FEATURES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "processed-data")
RES_DIR = os.path.join(BASE_DIR, "results", "baseline_v1")
IMG_DIR = os.path.join(BASE_DIR, "analysis_images", "baseline_v1")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

QSDO_FEATURES = ["ca", "cp", "slope", "trestbps"]


def get_classifiers():
    xgb_clf = (
        XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                      eval_metric="logloss", random_state=42)
        if HAS_XGB else
        GradientBoostingClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
    )
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=150, random_state=42))
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7))
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", xgb_clf)
        ])
    }


def generate_4cohort_distribution_plot():
    full_path = os.path.join(PROC_DIR, "global_cad_cohort_full.csv")
    df = pd.read_csv(full_path)

    plot_features = MODEL_FEATURES + ["target"]
    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    axes = axes.flatten()

    for i, feat in enumerate(plot_features):
        ax = axes[i]
        sns.kdeplot(
            data=df,
            x=feat,
            hue="cohort",
            fill=True,
            common_norm=False,
            palette="muted",
            alpha=0.45,
            linewidth=1.2,
            ax=ax,
            warn_singular=False
        )
        ax.set_title(f"Distribution of {feat}", fontsize=12, fontweight="bold")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")

    for j in range(len(plot_features), len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle("Cross-Continental Covariate Shift Across 4 Harmonized Cohorts (n = 1,870)", fontsize=16, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(IMG_DIR, "distribution_comparison_4cohorts.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved 4-cohort KDE plot -> {out_path}")


def evaluate_cross_regional_shift():
    """
    Demonstrates why single-center Western training fails under cross-continental covariate shift:
    Trains on Cleveland (USA) and evaluates directly on Statlog (EU), Indian (South Asia),
    and Z-Alizadeh Sani (Middle East).
    """
    df_full = pd.read_csv(os.path.join(PROC_DIR, "global_cad_cohort_full.csv"))
    clev = df_full[df_full["cohort"] == "Cleveland"]

    X_train = clev[MODEL_FEATURES]
    y_train = clev["target"]

    rows = []
    for model_name, clf in get_classifiers().items():
        clf.fit(X_train, y_train)
        for target_cohort in ["Statlog", "Indian", "Z-Alizadeh Sani"]:
            sub = df_full[df_full["cohort"] == target_cohort]
            X_test = sub[MODEL_FEATURES]
            y_test = sub["target"]

            preds = clf.predict(X_test)
            probas = clf.predict_proba(X_test)[:, 1]

            rows.append({
                "Train_Cohort": "Cleveland (USA)",
                "Test_Cohort": target_cohort,
                "Model": model_name,
                "Accuracy": round(accuracy_score(y_test, preds), 4),
                "ROC_AUC": round(roc_auc_score(y_test, probas), 4),
                "Sensitivity": round(recall_score(y_test, preds), 4),
                "F1_Score": round(f1_score(y_test, preds), 4)
            })

    shift_df = pd.DataFrame(rows)
    out_csv = os.path.join(BASE_DIR, "results", "cross_regional_generalization.csv")
    shift_df.to_csv(out_csv, index=False)
    print(f"[Shift] Saved cross-regional generalization table -> {out_csv}")
    return shift_df


def evaluate_global_cohort_baselines():
    """
    Evaluates all 5 classical ML baselines via 10-fold Stratified CV on the unified
    Global Cohort (n = 1,870) using both All 10 Features and the 4 QSDO Physiological Features.
    """
    df = pd.read_csv(os.path.join(PROC_DIR, "global_cad_cohort.csv"))
    y = df["target"]
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    rows = []
    for subset_name, feat_list in [("All_10_Features", MODEL_FEATURES), ("QSDO_4_Features", QSDO_FEATURES)]:
        X = df[feat_list]
        for model_name, clf in get_classifiers().items():
            preds = cross_val_predict(clf, X, y, cv=skf, method="predict")
            probas = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]

            rows.append({
                "Feature_Subset": subset_name,
                "Model": model_name,
                "Accuracy": round(accuracy_score(y, preds), 4),
                "Precision": round(precision_score(y, preds), 4),
                "Sensitivity": round(recall_score(y, preds), 4),
                "F1_Score": round(f1_score(y, preds), 4),
                "ROC_AUC": round(roc_auc_score(y, probas), 4)
            })

    res_df = pd.DataFrame(rows)
    out_csv = os.path.join(RES_DIR, "global_cohort_baselines.csv")
    res_df.to_csv(out_csv, index=False)
    print(f"[Global Baselines] Saved 10-fold CV results -> {out_csv}")
    print("\n=== GLOBAL COHORT (n = 1,870) 10-FOLD CV BASELINES ===")
    print(res_df.to_string(index=False))
    return res_df


if __name__ == "__main__":
    run_harmonization()
    generate_4cohort_distribution_plot()
    evaluate_cross_regional_shift()
    evaluate_global_cohort_baselines()
