import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIG_DIR = os.path.join(BASE_DIR, "original-data")
PROC_DIR = os.path.join(BASE_DIR, "processed-data")
os.makedirs(PROC_DIR, exist_ok=True)

MODEL_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "thalach", "exang", "oldpeak", "slope", "ca"
]
CONTINUOUS_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def load_cleveland():
    cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak",
        "slope", "ca", "thal", "target"
    ]
    path = os.path.join(ORIG_DIR, "cleveland.csv")
    df = pd.read_csv(path, header=None, names=cols)
    df = df.replace("?", pd.NA).apply(pd.to_numeric)
    df["target"] = df["target"].apply(lambda x: 0 if x == 0 else 1)
    df = df.dropna().drop(columns=["thal"]).reset_index(drop=True)
    df["ca"] = df["ca"].clip(0, 3)
    df["cohort"] = "Cleveland"
    return df


def load_statlog():
    cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak",
        "slope", "ca", "thal", "target"
    ]
    path = os.path.join(ORIG_DIR, "statlog.csv")
    df = pd.read_csv(path, header=None, sep=r"\s+", names=cols)
    df = df.replace("?", pd.NA).apply(pd.to_numeric)
    df["target"] = df["target"].apply(lambda x: 0 if x == 1 else 1)
    df = df.drop(columns=["thal"]).dropna().reset_index(drop=True)
    df["ca"] = df["ca"].clip(0, 3)
    df["cohort"] = "Statlog"
    return df


def load_indian():
    path = os.path.join(ORIG_DIR, "Cardiovascular_Disease_Dataset.csv")
    df = pd.read_csv(path)
    df = df.rename(columns={
        "gender": "sex",
        "chestpain": "cp",
        "restingBP": "trestbps",
        "serumcholestrol": "chol",
        "fastingbloodsugar": "fbs",
        "restingrelectro": "restecg",
        "maxheartrate": "thalach",
        "exerciseangia": "exang",
        "noofmajorvessels": "ca"
    })
    if "patientid" in df.columns:
        df = df.drop(columns=["patientid"])
    df["ca"] = df["ca"].clip(0, 3)
    df["cohort"] = "Indian"
    return df


def load_zalizadeh():
    path = os.path.join(BASE_DIR, "z+alizadeh+sani", "Z-Alizadeh sani dataset.xlsx")
    raw = pd.read_excel(path)

    df = pd.DataFrame()
    df["age"] = raw["Age"].astype(float)
    df["sex"] = (raw["Sex"].astype(str).str.strip().str.lower() == "male").astype(int)

    # Harmonize Chest Pain (0: Non-anginal/Asymptomatic low-risk, 1: Atypical, 2: Typical, 3: Typical + Functional Class)
    cp_vals = np.zeros(len(raw), dtype=int)
    cp_vals[raw["Atypical"].astype(str).str.upper() == "Y"] = 1
    cp_vals[raw["Typical Chest Pain"] == 1] = 2
    cp_vals[(raw["Typical Chest Pain"] == 1) & (raw["Function Class"] > 0)] = 3
    df["cp"] = cp_vals

    df["trestbps"] = raw["BP"].astype(float)

    # Friedewald Equation for Total Serum Cholesterol (mg/dL): LDL + HDL + 0.2 * TG
    df["chol"] = (raw["LDL"].astype(float) + raw["HDL"].astype(float) + 0.2 * raw["TG"].astype(float)).round(2)

    df["fbs"] = ((raw["FBS"].astype(float) > 120.0) | (raw["DM"] == 1)).astype(int)

    # Resting ECG: 0 = Normal, 1 = ST-T abnormality, 2 = LVH
    st_abn = (raw["St Elevation"] == 1) | (raw["St Depression"] == 1) | (raw["Tinversion"] == 1)
    lvh = raw["LVH"].astype(str).str.upper() == "Y"
    df["restecg"] = np.where(lvh, 2, np.where(st_abn, 1, 0))

    df["thalach"] = raw["PR"].astype(float)

    # Exercise / Exertional Angina or Functional Dyspnea
    exang = (
        (raw["Exertional CP"].astype(str).str.upper() == "Y") |
        (raw["Dyspnea"].astype(str).str.upper() == "Y") |
        (raw["Function Class"] > 0)
    )
    df["exang"] = exang.astype(int)

    # Quantitative ST depression / abnormality severity (oldpeak equivalent)
    df["oldpeak"] = (
        raw["St Depression"].astype(float) * 1.5 +
        raw["St Elevation"].astype(float) * 2.0 +
        raw["Tinversion"].astype(float) * 1.0
    ).round(2)

    # ST Segment Slope: 1 = Normal/Upsloping, 2 = Flat (ST dep or T inv), 3 = Downsloping/Severe (both or ST elev)
    slope = np.ones(len(raw), dtype=int)
    slope[(raw["St Depression"] == 1) | (raw["Tinversion"] == 1)] = 2
    slope[((raw["St Depression"] == 1) & (raw["Tinversion"] == 1)) | (raw["St Elevation"] == 1)] = 3
    df["slope"] = slope

    # Fluoroscopy / Wall Motion Vessel Territory Involvement (0 to 3)
    df["ca"] = raw["Region RWMA"].astype(int).clip(0, 3)

    # Target: Cath == 'Cad' -> 1, 'Normal' -> 0
    df["target"] = (raw["Cath"].astype(str).str.strip().str.lower() == "cad").astype(int)
    df["cohort"] = "Z-Alizadeh Sani"
    return df


def harmonize_for_global_merge(clev, stat, ind, zal):
    """
    Aligns categorical encodings across all 4 cohorts into a single unified schema
    for the Global Cohort (n = 1,870):
      - cp in {0, 1, 2, 3}
      - slope in {1, 2, 3}
      - ca in {0, 1, 2, 3}
      - 99th-percentile Winsorization on chol, trestbps, oldpeak
    """
    clev_g = clev.copy()
    stat_g = stat.copy()
    ind_g = ind.copy()
    zal_g = zal.copy()

    # Shift UCI 1..4 cp coding in Cleveland and Statlog to 0..3 to match Indian & Z-Alizadeh
    clev_g["cp"] = (clev_g["cp"] - 1).clip(0, 3)
    stat_g["cp"] = (stat_g["cp"] - 1).clip(0, 3)

    # Ensure slope is in 1..3 across all cohorts
    ind_g["slope"] = ind_g["slope"].clip(1, 3)

    # Impute zero cholesterol artifacts in Indian cohort with cohort median before Winsorization
    ind_median_chol = ind_g.loc[ind_g["chol"] > 0, "chol"].median()
    ind_g.loc[ind_g["chol"] <= 0, "chol"] = ind_median_chol

    global_df = pd.concat([clev_g, stat_g, ind_g, zal_g], ignore_index=True)

    # Winsorize continuous physiological features at 99th percentile
    for col in ["chol", "trestbps", "oldpeak"]:
        cap = global_df[col].quantile(0.99)
        global_df[col] = global_df[col].clip(upper=cap)

    return global_df


def main():
    clev = load_cleveland()
    stat = load_statlog()
    ind = load_indian()
    zal = load_zalizadeh()

    # Apply standard 99th percentile cholesterol cap from Cleveland for local benchmarks
    chol_cap = clev["chol"].quantile(0.99)
    for df in [clev, stat, ind, zal]:
        df["chol"] = df["chol"].clip(upper=chol_cap)

    # Save individual processed cohorts (10 model features + target)
    clev[MODEL_FEATURES + ["target"]].to_csv(os.path.join(PROC_DIR, "cleveland_processed.csv"), index=False)
    stat[MODEL_FEATURES + ["target"]].to_csv(os.path.join(PROC_DIR, "statlog_processed.csv"), index=False)
    ind[MODEL_FEATURES + ["target"]].to_csv(os.path.join(PROC_DIR, "indian_processed.csv"), index=False)
    zal[MODEL_FEATURES + ["target"]].to_csv(os.path.join(PROC_DIR, "zalizadeh_processed.csv"), index=False)

    # Build and save Global Harmonized Cohort (n = 1,870)
    global_df = harmonize_for_global_merge(clev, stat, ind, zal)

    # 1. Model-ready CSV (10 features + target) for direct MATLAB / Python evaluation
    global_model_path = os.path.join(PROC_DIR, "global_cad_cohort.csv")
    global_df[MODEL_FEATURES + ["target"]].to_csv(global_model_path, index=False)

    # 2. Full metadata CSV (including fbs, restecg, and cohort label)
    full_cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                 "thalach", "exang", "oldpeak", "slope", "ca", "target", "cohort"]
    global_full_path = os.path.join(PROC_DIR, "global_cad_cohort_full.csv")
    global_df[full_cols].to_csv(global_full_path, index=False)

    print("==========================================================")
    print("  MULTI-REGIONAL 4-COHORT HARMONIZATION COMPLETE")
    print("==========================================================")
    for name, df in [("Cleveland (USA)", clev), ("Statlog (Europe)", stat),
                     ("Indian (South Asia)", ind), ("Z-Alizadeh Sani (Middle East)", zal)]:
        cad_rate = df["target"].mean() * 100
        print(f"  {name:<32}: n = {len(df):4d} | CAD Prevalence = {cad_rate:5.1f}%")
    print("----------------------------------------------------------")
    print(f"  Global Harmonized Cohort        : n = {len(global_df):4d} | CAD Prevalence = {global_df['target'].mean()*100:5.1f}%")
    print("==========================================================")
    print(f"Saved: {global_model_path}")
    print(f"Saved: {global_full_path}")
    print(f"Saved: {os.path.join(PROC_DIR, 'zalizadeh_processed.csv')}")


if __name__ == "__main__":
    main()
