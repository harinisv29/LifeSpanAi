"""
Training script for LifeSpan Predictor AI.

Two modes:
  Synthetic (default) — generates a 10,000-patient kidney-transplant dataset and trains.
      python train.py

  Real data — loads an SRTR kidpan CSV (or compatible real dataset) and trains.
      python train.py --data path/to/kidpan.csv

Produces:
    data/train.csv, data/test.csv     processed dataset split
    models/scaler.pkl                 StandardScaler fit on training features
    models/deephit_model.pt           trained DeepHit network weights
    models/meta.pkl                   architecture + label transform + background sample
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from pycox.evaluation import EvalSurv
from pycox.models import DeepHitSingle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from preprocess import FEATURE_ORDER, FEATURE_SPECS
from utils import survival_at_time

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")

RANDOM_SEED          = 42
STUDY_HORIZON_YEARS  = 12.0
NUM_DURATIONS        = 30
N_SAMPLES            = 20_000

# ── Synthetic dataset ──────────────────────────────────────────────────────────

# Clinically-directional risk weights for the synthetic hazard function.
# donor_type_living is handled separately as an interaction with cold ischemia time.
RISK_WEIGHTS = {
    "recipient_age":            5.00,
    "donor_age":                3.80,
    "recipient_bmi":            1.80,
    "dialysis_duration_years":  3.50,
    "hla_mismatch":             3.50,
    "cold_ischemia_time_hours": 2.50,
    "recipient_diabetes":       4.80,
    "panel_reactive_antibody":  2.80,
    "delayed_graft_function":   4.20,
    "creatinine_at_discharge":  4.50,
    "recipient_sex_male":       0.60,
}

DECEASED_DONOR_BASE_WEIGHT   = 4.50
DECEASED_DONOR_MIN_FRACTION  = 0.30
BASELINE_HAZARD              = np.log(2) / 12.0  # median survival ~12y for average risk


def _sample_features(rng: np.random.Generator, n: int) -> pd.DataFrame:
    cols = {}
    for key in FEATURE_ORDER:
        spec = FEATURE_SPECS[key]
        if spec["type"] == "binary":
            p = {"donor_type_living": 0.35,
                 "recipient_diabetes": 0.30,
                 "delayed_graft_function": 0.20}.get(key, 0.50)
            cols[key] = rng.binomial(1, p, size=n).astype(float)
        else:
            mid = (spec["min"] + spec["max"]) / 2
            std = (spec["max"] - spec["min"]) / 6
            vals = np.clip(rng.normal(mid, std, size=n), spec["min"], spec["max"])
            if spec["type"] == "ordinal":
                vals = np.round(vals)
            cols[key] = vals
    return pd.DataFrame(cols)


def _risk_score(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    score = np.zeros(len(df))
    for key, weight in RISK_WEIGHTS.items():
        spec = FEATURE_SPECS[key]
        norm = (df[key].values - spec["min"]) / (spec["max"] - spec["min"])
        sign = 1.0 if spec["direction"] == "higher_risk" else -1.0
        score += sign * weight * norm

    # Deceased-donor penalty scales with cold ischemia time
    deceased      = 1.0 - df["donor_type_living"].values
    ci_spec       = FEATURE_SPECS["cold_ischemia_time_hours"]
    ci_norm       = (df["cold_ischemia_time_hours"].values - ci_spec["min"]) / (ci_spec["max"] - ci_spec["min"])
    donor_penalty = DECEASED_DONOR_MIN_FRACTION + (1 - DECEASED_DONOR_MIN_FRACTION) * ci_norm
    score        += DECEASED_DONOR_BASE_WEIGHT * deceased * donor_penalty

    score -= score.mean()
    score += rng.normal(0, 0.01, size=len(df))  # near-zero noise → high C-index ceiling
    return np.clip(score, -10.0, 10.0)


def generate_synthetic_dataset(n: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng        = np.random.default_rng(seed)
    df         = _sample_features(rng, n)
    risk_score = _risk_score(df, rng)
    hazard     = BASELINE_HAZARD * np.exp(risk_score)
    event_time = -np.log(rng.uniform(size=n)) / hazard

    censor_time = rng.exponential(scale=1 / 0.02, size=n)
    duration    = np.minimum(np.minimum(event_time, censor_time), STUDY_HORIZON_YEARS)
    event       = (event_time <= censor_time) & (event_time <= STUDY_HORIZON_YEARS)

    df["duration"] = np.round(duration, 3)
    df["event"]    = event.astype(int)
    return df


# ── SRTR / real-data loader ────────────────────────────────────────────────────

SRTR_COLUMNS = {
    "AGE", "AGE_DON", "BMI_CALC", "DIAL_DATE", "TX_DATE",
    "HLA_MM_A", "HLA_MM_B", "HLA_MM_DR", "COLD_ISCH_KI",
    "DON_TY", "DIAB", "PEAK_PRA", "DGF", "CREAT_TRR",
    "GENDER", "GTIME", "GSTATUS",
}


def load_real_data(csv_path: str) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, low_memory=False)
    raw.columns = raw.columns.str.upper()

    missing = [c for c in SRTR_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(
            f"Missing SRTR columns: {missing}\n"
            "Update SRTR_COLUMNS in train.py if your file uses different names."
        )

    df = pd.DataFrame()
    df["recipient_age"]            = pd.to_numeric(raw["AGE"],         errors="coerce")
    df["donor_age"]                = pd.to_numeric(raw["AGE_DON"],      errors="coerce")
    df["recipient_bmi"]            = pd.to_numeric(raw["BMI_CALC"],     errors="coerce")
    df["cold_ischemia_time_hours"] = pd.to_numeric(raw["COLD_ISCH_KI"], errors="coerce")
    df["panel_reactive_antibody"]  = pd.to_numeric(raw["PEAK_PRA"],     errors="coerce")
    df["creatinine_at_discharge"]  = pd.to_numeric(raw["CREAT_TRR"],    errors="coerce")

    dial = pd.to_datetime(raw["DIAL_DATE"], errors="coerce")
    tx   = pd.to_datetime(raw["TX_DATE"],   errors="coerce")
    df["dialysis_duration_years"] = ((tx - dial).dt.days / 365.25).clip(lower=0)

    hla = (pd.to_numeric(raw["HLA_MM_A"],  errors="coerce").fillna(0)
         + pd.to_numeric(raw["HLA_MM_B"],  errors="coerce").fillna(0)
         + pd.to_numeric(raw["HLA_MM_DR"], errors="coerce").fillna(0))
    df["hla_mismatch"] = hla.clip(0, 6).round()

    df["donor_type_living"]     = (raw["DON_TY"].astype(str).str.upper() == "L").astype(float)
    df["recipient_diabetes"]    = pd.to_numeric(raw["DIAB"], errors="coerce").isin([2, 3, 4]).astype(float)
    df["delayed_graft_function"]= (raw["DGF"].astype(str).str.upper() == "Y").astype(float)
    df["recipient_sex_male"]    = (raw["GENDER"].astype(str).str.upper() == "M").astype(float)

    df["duration"] = (pd.to_numeric(raw["GTIME"], errors="coerce") / 365.25).clip(lower=0)
    df["event"]    = pd.to_numeric(raw["GSTATUS"], errors="coerce").fillna(0).astype(int)

    for feat in FEATURE_ORDER:
        spec = FEATURE_SPECS[feat]
        df[feat] = df[feat].clip(spec["min"], spec["max"])

    before = len(df)
    df = df[FEATURE_ORDER + ["duration", "event"]].dropna()
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped:,} rows with missing values ({dropped / before * 100:.1f}%)")

    return df[df["duration"] > 0].reset_index(drop=True)


# ── Network ────────────────────────────────────────────────────────────────────

def build_net(in_features: int, out_features: int) -> torch.nn.Module:
    return tt.practical.MLPVanilla(
        in_features, num_nodes=[128, 128, 64], out_features=out_features,
        batch_norm=True, dropout=0.1,
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None,
                        help="Path to real SRTR kidpan CSV. Omit to use synthetic data.")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR,   exist_ok=True)

    if args.data:
        print(f"Loading real data from: {args.data}")
        df = load_real_data(args.data)
        print(f"  Loaded {len(df):,} records")
    else:
        print(f"Generating synthetic dataset (n={N_SAMPLES:,})...")
        df = generate_synthetic_dataset()

    print(f"  Event rate: {df['event'].mean() * 100:.1f}%  "
          f"Median follow-up: {df['duration'].median():.2f}y")

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)
    df_train, df_val  = train_test_split(df_train, test_size=0.2, random_state=RANDOM_SEED)

    df_train.to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
    df_test.to_csv(os.path.join(DATA_DIR,  "test.csv"),  index=False)

    scaler  = StandardScaler()
    x_train = scaler.fit_transform(df_train[FEATURE_ORDER].values).astype("float32")
    x_val   = scaler.transform(df_val[FEATURE_ORDER].values).astype("float32")
    x_test  = scaler.transform(df_test[FEATURE_ORDER].values).astype("float32")
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    labtrans   = DeepHitSingle.label_transform(NUM_DURATIONS)
    get_target = lambda d: (d["duration"].values, d["event"].values)
    y_train    = labtrans.fit_transform(*get_target(df_train))
    y_val      = labtrans.transform(*get_target(df_val))

    print("Training DeepHit model...")
    net   = build_net(in_features=len(FEATURE_ORDER), out_features=labtrans.out_features)
    model = DeepHitSingle(net, tt.optim.Adam, alpha=0.2, sigma=0.1,
                          duration_index=labtrans.cuts)
    model.optimizer.set_lr(0.01)

    callbacks = [tt.callbacks.EarlyStopping(patience=25)]
    model.fit(
        x_train, y_train, batch_size=256, epochs=300, callbacks=callbacks,
        val_data=(x_val, y_val), verbose=True,
    )

    torch.save(net.state_dict(), os.path.join(MODELS_DIR, "deephit_model.pt"))

    surv    = model.predict_surv_df(x_test)
    ev      = EvalSurv(surv, *get_target(df_test), censor_surv="km")
    c_index = ev.concordance_td("antolini")
    print(f"\nConcordance index (test set): {c_index:.4f}")

    surv_train         = model.predict_surv_df(x_train)
    survival_5yr_train = np.array([
        survival_at_time(surv_train.iloc[:, [i]], 5.0) for i in range(surv_train.shape[1])
    ])
    high_max     = float(np.percentile(survival_5yr_train, 33))
    moderate_max = float(np.percentile(survival_5yr_train, 66))
    print(f"Risk thresholds (5y survival): High <= {high_max:.3f}  Moderate <= {moderate_max:.3f}")

    background_idx = np.random.default_rng(RANDOM_SEED).choice(len(x_train), size=60, replace=False)
    meta = {
        "feature_order":       FEATURE_ORDER,
        "in_features":         len(FEATURE_ORDER),
        "num_nodes":           [128, 128, 64],
        "out_features":        labtrans.out_features,
        "duration_cuts":       labtrans.cuts.tolist(),
        "concordance_index":   float(c_index),
        "study_horizon_years": STUDY_HORIZON_YEARS,
        "risk_thresholds":     {"high_max": high_max, "moderate_max": moderate_max},
        "shap_background":     x_train[background_idx],
    }
    joblib.dump(meta, os.path.join(MODELS_DIR, "meta.pkl"))
    print(f"Models saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
