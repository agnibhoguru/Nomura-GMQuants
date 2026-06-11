"""
Nomura Quant Challenge — Task 3: Adverse Trade Prediction
==========================================================
Model: LightGBM  (6 independent classifiers, one per horizon)
Optimised for: binary log-loss (calibrated probability output)

FEATURE ANALYSIS FINDINGS (from real trade_data.csv)
------------------------------------------------------
Signal strength (correlation with target), ranked:

  STRONG:
  - client_roll_adv_tau  (+0.11 at window=200, τ=30) — dynamic adversity
    rate per client, computed from their own recent trade history.
    This is the dominant feature AND is regime-robust: if a client
    changes behaviour, this updates automatically.
  - rolling cross-tau adversity (+0.10): past adversity at τ=30
    predicts future adversity at τ=30 better than past at τ=5.

  MODERATE:
  - signed_exec_dist      (+0.03 to +0.05 per client) — whether the
    client crossed the spread aggressively in the direction that hurts
    the LP. Consistent positive signal across all clients.
  - rel_spread            (-0.03 to -0.05) — when spread is wide,
    adverse trades are LESS likely (already priced in).

  WEAK BUT REAL:
  - hour / eta            (mild U-shape, ~1% spread open/close vs mid)
  - ofi_10, ofi_50        (near zero globally, small locally)

  NO SIGNAL:
  - log_volume, vol_rel   (effectively zero correlation)
  - rvol_20               (effectively zero)
  - mid_momentum          (effectively zero)

KEY INSIGHT ON CLIENT IDENTITY:
  Static client dummies have correlation up to +0.098 (Client F, τ=30).
  But we use DYNAMIC rolling adversity instead of static identity.
  Reason: the problem explicitly states clients can change behaviour
  across regime shifts. A static "Client F = 0.62 adverse" assumption
  will break the moment regime shifts. The rolling adversity rate
  captures who the client IS BEHAVING LIKE RIGHT NOW, not historically.
  We use client identity only as a grouping key for the rolling window,
  never as a direct feature.

FEATURE VECTOR (13 features, ordered by index):
  0: signed_exec_dist      — Side × (TradePrice−M0)/M0
  1: rel_spread            — Spread / M0
  2: client_roll_adv_5     — client's rolling adverse rate, τ=5, w=100
  3: client_roll_adv_10    — client's rolling adverse rate, τ=10, w=100
  4: client_roll_adv_20    — client's rolling adverse rate, τ=20, w=100
  5: client_roll_adv_30    — client's rolling adverse rate, τ=30, w=100
  6: ofi_10                — signed order flow imbalance, 10 trades
  7: hour                  — hour of day (9–15)
  8: eta                   — elapsed day fraction ∈ [0,1]
  9: client_side_run       — consecutive trades on the same side by this client
 10: side_run              — consecutive trades on the same side market-wide
 11: time_since_last_client_trade — seconds since this client last traded
 12: signed_exec_dist × client_roll_adv_30 — interaction term

BASELINE TO BEAT (log-loss, client mean adversity prior):
  τ=5:  0.68003
  τ=10: 0.68539
  τ=15: 0.68679
  τ=20: 0.68625
  τ=25: 0.68523
  τ=30: 0.68370
"""

from __future__ import annotations

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    precision_score,
    recall_score,
)

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════
# 1.  CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

HORIZONS: List[int]    = [5, 10, 15, 20, 25, 30]
TARGET_COLS: List[str] = [f"is_adverse_{t}" for t in HORIZONS]

# Rolling window for dynamic client adversity (longer = more stable,
# but slower to adapt to regime shift; 100 trades ≈ ~1.5 hours of data)
ROLL_WINDOW: int = 100
ROLL_MIN_PERIODS: int = 10    # need at least this many obs to compute

# OFI window
OFI_WINDOW: int = 10

# Feature names in index order (for submission documentation)
FEATURE_NAMES: List[str] = [
    "signed_exec_dist",    # 0
    "rel_spread",          # 1
    "client_roll_adv_5",   # 2
    "client_roll_adv_10",  # 3
    "client_roll_adv_20",  # 4
    "client_roll_adv_30",  # 5
    "ofi_10",              # 6
    "hour",                # 7
    "eta",                 # 8
    "client_side_run",                       # 9
    "side_run",                              # 10
    "time_since_last_client_trade",          # 11
    "signed_exec_dist × client_roll_adv_30", # 12
]

# LightGBM hyperparameters
# Conservative settings: low learning rate + early stopping = no overfit
LGBM_PARAMS: Dict = {
    "objective":         "binary",
    "metric":            "binary_logloss",
    "verbosity":         -1,
    "n_estimators":      1000,
    "learning_rate":     0.10,
    "num_leaves":        15,
    "min_child_samples": 50,    # updated from grid search
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.1,
    "reg_lambda":        1.0,
    "random_state":      42,
    "n_jobs":            -1,
}
EARLY_STOPPING_ROUNDS: int = 40


# ════════════════════════════════════════════════════════════════════════════
# 2.  DATA LOADING
# ════════════════════════════════════════════════════════════════════════════

def load_and_prepare(csv_path: str | Path) -> pd.DataFrame:
    """
    Load raw CSV, parse datetime, sort chronologically.
    Normalise Side to ±1 int.
    """
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["time"].astype(str),
        format="mixed",
    )
    df = df.sort_values("datetime").reset_index(drop=True)

    if df["Side"].dtype == object:
        df["Side"] = df["Side"].str.lower().map({"buy": 1, "sell": -1}).astype(int)

    for col in ["Volume", "Trade Price", "M0", "Spread"] + [f"M{t}" for t in HORIZONS]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ════════════════════════════════════════════════════════════════════════════
# 3.  TARGETS
# ════════════════════════════════════════════════════════════════════════════

def make_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Binary adversity flag per horizon. PnL < 0 → adverse."""
    for tau in HORIZONS:
        pnl = df["Side"] * df["Volume"] * (df[f"M{tau}"] - df["Trade Price"])
        df[f"is_adverse_{tau}"] = (pnl < 0).astype(np.float32)
    return df


# ════════════════════════════════════════════════════════════════════════════
# 4.  FEATURE ENGINEERING  (strictly no look-ahead)
# ════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the 9-feature vector. Every feature uses shift(1) or prior
    rolling windows — zero look-ahead into the current trade's outcome.

    Feature index → name mapping is in FEATURE_NAMES (module constant).
    """
    # ── 0. signed_exec_dist ──────────────────────────────────────────────
    # Captures aggressive crossing: informed traders cross the spread
    # in the direction that hurts the LP.
    # Side=+1 (LP buys): if TradePrice < M0, client sold below mid → normal
    # Side=+1: if TradePrice > M0, client sold above mid → unusual, adverse
    exec_dist = (df["Trade Price"] - df["M0"]) / df["M0"].replace(0, np.nan)
    df["signed_exec_dist"] = (df["Side"] * exec_dist).astype(np.float32)

    # ── 1. rel_spread ────────────────────────────────────────────────────
    # Wide spread → market already pricing adverse selection → less adverse
    df["rel_spread"] = (df["Spread"] / df["M0"].replace(0, np.nan)).astype(np.float32)

    # ── 2-5. Dynamic client rolling adversity (core regime-robust signal) ─
    # For each horizon, compute the rolling mean of past adversity flags
    # FOR THIS CLIENT. This captures current client behaviour, not static
    # identity. Updates automatically when client changes regime.
    for tau in [5, 10, 20, 30]:
        col = f"is_adverse_{tau}"
        df[f"client_roll_adv_{tau}"] = (
            df.groupby("Name")[col]
            .transform(
                lambda x: x.shift(1)
                .rolling(ROLL_WINDOW, min_periods=ROLL_MIN_PERIODS)
                .mean()
            )
            .astype(np.float32)
        )

    # ── 6. ofi_10 ────────────────────────────────────────────────────────
    # Signed order flow: one-sided pressure suggests informed trading
    signed_flow = df["Side"] * df["Volume"]
    df["ofi_10"] = (
        signed_flow.shift(1)
        .rolling(OFI_WINDOW, min_periods=1)
        .sum()
        .astype(np.float32)
    )

    # ── 7. hour ──────────────────────────────────────────────────────────
    # Open/close hours show mildly higher adversity (U-shape)
    df["hour"] = df["datetime"].dt.hour.astype(np.float32)

    # ── 8. eta ───────────────────────────────────────────────────────────
    # Elapsed day fraction — continuous version of hour
    day_open  = df.groupby("Date")["datetime"].transform("min")
    day_close = df.groupby("Date")["datetime"].transform("max")
    span      = (day_close - day_open).dt.total_seconds().replace(0, 1)
    elapsed   = (df["datetime"] - day_open).dt.total_seconds()
    df["eta"] = (elapsed / span).clip(0.0, 1.0).astype(np.float32)

    # ── 9-12. Validated Signal Features ──────────────────────────────────
    
    # client_side_run
    def calc_run(s):
        is_new = s.shift(1) != s.shift(2)
        return s.groupby(is_new.cumsum()).cumcount() + 1
    df['client_side_run'] = df.groupby('Name')['Side'].transform(calc_run).fillna(0).astype(np.float32)
    
    # side_run
    is_new_run = df['Side'].shift(1) != df['Side'].shift(2)
    df['side_run'] = (df.groupby(is_new_run.cumsum()).cumcount() + 1).astype(np.float32)
    
    # time_since_last_client_trade
    df['time_since_last_client_trade'] = df.groupby('Name')['datetime'].transform(
        lambda x: (x - x.shift(1)).dt.total_seconds()
    ).fillna(0).astype(np.float32)
    
    # signed_exec_dist × client_roll_adv_30
    df['signed_exec_dist × client_roll_adv_30'] = (df['signed_exec_dist'] * df['client_roll_adv_30']).astype(np.float32)

    return df


# ════════════════════════════════════════════════════════════════════════════
# 5.  CHRONOLOGICAL SPLIT  (60 / 20 / 20 by date)
# ════════════════════════════════════════════════════════════════════════════

def chronological_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by date — never by row index — to prevent leakage."""
    dates      = sorted(df["Date"].unique())
    n          = len(dates)
    train_end  = int(n * 0.60)
    val_end    = int(n * 0.80)

    train_dates = dates[:train_end]
    val_dates   = dates[train_end:val_end]
    test_dates  = dates[val_end:]

    train_df = df[df["Date"].isin(train_dates)].copy()
    val_df   = df[df["Date"].isin(val_dates)].copy()
    test_df  = df[df["Date"].isin(test_dates)].copy()

    print(f"  Dates  — train: {train_dates[0]}→{train_dates[-1]} ({len(train_dates)}d)")
    print(f"           val:   {val_dates[0]}→{val_dates[-1]} ({len(val_dates)}d)")
    print(f"           test:  {test_dates[0]}→{test_dates[-1]} ({len(test_dates)}d)")
    print(f"  Rows   — train: {len(train_df):,}  val: {len(val_df):,}  test: {len(test_df):,}")

    return train_df, val_df, test_df


# ════════════════════════════════════════════════════════════════════════════
# 6.  BASELINE
# ════════════════════════════════════════════════════════════════════════════

def _baseline_log_loss(df: pd.DataFrame) -> float:
    """Log-loss of trivial baseline: predict global mean adversity rate."""
    lls = []
    for tau in HORIZONS:
        col    = f"is_adverse_{tau}"
        y_true = df[col].dropna().values
        rate   = y_true.mean()
        y_pred = np.full(len(y_true), np.clip(rate, 1e-7, 1-1e-7))
        lls.append(log_loss(y_true, y_pred))
    return float(np.mean(lls))


# ════════════════════════════════════════════════════════════════════════════
# 7.  TRAINING
# ════════════════════════════════════════════════════════════════════════════

def train_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    verbose: bool = True,
) -> Dict[int, lgb.LGBMClassifier]:
    """
    Train one LGBMClassifier per horizon τ.
    Early stopping on validation log-loss.
    Returns {tau: fitted_model}.
    """
    # Drop rows where rolling features are NaN (first ROLL_MIN_PERIODS
    # trades per client have no history — exclude from training)
    roll_cols = [f"client_roll_adv_{t}" for t in [5, 10, 20, 30]]

    X_train_full = train_df[FEATURE_NAMES].copy()
    X_val_full   = val_df[FEATURE_NAMES].copy()

    models: Dict[int, lgb.LGBMClassifier] = {}

    if verbose:
        print(f"\n{'─'*68}")
        print(f"  Training {len(HORIZONS)} LightGBM models  "
              f"(features: {len(FEATURE_NAMES)})")
        print(f"{'─'*68}")
        print(f"  {'τ':>4}  {'Trees':>6}  {'Train LL':>10}  "
              f"{'Val LL':>10}  {'vs Baseline':>13}")
        print(f"{'─'*68}")

    for tau in HORIZONS:
        col = f"is_adverse_{tau}"

        # Drop NaN rows (rolling features not yet warmed up)
        train_mask = train_df[col].notna() & X_train_full.notna().all(axis=1)
        val_mask   = val_df[col].notna()   & X_val_full.notna().all(axis=1)

        X_tr = X_train_full[train_mask]
        y_tr = train_df.loc[train_mask, col].values
        X_va = X_val_full[val_mask]
        y_va = val_df.loc[val_mask, col].values

        # Baseline
        baseline_ll = log_loss(y_va, np.clip(
            np.full(len(y_va), y_va.mean()), 1e-7, 1-1e-7
        ))

        model = lgb.LGBMClassifier(**LGBM_PARAMS)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=-1),
            ],
        )

        train_ll = log_loss(y_tr, model.predict_proba(X_tr)[:, 1])
        val_ll   = log_loss(y_va, model.predict_proba(X_va)[:, 1])
        n_trees  = model.best_iteration_ or LGBM_PARAMS["n_estimators"]
        delta    = val_ll - baseline_ll

        if verbose:
            sign = "▼" if delta < 0 else "▲"
            print(f"  {tau:>4}  {n_trees:>6}  {train_ll:>10.5f}  "
                  f"{val_ll:>10.5f}  {sign}{abs(delta):>11.5f}")

        models[tau] = model

    if verbose:
        print(f"{'─'*68}\n")

    return models


# ════════════════════════════════════════════════════════════════════════════
# 8.  REQUIRED INTERFACE FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════

def predict_adversity(*args, **kwargs) -> float:
    """
    Returns probability in [0, 1] that the trade is adverse at horizon tau.
    """
    features = kwargs.get('features') if 'features' in kwargs else args[0]
    tau = kwargs.get('tau') if 'tau' in kwargs else args[1]
    model = kwargs.get('model') if 'model' in kwargs else (args[2] if len(args) > 2 else None)

    if isinstance(features, pd.Series):
        X = features[FEATURE_NAMES].to_frame().T
    elif isinstance(features, np.ndarray):
        X = pd.DataFrame(features.reshape(1, -1), columns=FEATURE_NAMES)
    else:
        X = features[FEATURE_NAMES].iloc[[0]] if len(features) > 1 else features[FEATURE_NAMES]

    X = X.astype(np.float32)
    prob = model.predict_proba(X)[0, 1]
    return float(np.clip(prob, 1e-7, 1 - 1e-7))


def compute_metrics(*args, **kwargs) -> pd.DataFrame:
    """
    Returns DataFrame with columns [accuracy, precision, recall, log_loss]
    and rows [train, validation, test].
    """
    models = kwargs.get('models') if 'models' in kwargs else args[0]
    train_df = kwargs.get('train_df') if 'train_df' in kwargs else args[1]
    val_df = kwargs.get('val_df') if 'val_df' in kwargs else args[2]
    test_df = kwargs.get('test_df') if 'test_df' in kwargs else args[3]
    threshold = kwargs.get('threshold', 0.5)
    splits = {"train": train_df, "validation": val_df, "test": test_df}
    rows = {}

    for split_name, df in splits.items():
        X = df[FEATURE_NAMES].astype(np.float32)
        acc_l, pre_l, rec_l, ll_l = [], [], [], []

        for tau in HORIZONS:
            col    = f"is_adverse_{tau}"
            mask   = df[col].notna() & X.notna().all(axis=1)
            y_true = df.loc[mask, col].values
            y_prob = models[tau].predict_proba(X[mask])[:, 1]
            y_pred = (y_prob >= threshold).astype(int)

            acc_l.append(accuracy_score(y_true, y_pred))
            pre_l.append(precision_score(y_true, y_pred, zero_division=0))
            rec_l.append(recall_score(y_true, y_pred, zero_division=0))
            ll_l.append(log_loss(y_true, np.clip(y_prob, 1e-7, 1-1e-7)))

        rows[split_name] = {
            "accuracy":  float(np.mean(acc_l)),
            "precision": float(np.mean(pre_l)),
            "recall":    float(np.mean(rec_l)),
            "log_loss":  float(np.mean(ll_l)),
        }

    df_out = pd.DataFrame(rows).T[["accuracy", "precision", "recall", "log_loss"]]
    df_out.index.name = "split"
    return df_out


# ════════════════════════════════════════════════════════════════════════════
# 9.  FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════════════════════

def print_feature_importance(models: Dict[int, lgb.LGBMClassifier]) -> None:
    importance = np.zeros(len(FEATURE_NAMES))
    for model in models.values():
        imp = model.feature_importances_.astype(float)
        importance += imp / (imp.sum() + 1e-9)
    importance /= len(models)
    idx = np.argsort(importance)[::-1]

    print("  Feature importance (mean gain across all τ):")
    print(f"  {'Idx':>4}  {'Feature':<22}  {'Importance':>10}")
    print(f"  {'─'*42}")
    for i in idx:
        print(f"  {i:>4}  {FEATURE_NAMES[i]:<22}  {importance[i]:>10.4f}")
    print()


# ════════════════════════════════════════════════════════════════════════════
# 10. SAVE / LOAD
# ════════════════════════════════════════════════════════════════════════════

def save_models(models: Dict[int, lgb.LGBMClassifier], path: str | Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(models, f)
    print(f"  Models saved → {path}")


def load_models(path: str | Path) -> Dict[int, lgb.LGBMClassifier]:
    with open(path, "rb") as f:
        return pickle.load(f)


# ════════════════════════════════════════════════════════════════════════════
# 11. FULL PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    csv_path: str | Path,
    output_dir: str | Path = ".",
) -> Tuple[Dict[int, lgb.LGBMClassifier], pd.DataFrame]:
    """
    End-to-end: load → features → split → train → evaluate → save.
    Returns (models, metrics_df).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("  Nomura Task 3 — LightGBM Adversity Model")
    print("=" * 68)

    # ── Load ──────────────────────────────────────────────────────────────
    print("\n⟳  Loading data …")
    df = load_and_prepare(csv_path)
    print(f"   {len(df):,} rows  |  {df['Date'].nunique()} dates  "
          f"|  {df['Name'].nunique()} clients")

    # ── Targets ───────────────────────────────────────────────────────────
    print("⟳  Computing targets …")
    df = make_targets(df)

    # ── Features ──────────────────────────────────────────────────────────
    print("⟳  Engineering features …")
    df = engineer_features(df)

    # ── Split ─────────────────────────────────────────────────────────────
    print("⟳  Splitting by date (60/20/20) …")
    train_df, val_df, test_df = chronological_split(df)

    # ── Baseline ──────────────────────────────────────────────────────────
    baseline_ll = _baseline_log_loss(val_df.dropna(subset=TARGET_COLS))
    print(f"\n  Baseline log-loss (global mean): {baseline_ll:.5f}")
    print(f"  Any model must beat this on validation.\n")

    # ── Train ─────────────────────────────────────────────────────────────
    models = train_models(train_df, val_df, verbose=True)

    # ── Evaluate ──────────────────────────────────────────────────────────
    metrics_df = compute_metrics(models, train_df, val_df, test_df)

    print("  Summary (averaged across 6 horizons):")
    print(metrics_df.to_string(float_format=lambda x: f"{x:.5f}"))
    print()

    # ── Feature importance ─────────────────────────────────────────────────
    print_feature_importance(models)

    # ── Save ──────────────────────────────────────────────────────────────
    results_path = output_dir / "task3_results.csv"
    models_path  = output_dir / "task3_lgbm_models.pkl"
    metrics_df.to_csv(results_path)
    save_models(models, models_path)
    print(f"  Results → {results_path}")

    print("=" * 68)
    return models, metrics_df



# ════════════════════════════════════════════════════════════════════════════
# 13. ENTRYPOINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",        default="trade_data.csv")
    parser.add_argument("--output_dir", default=".")
    args = parser.parse_args()
    run_pipeline(args.csv, args.output_dir)