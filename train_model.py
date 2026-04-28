"""
train_model.py — ForexML Training Pipeline
==========================================
Run this script ONCE before starting the Flask app.
It trains all 3 ML models for every currency pair and saves them to disk.

Usage:
    python train_model.py
    python train_model.py --pair USD/EUR --model random_forest
    python train_model.py --pair USD/INR --days 700
    python train_model.py --all
"""

import os
import math
import random
import joblib
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore")

# ── Constants ──────────────────────────────────────────────────────────────────
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

CURRENCY_PAIRS = {
    "USD/EUR": {"base": 0.92,  "volatility": 0.008},
    "USD/GBP": {"base": 0.79,  "volatility": 0.007},
    "USD/JPY": {"base": 149.5, "volatility": 0.90},
    "USD/INR": {"base": 83.1,  "volatility": 0.30},
    "USD/CAD": {"base": 1.36,  "volatility": 0.006},
    "USD/AUD": {"base": 1.53,  "volatility": 0.009},
    "USD/CHF": {"base": 0.88,  "volatility": 0.006},
    "USD/CNY": {"base": 7.24,  "volatility": 0.020},
    "EUR/GBP": {"base": 0.86,  "volatility": 0.005},
    "EUR/JPY": {"base": 162.5, "volatility": 0.80},
}

MODEL_REGISTRY = {
    "linear":         LinearRegression(),
    "ridge":          Ridge(alpha=1.0),
    "random_forest":  RandomForestRegressor(
                          n_estimators=200,
                          max_depth=10,
                          min_samples_split=5,
                          random_state=42,
                          n_jobs=-1,
                      ),
    "gradient_boost": GradientBoostingRegressor(
                          n_estimators=200,
                          max_depth=5,
                          learning_rate=0.05,
                          subsample=0.8,
                          random_state=42,
                      ),
}

# ── Data Generation ────────────────────────────────────────────────────────────
def generate_historical_data(pair: str, days: int = 500) -> pd.DataFrame:
    """
    Generate realistic synthetic OHLCV-style exchange rate data.
    Uses Geometric Brownian Motion + mean reversion (Ornstein-Uhlenbeck).
    """
    info = CURRENCY_PAIRS.get(pair, {"base": 1.0, "volatility": 0.01})
    base = info["base"]
    vol  = info["volatility"]

    random.seed(42 + abs(hash(pair)) % 1000)
    np.random.seed(42 + abs(hash(pair)) % 1000)

    dates  = [datetime.now() - timedelta(days=days - i) for i in range(days)]
    prices = [base]

    # Ornstein-Uhlenbeck parameters
    theta = 0.05   # mean-reversion speed
    mu    = base   # long-run mean
    sigma = vol    # noise level

    for _ in range(1, days):
        prev = prices[-1]
        # Mean-reversion + random shock
        drift   = theta * (mu - prev)
        shock   = sigma * np.random.randn()
        new_val = prev + drift + shock
        new_val = max(new_val, base * 0.5)   # floor
        prices.append(round(new_val, 6))

    df = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "rate": prices,
    })
    return df


# ── Feature Engineering ────────────────────────────────────────────────────────
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a rich feature matrix from a time-series rate column.
    Features:
      - Lag values          : lag_1 … lag_30
      - Rolling stats       : mean & std over 7/14/30-day windows
      - EMA                 : 7-day & 14-day Exponential Moving Average
      - Momentum            : 7-day & 30-day price change
      - Rate of Change      : percentage change over 7 days
      - Bollinger Band pos  : where rate sits within the band
      - Calendar features   : day_of_week, month, quarter
    """
    df = df.copy()
    df["rate"] = pd.to_numeric(df["rate"])

    # ---- Lag features ----
    for lag in [1, 2, 3, 5, 7, 10, 14, 21, 30]:
        df[f"lag_{lag}"] = df["rate"].shift(lag)

    # ---- Rolling statistics ----
    for w in [7, 14, 30]:
        df[f"roll_mean_{w}"] = df["rate"].rolling(w).mean()
        df[f"roll_std_{w}"]  = df["rate"].rolling(w).std()
        df[f"roll_min_{w}"]  = df["rate"].rolling(w).min()
        df[f"roll_max_{w}"]  = df["rate"].rolling(w).max()

    # ---- Exponential Moving Average ----
    df["ema_7"]  = df["rate"].ewm(span=7,  adjust=False).mean()
    df["ema_14"] = df["rate"].ewm(span=14, adjust=False).mean()
    df["ema_30"] = df["rate"].ewm(span=30, adjust=False).mean()

    # ---- Momentum ----
    df["momentum_7"]  = df["rate"] - df["rate"].shift(7)
    df["momentum_30"] = df["rate"] - df["rate"].shift(30)

    # ---- Rate of Change (%) ----
    df["roc_7"]  = df["rate"].pct_change(7)  * 100
    df["roc_14"] = df["rate"].pct_change(14) * 100

    # ---- Bollinger Band position ----
    roll_mean_20 = df["rate"].rolling(20).mean()
    roll_std_20  = df["rate"].rolling(20).std()
    df["bb_upper"]  = roll_mean_20 + 2 * roll_std_20
    df["bb_lower"]  = roll_mean_20 - 2 * roll_std_20
    df["bb_pos"]    = (df["rate"] - df["bb_lower"]) / (
                       df["bb_upper"] - df["bb_lower"] + 1e-10)

    # ---- Calendar features ----
    dt = pd.to_datetime(df["date"])
    df["day_of_week"] = dt.dt.dayofweek
    df["month"]       = dt.dt.month
    df["quarter"]     = dt.dt.quarter
    df["day_of_year"] = dt.dt.dayofyear

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ── Training ───────────────────────────────────────────────────────────────────
def train_single_model(
    pair: str,
    model_name: str,
    days: int = 500,
    cv_folds: int = 5,
) -> dict:
    """
    Train one model for one currency pair.
    Returns a metrics dict and saves model + scaler to disk.
    """
    print(f"\n  ▶  Training [{model_name}] for {pair} …")

    # 1. Data
    raw_df = generate_historical_data(pair, days=days)
    df     = create_features(raw_df)

    FEATURE_COLS = [c for c in df.columns if c not in ("date", "rate")]
    X = df[FEATURE_COLS].values
    y = df["rate"].values

    # 2. Train / test split (80/20, time-ordered)
    split   = int(len(X) * 0.80)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 3. Scaling
    scaler       = MinMaxScaler()
    X_train_sc   = scaler.fit_transform(X_train)
    X_test_sc    = scaler.transform(X_test)

    # 4. Fit
    import copy
    model = copy.deepcopy(MODEL_REGISTRY[model_name])
    model.fit(X_train_sc, y_train)

    # 5. Evaluate on test set
    y_pred = model.predict(X_test_sc)
    mae    = mean_absolute_error(y_test, y_pred)
    rmse   = math.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)
    mape   = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-10))) * 100
    acc    = max(0.0, min(100.0, (1 - mae / np.mean(y_test)) * 100))

    # 6. Cross-validation (TimeSeriesSplit)
    tscv      = TimeSeriesSplit(n_splits=cv_folds)
    X_all_sc  = scaler.transform(X)
    cv_scores = cross_val_score(model, X_all_sc, y, cv=tscv,
                                scoring="neg_mean_absolute_error")
    cv_mae    = -cv_scores.mean()

    metrics = {
        "pair":       pair,
        "model":      model_name,
        "mae":        round(mae,    6),
        "rmse":       round(rmse,   6),
        "r2":         round(r2,     4),
        "mape":       round(mape,   4),
        "accuracy":   round(acc,    2),
        "cv_mae":     round(cv_mae, 6),
        "train_rows": int(split),
        "test_rows":  int(len(X) - split),
        "features":   len(FEATURE_COLS),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 7. Save artefacts
    safe_pair = pair.replace("/", "_")
    joblib.dump(model,        f"{MODELS_DIR}/{safe_pair}_{model_name}_model.pkl")
    joblib.dump(scaler,       f"{MODELS_DIR}/{safe_pair}_{model_name}_scaler.pkl")
    joblib.dump(FEATURE_COLS, f"{MODELS_DIR}/{safe_pair}_{model_name}_features.pkl")

    _print_metrics(metrics)
    return metrics


def _print_metrics(m: dict):
    bar = "─" * 44
    print(f"     {bar}")
    print(f"     Accuracy : {m['accuracy']:>8.2f} %")
    print(f"     MAE      : {m['mae']:>12.6f}")
    print(f"     RMSE     : {m['rmse']:>12.6f}")
    print(f"     MAPE     : {m['mape']:>8.4f} %")
    print(f"     R²       : {m['r2']:>8.4f}")
    print(f"     CV-MAE   : {m['cv_mae']:>12.6f}  ({5}-fold TimeSeries CV)")
    print(f"     Rows     : {m['train_rows']} train / {m['test_rows']} test")
    print(f"     Features : {m['features']}")
    print(f"     {bar}")


# ── Load trained model (used by app.py) ───────────────────────────────────────
def load_model(pair: str, model_name: str):
    """
    Load a previously trained model + scaler + feature list from disk.
    Returns (model, scaler, feature_cols) or raises FileNotFoundError.
    """
    safe_pair = pair.replace("/", "_")
    model_path    = f"{MODELS_DIR}/{safe_pair}_{model_name}_model.pkl"
    scaler_path   = f"{MODELS_DIR}/{safe_pair}_{model_name}_scaler.pkl"
    features_path = f"{MODELS_DIR}/{safe_pair}_{model_name}_features.pkl"

    for p in (model_path, scaler_path, features_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Model file not found: {p}\n"
                f"Run:  python train_model.py --pair '{pair}' --model {model_name}"
            )

    model        = joblib.load(model_path)
    scaler       = joblib.load(scaler_path)
    feature_cols = joblib.load(features_path)
    return model, scaler, feature_cols


# ── Predict future rates ───────────────────────────────────────────────────────
def predict_future(
    model,
    scaler,
    feature_cols: list,
    pair: str,
    days: int = 7,
    history_days: int = 500,
) -> list:
    """
    Walk-forward forecast for `days` future trading days.
    Returns a list of dicts: [{date, predicted_rate}, …]
    """
    df_hist = generate_historical_data(pair, days=history_days)
    df_work = df_hist.copy()
    predictions = []

    for _ in range(days):
        df_feat = create_features(df_work)
        if df_feat.empty:
            break
        last_row = df_feat[feature_cols].iloc[-1:].values
        last_sc  = scaler.transform(last_row)
        pred     = model.predict(last_sc)[0]

        next_date = (
            datetime.strptime(df_work["date"].iloc[-1], "%Y-%m-%d")
            + timedelta(days=1)
        ).strftime("%Y-%m-%d")

        predictions.append({
            "date":           next_date,
            "predicted_rate": round(float(pred), 6),
        })

        new_row = pd.DataFrame({"date": [next_date], "rate": [pred]})
        df_work = pd.concat([df_work, new_row], ignore_index=True)

    return predictions


# ── CLI Entry-point ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="ForexML — Train currency exchange rate prediction models"
    )
    parser.add_argument(
        "--pair",
        type=str,
        default=None,
        help="Currency pair to train, e.g. 'USD/EUR'. Omit to train all.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model name. Omit to train all models.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=500,
        help="Days of historical data to use (default: 500).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train ALL pairs × ALL models (overrides --pair and --model).",
    )
    args = parser.parse_args()

    pairs  = list(CURRENCY_PAIRS.keys()) if (args.all or args.pair is None) else [args.pair]
    models = list(MODEL_REGISTRY.keys()) if (args.all or args.model is None) else [args.model]

    # Validate pair
    for p in pairs:
        if p not in CURRENCY_PAIRS:
            print(f"❌  Unknown pair '{p}'. Available: {list(CURRENCY_PAIRS.keys())}")
            return

    total   = len(pairs) * len(models)
    done    = 0
    summary = []

    print("\n" + "═" * 52)
    print("  ForexML — ML Training Pipeline")
    print(f"  Pairs  : {len(pairs)}    Models : {len(models)}")
    print(f"  Total  : {total} training jobs")
    print(f"  Data   : {args.days} days per pair")
    print("═" * 52)

    for pair in pairs:
        print(f"\n{'─'*52}")
        print(f"  PAIR: {pair}")
        print(f"{'─'*52}")
        for model_name in models:
            done += 1
            print(f"\n  [{done}/{total}]", end="")
            try:
                metrics = train_single_model(pair, model_name, days=args.days)
                summary.append(metrics)
            except Exception as exc:
                print(f"\n  ⚠  ERROR training {model_name} for {pair}: {exc}")

    # ── Summary Table ──────────────────────────────────────────────────────────
    print("\n\n" + "═" * 70)
    print("  TRAINING COMPLETE — Summary")
    print("═" * 70)
    print(f"  {'Pair':<12} {'Model':<16} {'Accuracy':>9} {'MAE':>12} {'R²':>8} {'MAPE':>8}")
    print("  " + "─" * 66)
    for m in sorted(summary, key=lambda x: (-x["accuracy"], x["pair"])):
        print(
            f"  {m['pair']:<12} {m['model']:<16}"
            f" {m['accuracy']:>8.2f}%"
            f" {m['mae']:>12.6f}"
            f" {m['r2']:>8.4f}"
            f" {m['mape']:>7.3f}%"
        )
    print("═" * 70)
    print(f"\n  ✅  {len(summary)} model(s) saved to → ./{MODELS_DIR}/")
    print("  ▶   Now run:  python app.py\n")


if __name__ == "__main__":
    main()
