"""
app.py — ForexML Flask Backend
================================
Loads pre-trained models saved by train_model.py.
Run train_model.py FIRST, then start this server.
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import math
import os

from train_model import (
    CURRENCY_PAIRS,
    generate_historical_data,
    create_features,
    train_single_model,
    load_model,
    predict_future,
    MODEL_REGISTRY,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)

# ── Helper ─────────────────────────────────────────────────────────────────────
def _get_model(pair, model_name):
    try:
        return load_model(pair, model_name)
    except FileNotFoundError:
        print(f"  ⚡ Model not found — training {model_name} for {pair} now…")
        train_single_model(pair, model_name, days=500)
        return load_model(pair, model_name)


def _evaluate(model, scaler, pair):
    raw_df    = generate_historical_data(pair, days=500)
    feat_df   = create_features(raw_df)
    feat_cols = [c for c in feat_df.columns if c not in ("date", "rate")]
    X         = feat_df[feat_cols].values
    y         = feat_df["rate"].values
    split     = int(len(X) * 0.80)
    X_test_sc = scaler.transform(X[split:])
    y_test    = y[split:]
    y_pred    = model.predict(X_test_sc)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    mape = float(np.mean(np.abs((y_test - y_pred) / (y_test + 1e-10))) * 100)
    acc  = max(0.0, min(100.0, (1 - mae / float(np.mean(y_test))) * 100))

    return {
        "mae":      round(mae,  6),
        "rmse":     round(rmse, 6),
        "r2":       round(r2,   4),
        "mape":     round(mape, 4),
        "accuracy": round(acc,  2),
    }


# ── Routes ──────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", currency_pairs=list(CURRENCY_PAIRS.keys()))


@app.route("/api/currencies")
def get_currencies():
    return jsonify({"currencies": list(CURRENCY_PAIRS.keys())})


@app.route("/api/historical", methods=["POST"])
def get_historical():
    data = request.json or {}
    pair = data.get("pair", "USD/EUR")
    days = int(data.get("days", 90))
    df   = generate_historical_data(pair, days=days)
    return jsonify({"success": True, "pair": pair, "data": df.to_dict(orient="records")})


@app.route("/api/predict", methods=["POST"])
def predict():
    data       = request.json or {}
    pair       = data.get("pair",             "USD/EUR")
    model_name = data.get("model",            "random_forest")
    pred_days  = int(data.get("prediction_days", 7))

    if pair not in CURRENCY_PAIRS:
        return jsonify({"success": False, "error": f"Unknown pair: {pair}"}), 400
    if model_name not in MODEL_REGISTRY:
        return jsonify({"success": False, "error": f"Unknown model: {model_name}"}), 400

    try:
        model, scaler, feature_cols = _get_model(pair, model_name)
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500

    hist_df      = generate_historical_data(pair, days=300)
    current_rate = round(float(hist_df["rate"].iloc[-1]), 6)
    predictions  = predict_future(model, scaler, feature_cols, pair, days=pred_days)
    metrics      = _evaluate(model, scaler, pair)

    return jsonify({
        "success":      True,
        "pair":         pair,
        "model":        model_name,
        "current_rate": current_rate,
        "metrics":      metrics,
        "historical":   hist_df.tail(60).to_dict(orient="records"),
        "predictions":  predictions,
    })


@app.route("/api/compare", methods=["POST"])
def compare_models():
    data = request.json or {}
    pair = data.get("pair", "USD/EUR")

    if pair not in CURRENCY_PAIRS:
        return jsonify({"success": False, "error": f"Unknown pair: {pair}"}), 400

    results = {}
    for model_name in MODEL_REGISTRY:
        try:
            model, scaler, _ = _get_model(pair, model_name)
            results[model_name] = _evaluate(model, scaler, pair)
        except Exception as exc:
            results[model_name] = {"error": str(exc)}

    return jsonify({"success": True, "pair": pair, "comparison": results})


@app.route("/api/train", methods=["POST"])
def retrain():
    data       = request.json or {}
    pair       = data.get("pair",  "USD/EUR")
    model_name = data.get("model", "random_forest")
    days       = int(data.get("days", 500))

    if pair not in CURRENCY_PAIRS:
        return jsonify({"success": False, "error": f"Unknown pair: {pair}"}), 400
    if model_name not in MODEL_REGISTRY:
        return jsonify({"success": False, "error": f"Unknown model: {model_name}"}), 400

    try:
        metrics = train_single_model(pair, model_name, days=days)
        return jsonify({"success": True, "metrics": metrics})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  ForexML — Flask API Server")
    print("  TIP: Run  python train_model.py  first")
    print("  Models auto-train on first request if missing")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
