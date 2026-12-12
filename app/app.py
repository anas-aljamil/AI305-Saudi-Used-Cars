"""
AI305 Project – Task 4: Flask API serving the best models.

Routes
  GET  /health               -> service status + which models are loaded
  POST /predict/price        -> best regression model (predicted price in SAR)
  POST /predict/gear_type    -> best classification model (Automatic / Manual)

Every saved model is a full scikit-learn pipeline (imputation, scaling, one-hot
encoding and, for price, the log transform), so the API only has to turn the JSON
body into a one-row DataFrame. Fields that are missing are sent as NaN and
filled by the pipeline's imputers.
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("car-api")

app = Flask(__name__)

regressor = joblib.load(MODEL_DIR / "best_regressor.joblib")
gear_clf = joblib.load(MODEL_DIR / "best_classifier_gear_type.joblib")
info = json.loads((MODEL_DIR / "model_info.json").read_text())

REG_FEATURES = info["regression"]["features"]
GEAR_FEATURES = info["classification_gear_type"]["features"]
NUMERIC = {"Year", "Engine_Size", "Mileage", "Price"}

log.info("Loaded regression model: %s", info["regression"]["model"])
log.info("Loaded classification model: %s", info["classification_gear_type"]["model"])


def to_frame(payload, features):
    """Build a one-row DataFrame with the columns the pipeline expects."""
    row = {}
    for f in features:
        value = payload.get(f)
        if value is None or value == "":
            row[f] = np.nan
        elif f in NUMERIC:
            row[f] = float(value)
        elif f == "Negotiable":
            row[f] = "True" if str(value).strip().lower() in ("true", "1", "yes") else "False"
        else:
            row[f] = str(value)
    if "Price" in features and not pd.isna(row["Price"]) and row["Price"] < 5000:
        row["Price"] = np.nan  # prices below 5,000 SAR (or 0) were treated as "no price" in training
    return pd.DataFrame([row], columns=features)


def read_json():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return None
    return payload


@app.get("/health")
def health():
    return jsonify(status="ok", regression_model=info["regression"]["model"],
                   classification_model=info["classification_gear_type"]["model"])


@app.post("/predict/price")
def predict_price():
    payload = read_json()
    if payload is None:
        return jsonify(error="Send a JSON object with the car features."), 400
    try:
        X = to_frame(payload, REG_FEATURES)
        price = float(regressor.predict(X)[0])
    except (ValueError, TypeError) as exc:
        log.warning("Bad /predict/price request: %s", exc)
        return jsonify(error=str(exc)), 400
    log.info("/predict/price input=%s -> %.0f SAR", payload, price)
    return jsonify(model=info["regression"]["model"], predicted_price_sar=round(price, -2),
                   used_features=REG_FEATURES)


@app.post("/predict/gear_type")
def predict_gear_type():
    payload = read_json()
    if payload is None:
        return jsonify(error="Send a JSON object with the car features."), 400
    try:
        X = to_frame(payload, GEAR_FEATURES)
        label = str(gear_clf.predict(X)[0])
        result = {"model": info["classification_gear_type"]["model"], "predicted_gear_type": label,
                  "used_features": GEAR_FEATURES}
        if hasattr(gear_clf, "predict_proba"):
            proba = gear_clf.predict_proba(X)[0]
            result["probabilities"] = {str(c): round(float(p), 3) for c, p in zip(gear_clf.classes_, proba)}
    except (ValueError, TypeError) as exc:
        log.warning("Bad /predict/gear_type request: %s", exc)
        return jsonify(error=str(exc)), 400
    log.info("/predict/gear_type input=%s -> %s", payload, label)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
