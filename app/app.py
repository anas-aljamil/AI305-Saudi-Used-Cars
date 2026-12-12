"""
AI305 Project – Task 4: Flask API for the best models.

  GET  /health             -> checks that the service is running
  POST /predict/price      -> best regression model (price in SAR)
  POST /predict/gear_type  -> best classification model (Automatic / Manual)

The saved models are full scikit-learn pipelines (they fill missing values, scale and
one-hot encode by themselves), so we only need to turn the JSON into a one-row table.
"""
import json
import logging

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = Flask(__name__)

regressor = joblib.load("models/best_regressor.joblib")
classifier = joblib.load("models/best_classifier_gear_type.joblib")
with open("models/model_info.json") as f:
    info = json.load(f)

PRICE_FEATURES = info["regression"]["features"]
GEAR_FEATURES = info["classification_gear_type"]["features"]


def make_row(data, features):
    """Build a one-row DataFrame from the JSON body. Missing fields become NaN."""
    row = {}
    for name in features:
        value = data.get(name)
        if value in (None, ""):
            row[name] = np.nan
        elif name in ("Year", "Engine_Size", "Mileage", "Price"):
            row[name] = float(value)
        elif name == "Negotiable":
            row[name] = "True" if str(value).lower() in ("true", "1", "yes") else "False"
        else:
            row[name] = str(value)
    # in training, a price of 0 or under 5,000 SAR was treated as "no price"
    if "Price" in row and row["Price"] < 5000:
        row["Price"] = np.nan
    return pd.DataFrame([row])


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict/price")
def predict_price():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object with the car features."), 400
    try:
        price = float(regressor.predict(make_row(data, PRICE_FEATURES))[0])
    except (ValueError, TypeError) as e:
        return jsonify(error=str(e)), 400
    app.logger.info("price request %s -> %.0f SAR", data, price)
    return jsonify(model=info["regression"]["model"], predicted_price_sar=round(price, -2))


@app.post("/predict/gear_type")
def predict_gear_type():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object with the car features."), 400
    try:
        row = make_row(data, GEAR_FEATURES)
        label = classifier.predict(row)[0]
        probs = classifier.predict_proba(row)[0]
    except (ValueError, TypeError) as e:
        return jsonify(error=str(e)), 400
    app.logger.info("gear_type request %s -> %s", data, label)
    return jsonify(model=info["classification_gear_type"]["model"],
                   predicted_gear_type=str(label),
                   probabilities={c: round(float(p), 3) for c, p in zip(classifier.classes_, probs)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
