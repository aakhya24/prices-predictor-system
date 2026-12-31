import os

import mlflow.sklearn
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request


MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "mlruns/0/37fd669970544f8ca4bbc9dc7f821cf6/artifacts/model",
)

app = Flask(__name__)
model = mlflow.sklearn.load_model(MODEL_PATH)


def get_records(payload):
    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object")

    if "dataframe_records" in payload:
        records = payload["dataframe_records"]
    elif "records" in payload:
        records = payload["records"]
    else:
        records = payload

    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list):
        raise ValueError("Provide a record object or a list of records")

    return records


@app.get("/")
def index():
    return jsonify(
        {
            "service": "prices-predictor",
            "endpoints": ["GET /health", "POST /predict", "POST /invocations"],
        }
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_path": MODEL_PATH})


def predict(payload):
    records = get_records(payload)
    frame = pd.DataFrame(records)

    if hasattr(model, "feature_names_in_"):
        frame = frame.reindex(columns=model.feature_names_in_)
    elif hasattr(model, "named_steps"):
        preprocessor = model.named_steps.get("preprocessor")
        if hasattr(preprocessor, "feature_names_in_"):
            frame = frame.reindex(columns=preprocessor.feature_names_in_)

    if "Gr Liv Area" in frame.columns:
        frame["Gr Liv Area"] = np.log1p(pd.to_numeric(frame["Gr Liv Area"], errors="coerce"))

    predictions = model.predict(frame)
    return jsonify({"predictions": np.asarray(predictions).tolist()})


@app.post("/predict")
def predict_endpoint():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must contain valid JSON"}), 400

    try:
        return predict(payload)
    except Exception as error:
        return jsonify({"error": str(error)}), 400


@app.post("/invocations")
def invocations():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must contain valid JSON"}), 400

    try:
        result = predict(payload)
        predictions = result.get_json()["predictions"]
        return jsonify(predictions)
    except Exception as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "10000")))
