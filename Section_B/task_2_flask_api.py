"""Section B - Task 2: Flask REST API for Order Predictions."""

from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request

MODEL_PATH = Path(__file__).resolve().parent / "delivery_model.joblib"
REQUIRED_FIELDS = ("distance_km", "num_items", "rain_flag")

# Load the trained Joblib model once at application startup (not per request)
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found at {MODEL_PATH}. Run task_1_delivery_model.py first."
    )
delivery_model = joblib.load(MODEL_PATH)

app = Flask(__name__)


@app.post("/predict")
def predict():
    """Validate JSON inputs and return rounded delivery time prediction in minutes."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify(
                {
                    "error": "Request body must be valid JSON containing distance_km, num_items, and rain_flag."
                }
            ),
            400,
        )

    missing = [f for f in REQUIRED_FIELDS if f not in payload or payload[f] is None]
    if missing:
        return (
            jsonify(
                {
                    "error": f"Missing required field(s): {', '.join(missing)}",
                    "missing_fields": missing,
                }
            ),
            400,
        )

    try:
        features = pd.DataFrame(
            [
                {
                    "distance_km": float(payload["distance_km"]),
                    "num_items": int(payload["num_items"]),
                    "rain_flag": int(payload["rain_flag"]),
                }
            ]
        )
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid field value type: {exc}"}), 400

    prediction = float(delivery_model.predict(features)[0])
    return jsonify({"predicted_delivery_time_min": round(prediction, 1)}), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
