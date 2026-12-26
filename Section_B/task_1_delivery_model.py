"""Section B - Task 1: Save & Load a Delivery Time Predictor."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).resolve().parent / "delivery_model.joblib"


def build_dummy_dataset(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible synthetic delivery dataset with >= 100 rows."""
    rng = np.random.default_rng(seed)
    distance_km = np.round(rng.uniform(1.0, 15.0, size=n_rows), 2)
    num_items = rng.integers(1, 9, size=n_rows)
    rain_flag = rng.integers(0, 2, size=n_rows)
    noise = rng.normal(0.0, 2.0, size=n_rows)

    delivery_time_min = np.round(
        12.0 + 2.6 * distance_km + 1.5 * num_items + 7.5 * rain_flag + noise,
        1,
    )
    return pd.DataFrame(
        {
            "distance_km": distance_km,
            "num_items": num_items,
            "rain_flag": rain_flag,
            "delivery_time_min": delivery_time_min,
        }
    )


def main() -> None:
    print("=== Section B - Task 1: Save & Load a Delivery Time Predictor ===\n")
    df = build_dummy_dataset(n_rows=120, seed=42)
    feature_cols = ["distance_km", "num_items", "rain_flag"]
    X = df[feature_cols]
    y = df["delivery_time_min"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, y_pred)
    print(f"Dataset shape: {df.shape} | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Test RMSE: {rmse:.4f} minutes")

    joblib.dump(model, MODEL_PATH)
    size_kb = MODEL_PATH.stat().st_size / 1024.0
    print(f"Saved trained model to '{MODEL_PATH.name}' ({size_kb:.2f} KB)")

    reloaded_model = joblib.load(MODEL_PATH)
    sample = pd.DataFrame([{"distance_km": 6.5, "num_items": 3, "rain_flag": 1}])
    orig_pred = float(model.predict(sample)[0])
    reload_pred = float(reloaded_model.predict(sample)[0])

    print(f"\nSample input: {sample.to_dict(orient='records')[0]}")
    print(f"Original model prediction: {orig_pred:.6f} min")
    print(f"Reloaded model prediction: {reload_pred:.6f} min")

    try:
        assert np.isclose(orig_pred, reload_pred, atol=1e-9)
        print("Verification Result: PASS (Reloaded model output matches original output)")
    except AssertionError:
        print("Verification Result: FAIL (Prediction mismatch after reload)")


if __name__ == "__main__":
    main()
