"""Sessions 5 & 6 — Train RandomForestRegressor for used two-wheeler pricing."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "two_wheeler_model.pkl"


def main() -> None:
    np.random.seed(42)
    n_rows = 1000

    age_years = np.random.randint(1, 13, size=n_rows)
    km_driven = np.random.randint(2000, 90001, size=n_rows)
    engine_cc = np.random.randint(100, 351, size=n_rows)
    owners = np.random.randint(1, 4, size=n_rows)
    noise = np.random.normal(loc=0.0, scale=4000.0, size=n_rows)

    price_inr = (
        90000
        + 280 * engine_cc
        - 4500 * age_years
        - 0.35 * km_driven
        - 3000 * (owners - 1)
        + noise
    )

    df = pd.DataFrame(
        {
            "age_years": age_years,
            "km_driven": km_driven,
            "engine_cc": engine_cc,
            "owners": owners,
            "price_inr": price_inr,
        }
    )

    feature_cols = ["age_years", "km_driven", "engine_cc", "owners"]
    X = df[feature_cols]
    y = df["price_inr"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Test MAE: Rs {mae:,.2f}")
    print(f"Test R2:  {r2:.4f}")
    assert r2 >= 0.90, f"Expected R2 >= 0.90, got {r2:.4f}"

    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
