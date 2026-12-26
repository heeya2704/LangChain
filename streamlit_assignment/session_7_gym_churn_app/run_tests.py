"""Session 7 - Task 4: Automated probability sanity assertions for gym_churn_model.joblib."""

from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "gym_churn_model.joblib"
FEATURE_COLUMNS = ["age", "visits_per_week", "months_active", "monthly_fee_inr"]


def main() -> None:
    model = joblib.load(MODEL_PATH)

    high_risk_member = pd.DataFrame(
        [{"age": 28, "visits_per_week": 0, "months_active": 1, "monthly_fee_inr": 1200}],
        columns=FEATURE_COLUMNS,
    )
    low_risk_member = pd.DataFrame(
        [{"age": 28, "visits_per_week": 6, "months_active": 24, "monthly_fee_inr": 1200}],
        columns=FEATURE_COLUMNS,
    )

    p_high = float(model.predict_proba(high_risk_member)[0][1])
    p_low = float(model.predict_proba(low_risk_member)[0][1])

    print(f"High-risk (0 visits/wk, 1 month active) churn probability:  {p_high:.4f}")
    print(f"Low-risk  (6 visits/wk, 24 months active) churn probability: {p_low:.4f}")

    assert p_high > 0.60, f"Expected churn prob > 0.60, got {p_high:.4f}"
    assert p_low < 0.20, f"Expected churn prob < 0.20, got {p_low:.4f}"
    print("All gym churn model assertions PASSED.")


if __name__ == "__main__":
    main()
