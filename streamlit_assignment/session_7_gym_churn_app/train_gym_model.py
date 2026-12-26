"""Session 7 - Task 1: Generate gym_members.csv and train LogisticRegression churn model."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "gym_members.csv"
MODEL_PATH = BASE_DIR / "gym_churn_model.joblib"


def main() -> None:
    np.random.seed(42)
    n_rows = 600

    age = np.random.randint(18, 61, size=n_rows)
    visits_per_week = np.random.randint(0, 8, size=n_rows)
    months_active = np.random.randint(1, 37, size=n_rows)
    monthly_fee_inr = np.random.choice([800, 1200, 1800], size=n_rows)

    logit = 2.5 - 0.9 * visits_per_week - 0.04 * months_active
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (np.random.rand(n_rows) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "visits_per_week": visits_per_week,
            "months_active": months_active,
            "monthly_fee_inr": monthly_fee_inr,
            "churned": churned,
        }
    )
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved {len(df)} rows to {CSV_PATH}")

    feature_cols = ["age", "visits_per_week", "months_active", "monthly_fee_inr"]
    X = df[feature_cols]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print(f"Churn Precision: {precision_score(y_test, preds):.4f}")
    print(f"Churn Recall:    {recall_score(y_test, preds):.4f}")
    print(f"Churn F1-Score:  {f1_score(y_test, preds):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
