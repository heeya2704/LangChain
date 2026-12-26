"""Session 3 - Task 3: Generate synthetic Ahmedabad coaching dataset and wrong test CSV."""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    np.random.seed(42)
    n_rows = 150

    student_ids = [f"S{i:03d}" for i in range(1, n_rows + 1)]
    batches = np.random.choice(["Morning", "Evening", "Weekend"], size=n_rows)
    subjects = np.random.choice(["Maths", "Science", "English"], size=n_rows)
    marks = np.random.normal(loc=62, scale=15, size=n_rows).clip(0, 100).astype(int)
    attendance_pct = np.random.randint(50, 101, size=n_rows)
    fees_paid = np.random.choice(["Yes", "No"], size=n_rows, p=[0.8, 0.2])

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "batch": batches,
            "subject": subjects,
            "marks": marks,
            "attendance_pct": attendance_pct,
            "fees_paid": fees_paid,
        }
    )
    out_csv = BASE_DIR / "coaching_marks.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}")

    # 5-row invalid CSV for schema validation testing
    wrong_df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": ["x", "y", "z", "w", "v"]})
    wrong_csv = BASE_DIR / "wrong_file.csv"
    wrong_df.to_csv(wrong_csv, index=False)
    print(f"Saved 5-row wrong file to {wrong_csv}")


if __name__ == "__main__":
    main()
