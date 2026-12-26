"""Session 4 - Task 3: Generate 24-month society power dataset (96 rows across Blocks A-D)."""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    np.random.seed(42)
    months = pd.date_range("2024-01-01", periods=24, freq="MS")
    block_bases = {"A": 1800, "B": 2100, "C": 2350, "D": 2600}

    rows = []
    for m in months:
        summer_boost = 300 if m.month in (4, 5, 6) else 0
        for block, base in block_bases.items():
            noise = np.random.normal(loc=0.0, scale=80.0)
            units_kwh = round(base + summer_boost + noise, 2)
            bill_inr = round(units_kwh * 7.5, 2)
            rows.append(
                {
                    "month": m.strftime("%Y-%m-%d"),
                    "block": block,
                    "units_kwh": units_kwh,
                    "bill_inr": bill_inr,
                }
            )

    df = pd.DataFrame(rows)
    out_csv = BASE_DIR / "society_power.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}")


if __name__ == "__main__":
    main()
