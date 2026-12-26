"""Sessions 5 & 6 — Used Two-Wheeler Price Estimator Streamlit App."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "two_wheeler_model.pkl"
FEATURE_COLUMNS = ["age_years", "km_driven", "engine_cc", "owners"]


def format_indian_inr(amount: int) -> str:
    """Format integer rupees in Indian grouping style (e.g. 113300 -> '1,13,300')."""
    s = str(int(amount))
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    return ",".join(reversed(parts)) + "," + last3


@st.cache_resource
def load_price_model():
    return joblib.load(MODEL_PATH)


st.title("Used Two-Wheeler Price Estimator")

try:
    model = load_price_model()
except FileNotFoundError:
    st.error(
        f"Model file '{MODEL_PATH.name}' was not found. "
        "Please run `python train_model.py` first."
    )
    st.stop()

with st.form("price_estimator_form"):
    age_years = st.number_input("Age (years)", min_value=1, max_value=12, value=3)
    km_driven = st.number_input(
        "Kilometers driven", min_value=0, max_value=90000, value=15000, step=500
    )
    engine_cc = st.selectbox(
        "Engine CC", options=[100, 110, 125, 150, 200, 350], index=3
    )
    owners = st.radio("Previous owners", options=[1, 2, 3], horizontal=True)
    submitted = st.form_submit_button("Estimate price")

if submitted:
    if age_years > 5 and km_driven < 5000:
        st.error(
            "Invalid listing: vehicles older than 5 years with fewer than 5,000 km "
            "cannot be estimated automatically."
        )
    else:
        X = pd.DataFrame(
            [
                {
                    "age_years": int(age_years),
                    "km_driven": int(km_driven),
                    "engine_cc": int(engine_cc),
                    "owners": int(owners),
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        raw_pred = float(model.predict(X)[0])
        rounded_pred = int(round(raw_pred / 100.0) * 100)
        st.success(f"Estimated price: Rs {format_indian_inr(rounded_pred)}")

        # 10th and 90th percentile prediction range across all decision trees
        X_np = X.to_numpy()
        tree_preds = np.array([float(tree.predict(X_np)[0]) for tree in model.estimators_])
        p10 = int(round(np.percentile(tree_preds, 10) / 100.0) * 100)
        p90 = int(round(np.percentile(tree_preds, 90) / 100.0) * 100)
        st.info(
            f"Likely market range (10th–90th percentile across {len(model.estimators_)} trees): "
            f"Rs {format_indian_inr(p10)} to Rs {format_indian_inr(p90)}"
        )
