"""Session 7 (Tasks 2 & 3) — Gym Member Churn Risk Predictor & Overview App."""

from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "gym_churn_model.joblib"
DATA_PATH = BASE_DIR / "gym_members.csv"
FEATURE_COLUMNS = ["age", "visits_per_week", "months_active", "monthly_fee_inr"]

st.set_page_config(page_title="Gym Member Churn App", layout="wide")


@st.cache_resource
def load_churn_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_gym_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


st.title("Gym Member Churn Predictor & Overview")

with st.sidebar:
    st.header("Member Profile")
    age = st.number_input("Age", min_value=18, max_value=60, value=30)
    visits_per_week = st.slider("Visits per week", min_value=0, max_value=7, value=3)
    months_active = st.slider("Months active", min_value=1, max_value=36, value=12)
    monthly_fee_inr = st.selectbox("Monthly fee (Rs)", options=[800, 1200, 1800], index=1)

model = load_churn_model()
df = load_gym_data()

tab_check, tab_overview = st.tabs(["Check a member", "Gym overview"])

with tab_check:
    X_member = pd.DataFrame(
        [
            {
                "age": int(age),
                "visits_per_week": int(visits_per_week),
                "months_active": int(months_active),
                "monthly_fee_inr": int(monthly_fee_inr),
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    churn_prob = float(model.predict_proba(X_member)[0][1])
    churn_pct = churn_prob * 100.0

    st.metric(label="Predicted Churn Risk", value=f"{churn_pct:.1f}%")
    if churn_pct < 30.0:
        st.success("Low churn risk (below 30%). Member engagement looks healthy.")
    else:
        st.error("Elevated churn risk (30% or higher). Consider outreach or coaching check-in.")

with tab_overview:
    c1, c2 = st.columns(2)
    with c1:
        fee_churn = (
            df.groupby("monthly_fee_inr", as_index=False)["churned"]
            .mean()
            .assign(churn_rate_pct=lambda d: d["churned"] * 100.0)
        )
        fee_churn["monthly_fee_inr"] = fee_churn["monthly_fee_inr"].astype(str)
        bar_fig = px.bar(
            fee_churn,
            x="monthly_fee_inr",
            y="churn_rate_pct",
            title="Churn Rate by Monthly Fee Tier",
            labels={"monthly_fee_inr": "Monthly Fee (Rs)", "churn_rate_pct": "Churn Rate (%)"},
        )
        st.plotly_chart(bar_fig, use_container_width=True)

    with c2:
        hist_df = df.copy()
        hist_df["churn_status"] = hist_df["churned"].map({0: "Retained", 1: "Churned"})
        hist_fig = px.histogram(
            hist_df,
            x="visits_per_week",
            color="churn_status",
            barmode="group",
            title="Weekly Visits Distribution by Churn Status",
            labels={"visits_per_week": "Visits per Week", "churn_status": "Status"},
        )
        st.plotly_chart(hist_fig, use_container_width=True)
