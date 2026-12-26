"""Session 4 (Tasks 3, 4, 1, 2) — Society Power Consumption Dashboard."""

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent / "society_power.csv"

BLOCK_COLORS = {
    "A": "#1f77b4",
    "B": "#ff7f0e",
    "C": "#2ca02c",
    "D": "#d62728",
}


@st.cache_data
def load_power_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["month"] = pd.to_datetime(df["month"])
    return df


st.set_page_config(page_title="Society Power Dashboard", layout="wide")
st.title("Society Electricity Usage & Billing Dashboard")

df = load_power_data()

col1, col2 = st.columns(2)
metric_col = col1.selectbox("Metric", options=["units_kwh", "bill_inr"])
block_filter = col2.radio(
    "Block Filter", options=["All", "A", "B", "C", "D"], horizontal=True
)

plot_df = df if block_filter == "All" else df.loc[df["block"] == block_filter]
metric_label = "Units Consumed (kWh)" if metric_col == "units_kwh" else "Electricity Bill (Rs)"

st.subheader("Monthly Consumption Trend by Block")
line_fig = px.line(
    plot_df,
    x="month",
    y=metric_col,
    color="block",
    color_discrete_map=BLOCK_COLORS,
    title=f"Monthly {metric_label} by Block",
    labels={"month": "Month", metric_col: metric_label, "block": "Block"},
    hover_data={"month": "|%b %Y", "block": True, metric_col: ":.2f"},
)
st.plotly_chart(line_fig, use_container_width=True)

c_left, c_right = st.columns(2)

with c_left:
    st.subheader("Total 24-Month Units by Block")
    block_totals = (
        df.groupby("block", as_index=False)["units_kwh"]
        .sum()
        .sort_values(by="units_kwh", ascending=False)
    )
    bar_fig = px.bar(
        block_totals,
        x="block",
        y="units_kwh",
        color="block",
        color_discrete_map=BLOCK_COLORS,
        title="Total 24-Month Electricity Consumption per Block",
        labels={"block": "Block", "units_kwh": "Total Units (kWh)"},
    )
    st.plotly_chart(bar_fig, use_container_width=True)

with c_right:
    st.subheader("Society-Wide Monthly Units (All Blocks Summed)")
    monthly_totals = df.groupby("month")["units_kwh"].sum()
    st.area_chart(monthly_totals)
