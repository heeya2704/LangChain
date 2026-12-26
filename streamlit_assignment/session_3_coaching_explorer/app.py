"""Session 3 (Tasks 4, 1, 2) — Sabarmati Scholars Academy CSV Explorer."""

import pandas as pd
import streamlit as st

REQUIRED_COLUMNS = ["batch", "attendance_pct", "fees_paid"]

st.title("Sabarmati Scholars Academy — Coaching Marks Explorer")

uploaded_file = st.file_uploader("Upload student marks CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        st.error(f"Uploaded CSV is missing required column(s): {', '.join(missing)}")
        st.stop()

    st.write(f"Dataset dimensions: {df.shape[0]} rows x {df.shape[1]} columns")

    preview_rows = st.number_input(
        "Number of preview rows", min_value=5, max_value=50, value=10
    )
    st.subheader("Data Preview")
    st.dataframe(df.head(int(preview_rows)))

    st.subheader("Filter Students")
    batch_choice = st.selectbox("Batch", options=["All", "Morning", "Evening", "Weekend"])
    min_attendance = st.slider("Minimum attendance_pct", min_value=50, max_value=100, value=50)
    fees_choice = st.radio("fees_paid", options=["All", "Yes", "No"], horizontal=True)

    mask = df["attendance_pct"] >= min_attendance
    if batch_choice != "All":
        mask = mask & (df["batch"] == batch_choice)
    if fees_choice != "All":
        mask = mask & (df["fees_paid"] == fees_choice)

    filtered_df = df.loc[mask]
    st.write(f"Showing {len(filtered_df)} of {len(df)} students")
    st.dataframe(filtered_df)
else:
    st.info("Please upload a CSV file (for example, coaching_marks.csv) to explore student marks.")
