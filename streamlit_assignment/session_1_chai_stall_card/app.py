"""Session 1 (Tasks 1-3) — Kesar Kulhad Chai Corner Digital Menu Card."""

import datetime
import streamlit as st

st.title("Kesar Kulhad Chai Corner")
st.header("Menu")

st.markdown(
    """
- **Adrak Elaichi Kulhad Chai — Rs 30**
- Masala Cutting Chai — Rs 20
- **Saffron Badam Chai — Rs 45**
- Bun Maska Toast — Rs 35
- Crispy Kanda Bhajiya — Rs 50
- Baked Methi Khakhra (2 pcs) — Rs 30
- Lemon Mint Iced Chai — Rs 40
"""
)

st.write("Opening hours: Daily 6:30 AM to 10:30 PM (Navrangpura Corner, Ahmedabad)")
st.write(f"Last updated: {datetime.datetime.now().strftime('%H:%M:%S')}")
st.caption("Freshly brewed in earthenware kulhads. Prices inclusive of GST.")
