"""Session 2 (Tasks 1-4) — Aarohan Tech & Cultural Fest Ticket Desk."""

import pandas as pd
import streamlit as st

EVENTS = {
    "Dance Night": 300,
    "Hackathon": 200,
    "Quiz League": 100,
    "Open Mic": 150,
}

st.title("Aarohan Tech & Cultural Fest — Booking Desk")

if "bookings" not in st.session_state:
    st.session_state["bookings"] = []

with st.sidebar:
    st.header("New Booking")
    visitor_name = st.text_input("Visitor Name")
    event = st.selectbox("Event", options=list(EVENTS.keys()))
    tickets = st.number_input("Tickets", min_value=1, max_value=10, value=1)
    visitor_type = st.radio("Visitor Type", options=["Student", "Guest"])
    coupons = st.slider("Food Coupons (Rs 40 each)", min_value=0, max_value=5, value=0)
    add_clicked = st.button("Add booking")

ticket_amount = int(tickets) * EVENTS[event]
discount = int(round(0.10 * ticket_amount)) if visitor_type == "Student" else 0
coupon_amount = int(coupons) * 40
final_total = ticket_amount - discount + coupon_amount

if add_clicked and visitor_name.strip():
    st.session_state["bookings"].append(
        {
            "Visitor": visitor_name.strip(),
            "Event": event,
            "Tickets": int(tickets),
            "Type": visitor_type,
            "Coupons": int(coupons),
            "Final Total (Rs)": final_total,
        }
    )

st.subheader("Current Price Breakdown")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Ticket Amount", f"Rs {ticket_amount:,}")
col2.metric("Discount", f"Rs {discount:,}")
col3.metric("Coupon Amount", f"Rs {coupon_amount:,}")
col4.metric("Final Total", f"Rs {final_total:,}")

st.subheader("Saved Bookings")
bookings = st.session_state["bookings"]
if bookings:
    df_bookings = pd.DataFrame(bookings)
    st.write(df_bookings)
    grand_total = sum(item["Final Total (Rs)"] for item in bookings)
    st.write(f"Total bookings: {len(bookings)} | Grand total: Rs {grand_total:,}")
else:
    st.info("No bookings added yet. Fill in visitor details in the sidebar and click 'Add booking'.")
