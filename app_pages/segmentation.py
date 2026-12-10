"""Customer RFM segmentation and interactive prediction."""

import streamlit as st

from app_pages.charting import horizontal_bar_options
from app_pages.common import (
    ensure_model_assets,
    get_project_data,
    get_rfm_data,
    render_segment_profile_cards,
    segment_description,
)
from shopper_spectrum.core import predict_segment

st.title("Customer segments", icon=":material/groups:")
st.markdown("Turn three simple signals—when customers last purchased, how often they buy, and how much they spend—into useful customer groups.")

clean, _ = get_project_data()
assets = ensure_model_assets(clean)
if assets is None:
    st.stop()

rfm, reference_date = get_rfm_data()
defaults = rfm[["Recency", "Frequency", "Monetary"]].median()
observed_bounds = rfm[["Recency", "Frequency", "Monetary"]].quantile([0.01, 0.99])
st.subheader("Try a customer profile", icon=":material/person_search:")
st.caption(f"The defaults show a typical customer. Recency is measured against {reference_date:%b %d, %Y}.")
with st.form("segment_prediction", border=True):
    c1, c2, c3 = st.columns(3, gap="medium")
    recency = c1.number_input("Recency (days)", min_value=0, value=int(defaults["Recency"]), step=1, help="Days since the customer's last purchase, using the dataset reference date.")
    frequency = c2.number_input("Frequency (invoices)", min_value=1, value=max(1, int(defaults["Frequency"])), step=1, help="Number of distinct invoices for this customer.")
    monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=float(defaults["Monetary"]), step=10.0, help="Total positive sales value across the customer's transactions.")
    submitted = st.form_submit_button("Predict segment", type="primary", icon=":material/analytics:")

if submitted:
    entered = {"Recency": recency, "Frequency": frequency, "Monetary": monetary}
    outside = [
        f"{name} ({value:,.2f}; observed 1st–99th percentile {observed_bounds.loc[0.01, name]:,.2f}–{observed_bounds.loc[0.99, name]:,.2f})"
        for name, value in entered.items()
        if value < observed_bounds.loc[0.01, name] or value > observed_bounds.loc[0.99, name]
    ]
    if outside:
        st.warning(
            "This profile falls outside the typical customer range for " + "; ".join(outside) + ". "
            "The model will still return the nearest learned segment, so treat this result as an extrapolation.",
            title="Profile outside the observed range",
        )
    segment = predict_segment(assets["segmentation"], recency, frequency, monetary)
    segment_color = {
        "High-Value": "green",
        "Regular": "blue",
        "Occasional": "orange",
        "At-Risk": "red",
    }.get(segment, "gray")
    with st.container(border=True):
        st.badge(f"Predicted segment · {segment}", icon=":material/flag:", color=segment_color)
        st.write(segment_description(segment))

st.subheader("The customer mix", icon=":material/pie_chart:")
profile_col, chart_col = st.columns([1.3, 1], gap="large")
with profile_col.container(border=True):
    st.markdown("**Learned segment profiles**")
    render_segment_profile_cards(assets["profiles"])
with chart_col.container(border=True):
    st.markdown("**Customers in each segment**")
    st.echarts_chart(
        horizontal_bar_options(
            assets["profiles"].sort_values("Customers"),
            "Segment",
            "Customers",
            value_name="Customers",
            category_width=110,
        ),
        height=280,
        alt="Customer counts across High-Value, Regular, Occasional, and At-Risk segments",
    )
st.caption("Recency is in days; frequency is distinct invoices; monetary is total spend in the source currency.")
st.caption("The cluster labels are assigned after fitting by comparing cluster-average RFM values. KMeans cluster IDs have no inherent business meaning.")

