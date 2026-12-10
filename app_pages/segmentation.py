"""Customer RFM segmentation and interactive prediction."""

import streamlit as st

from app_pages.common import ensure_model_assets, get_project_data, get_rfm_data, segment_description
from shopper_spectrum.core import predict_segment

st.title("Customer segments", icon=":material/groups:")
st.markdown("Turn three simple signals—when customers last purchased, how often they buy, and how much they spend—into useful customer groups.")

clean, _ = get_project_data()
assets = ensure_model_assets(clean)
if assets is None:
    st.stop()

rfm, reference_date = get_rfm_data()
defaults = rfm[["Recency", "Frequency", "Monetary"]].median()
st.subheader("Try a customer profile", icon=":material/person_search:")
st.caption(f"The defaults show a typical customer. Recency is measured against {reference_date:%b %d, %Y}.")
with st.form("segment_prediction", border=True):
    c1, c2, c3 = st.columns(3, gap="medium")
    recency = c1.number_input("Recency (days)", min_value=0, value=int(defaults["Recency"]), step=1, help="Days since the customer's last purchase, using the dataset reference date.")
    frequency = c2.number_input("Frequency (invoices)", min_value=0, value=int(defaults["Frequency"]), step=1, help="Number of distinct invoices for this customer.")
    monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=float(defaults["Monetary"]), step=10.0, help="Total positive sales value across the customer's transactions.")
    submitted = st.form_submit_button("Predict segment", type="primary", icon=":material/analytics:")

if submitted:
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
    st.dataframe(
        assets["profiles"],
        hide_index=True,
        column_config={
            "Recency": st.column_config.NumberColumn("Mean recency", format="%.1f"),
            "Frequency": st.column_config.NumberColumn("Mean frequency", format="%.1f"),
            "Monetary": st.column_config.NumberColumn("Mean spend", format="£%.2f"),
        },
        alt="Customer counts and mean RFM values for the four interpreted segments",
    )
with chart_col.container(border=True):
    st.markdown("**Customers in each segment**")
    st.bar_chart(
        assets["profiles"],
        x="Segment",
        y="Customers",
        color="#176B5C",
        horizontal=True,
        alt="Customer counts across High-Value, Regular, Occasional, and At-Risk segments",
    )
st.caption("Recency is in days; frequency is distinct invoices; monetary is total spend in the source currency.")
st.caption("The cluster labels are assigned after fitting by comparing cluster-average RFM values. KMeans cluster IDs have no inherent business meaning.")

