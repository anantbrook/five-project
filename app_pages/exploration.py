"""Exploratory analytics and model diagnostics."""

import numpy as np
import pandas as pd
import streamlit as st

from app_pages.charting import (
    histogram_options,
    horizontal_bar_options,
    line_chart_options,
    segment_scatter_options,
    similarity_heatmap_options,
)
from app_pages.common import (
    ensure_model_assets,
    get_exploration_analytics,
    get_project_data,
    partial_month_note,
    render_segment_profile_cards,
)


st.title("Explore purchase behavior", icon=":material/query_stats:")
st.markdown("Move from market-level activity to customer value and product relationships.")

clean, _ = get_project_data()
analytics = get_exploration_analytics()

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.markdown("**Transactions by country**")
        st.caption("Top markets ranked by distinct invoice count")
        st.echarts_chart(
            horizontal_bar_options(analytics["country"], "Country", "Transactions", value_name="Invoices", category_width=110),
            height=460,
            alt="Twelve leading countries ranked by distinct invoice count",
        )
with right:
    with st.container(border=True):
        st.markdown("**Top-selling products**")
        st.caption("The most purchased items by total units")
        st.echarts_chart(
            horizontal_bar_options(analytics["products"], "Description", "Units", value_name="Units sold", category_width=145),
            height=460,
            alt="Fifteen product descriptions ranked by total units sold",
        )

with st.container(border=True):
    st.subheader("Monthly purchase trend")
    st.echarts_chart(
        line_chart_options(
            analytics["monthly"],
            "Month",
            "Revenue",
            "Revenue (£)",
            smooth=True,
            fill=True,
        ),
        key="exploration_monthly_revenue",
        height=320,
        alt="Monthly sales revenue across the observed dataset period",
    )
    note = partial_month_note(clean["InvoiceDate"].max())
    if note:
        st.caption(note)

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.subheader("Spend per invoice")
        st.caption("Log scale keeps high-value orders from hiding the rest")
        st.echarts_chart(
            histogram_options(analytics["transaction_hist"], "log(1 + sales value)", "Invoices"),
            height=280,
            alt="Distribution of invoice values on a log one plus scale",
        )
with right:
    with st.container(border=True):
        st.subheader("Spend per customer")
        st.caption("Customer lifetime sales, shown on a log scale")
        st.echarts_chart(
            histogram_options(analytics["customer_hist"], "log(1 + sales value)", "Customers"),
            height=280,
            alt="Distribution of customer lifetime spend on a log one plus scale",
        )

rfm = analytics["rfm"]
st.subheader("Customer RFM distributions", icon=":material/stacked_bar_chart:")
st.caption(f"Recency is anchored to {analytics['reference_date']:%b %d, %Y}, the day after the final transaction.")
cols = st.columns(3, gap="medium")
rfm_charts = [
    (("Recency", False), "Recency (days)", False),
    (("Frequency", True), "Invoice frequency · log", True),
    (("Monetary", True), "Customer spend · log", True),
]
for col, (key, title, log_scale) in zip(cols, rfm_charts):
    hist = analytics["rfm_histograms"][key]
    with col.container(border=True):
        st.markdown(f"**{title}**")
        st.echarts_chart(
            histogram_options(hist, hist.columns[0], "Customers"),
            height=270,
            alt=f"Distribution of customer {title.lower()}",
        )

assets = ensure_model_assets(clean)
if assets is not None:
    st.subheader("Customer segment diagnostics", icon=":material/science:")
    best = assets["metrics"].sort_values("silhouette", ascending=False).iloc[0]
    st.caption(f"The four-persona model is kept for clear business interpretation. Best sampled silhouette among candidates: k={int(best['k'])}, score {best['silhouette']:.3f}.")
    inertia_col, silhouette_col = st.columns(2, gap="large")
    with inertia_col.container(border=True):
        st.markdown("**Elbow view**")
        st.echarts_chart(
            line_chart_options(assets["metrics"], "k", "inertia", "Inertia"),
            key="cluster_inertia_chart",
            height=280,
            alt="KMeans inertia decreases as candidate cluster counts increase",
        )
    with silhouette_col.container(border=True):
        st.markdown("**Silhouette comparison**")
        st.echarts_chart(
            line_chart_options(assets["metrics"], "k", "silhouette", "Silhouette score"),
            key="cluster_silhouette_chart",
            height=280,
            alt="Sampled silhouette score for each candidate cluster count",
        )

    profile_col, count_col = st.columns([1.35, 1], gap="large")
    with profile_col.container(border=True):
        st.markdown("**Average customer profile**")
        render_segment_profile_cards(assets["profiles"])
    with count_col.container(border=True):
        st.markdown("**Customers by segment**")
        st.echarts_chart(
            horizontal_bar_options(
                assets["profiles"].sort_values("Customers"),
                "Segment",
                "Customers",
                value_name="Customers",
                category_width=110,
            ),
            height=260,
            alt="Customer counts across High-Value, Regular, Occasional, and At-Risk segments",
        )
    st.caption("Recency is days since the last purchase; frequency is distinct invoice count; monetary is sales value.")

    bundle = assets["segmentation"]
    rfm["Cluster"] = bundle["model"].predict(
        bundle["scaler"].transform(np.log1p(rfm[["Recency", "Frequency", "Monetary"]]))
    )
    rfm["Segment"] = rfm["Cluster"].map(bundle["label_map"])
    sample = rfm.sample(min(2000, len(rfm)), random_state=42)
    with st.container(border=True):
        st.subheader("Customer segments by purchase activity")
        st.echarts_chart(
            segment_scatter_options(sample),
            height=440,
            alt="Sample of customers by invoice frequency and spend, colored by their RFM segment",
        )

    st.subheader("Product recommendation similarity")
    catalog = assets["catalog"]
    popular = catalog.nlargest(12, "transaction_count")
    indices = popular.index.to_numpy()
    matrix = assets["matrix"]
    similarity = (matrix[indices] @ matrix[indices].T).toarray()
    names = popular["Description"].astype(str).tolist()
    heatmap = pd.DataFrame(
        [
            {
                "ProductIndex": row,
                "RelatedIndex": col,
                "Product": names[row],
                "Related product": names[col],
                "Similarity": float(similarity[row, col]),
            }
            for row in range(len(names))
            for col in range(len(names))
        ]
    )
    st.echarts_chart(
        similarity_heatmap_options(heatmap, names),
        height=540,
        alt="Cosine similarity between the twelve most purchased product descriptions",
    )
    st.caption("Each cell compares two products by the shoppers who bought them. Higher cosine similarity means more similar purchase patterns. Expand the product key to read the numbered axes.")
    with st.expander("Product key · ranked by purchase count", icon=":material/list:"):
        with st.grid("auto", min_column_width=260, gap="small"):
            for rank, name in enumerate(names, start=1):
                with st.container(border=True):
                    st.markdown(f"**{rank:02d}** · {name}")
else:
    st.caption("Cluster evaluation, cluster profiles, scatter plot, and similarity heatmap appear after the model artifacts are generated.")

