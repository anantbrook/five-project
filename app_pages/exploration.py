"""Exploratory analytics and model diagnostics."""

import numpy as np
import pandas as pd
import streamlit as st

from app_pages.common import ensure_model_assets, get_exploration_analytics, get_project_data


def line_chart_options(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    y_axis_name: str,
    *,
    smooth: bool = False,
    fill: bool = False,
) -> dict[str, object]:
    """Create a theme-aware, dataframe-backed ECharts line chart."""
    series: dict[str, object] = {
        "type": "line",
        "name": y_axis_name,
        "smooth": smooth,
        "showSymbol": True,
        "symbolSize": 6,
        "lineStyle": {"width": 3},
        "encode": {"x": x_column, "y": y_column},
    }
    if fill:
        series["areaStyle"] = {"opacity": 0.1}
    return {
        "animationDuration": 450,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}},
        "grid": {"left": 18, "right": 18, "top": 24, "bottom": 18, "containLabel": True},
        "dataset": {"source": data[[x_column, y_column]]},
        "xAxis": {
            "type": "category",
            "boundaryGap": False,
            "name": x_column,
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLabel": {"hideOverlap": True},
        },
        "yAxis": {"type": "value", "name": y_axis_name, "scale": True},
        "series": [series],
    }


st.title("Explore purchase behavior", icon=":material/query_stats:")
st.markdown("Move from market-level activity to customer value and product relationships.")

clean, _ = get_project_data()
analytics = get_exploration_analytics()

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.markdown("**Transactions by country**")
        st.caption("Top markets ranked by distinct invoice count")
        st.bar_chart(analytics["country"], x="Country", y="Transactions", horizontal=True, height=330, alt="Top twelve countries by unique invoice count")
with right:
    with st.container(border=True):
        st.markdown("**Top-selling products**")
        st.caption("The most purchased items by total units")
        st.bar_chart(analytics["products"], x="Description", y="Units", horizontal=True, height=330, alt="Fifteen product descriptions with the most units sold")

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

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.subheader("Spend per invoice")
        st.caption("Log scale keeps high-value orders from hiding the rest")
        st.bar_chart(analytics["transaction_hist"], x="log(1 + sales value)", y="Invoices", alt="Distribution of invoice values on a log one plus scale")
with right:
    with st.container(border=True):
        st.subheader("Spend per customer")
        st.caption("Customer lifetime sales, shown on a log scale")
        st.bar_chart(analytics["customer_hist"], x="log(1 + sales value)", y="Customers", alt="Distribution of customer lifetime spend on a log one plus scale")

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
        st.bar_chart(hist, x=hist.columns[0], y="Customers", alt=f"Distribution of customer {title.lower()}")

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
        st.dataframe(
            assets["profiles"],
            hide_index=True,
            column_config={
                "Recency": st.column_config.NumberColumn(format="%.1f"),
                "Frequency": st.column_config.NumberColumn(format="%.1f"),
                "Monetary": st.column_config.NumberColumn(format="£%.2f"),
            },
            alt="Mean RFM values and customer counts by interpreted segment",
        )
    with count_col.container(border=True):
        st.markdown("**Customers by segment**")
        st.bar_chart(
            assets["profiles"],
            x="Segment",
            y="Customers",
            color="#176B5C",
            horizontal=True,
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
        st.scatter_chart(sample, x="Frequency", y="Monetary", color="Segment", alt="Sample of customers by invoice frequency and monetary value, colored by their RFM segment")

    st.subheader("Product recommendation similarity")
    catalog = assets["catalog"]
    popular = catalog.nlargest(12, "transaction_count")
    indices = popular.index.to_numpy()
    matrix = assets["matrix"]
    similarity = (matrix[indices] @ matrix[indices].T).toarray()
    heatmap = pd.DataFrame(similarity, index=popular["Description"], columns=popular["Description"])
    st.dataframe(
        heatmap.style.background_gradient(cmap="Blues", vmin=0, vmax=1).format("{:.2f}"),
        alt="Cosine similarity between the twelve most purchased product descriptions",
    )
    st.caption("Each matrix row represents one product and each column one customer. Similarity compares customer purchase patterns.")
else:
    st.caption("Cluster evaluation, cluster profiles, scatter plot, and similarity heatmap appear after the model artifacts are generated.")

