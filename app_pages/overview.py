"""Executive overview of the retail dataset and customer analytics."""

import streamlit as st

from app_pages.common import (
    DATA_PATH,
    ensure_model_assets,
    get_overview_analytics,
    get_project_data,
)

st.badge("Retail intelligence", icon=":material/insights:", color="green")
st.title("Shopper Spectrum", icon=":material/shopping_bag:")
st.markdown("A sharper view of customer value, purchase patterns, and products shoppers buy together.")

analytics = get_overview_analytics()
summary = analytics["summary"]

metric_columns = st.columns(4, gap="small")
metric_columns[0].metric("Net sales", f"£{summary['revenue'] / 1_000_000:.2f}M", border=True)
metric_columns[1].metric("Customers", f"{summary['customers']:,}", border=True)
metric_columns[2].metric("Invoices", f"{summary['invoices']:,}", border=True)
metric_columns[3].metric("Products", f"{summary['products']:,}", border=True)

st.caption(
    f"{DATA_PATH.name} · {summary['date_start']:%b %d, %Y} – {summary['date_end']:%b %d, %Y} "
    f"· {summary['countries']:,} customer markets · sales use the source dataset's currency units"
)

st.subheader("A view of the business", icon=":material/monitoring:")
trend_col, pulse_col = st.columns([1.55, 1], gap="large")
with trend_col:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.markdown("**Monthly performance**")
                st.caption("Switch between sales value and order volume")
            trend_metric = st.segmented_control(
                "Trend metric",
                ["Revenue", "Invoices"],
                default="Revenue",
                key="overview_trend_metric",
                label_visibility="collapsed",
                required=True,
            )
        trend_column = "Revenue" if trend_metric == "Revenue" else "Transactions"
        trend_data = analytics["monthly"][["Month", trend_column]].copy()
        st.echarts_chart(
            {
                "animationDuration": 550,
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}},
                "grid": {"left": 18, "right": 18, "top": 24, "bottom": 18, "containLabel": True},
                "dataset": {"source": trend_data},
                "xAxis": {
                    "type": "category",
                    "boundaryGap": False,
                    "name": "Month",
                    "nameLocation": "middle",
                    "nameGap": 28,
                    "axisLabel": {"hideOverlap": True},
                },
                "yAxis": {
                    "type": "value",
                    "name": "Revenue (£)" if trend_metric == "Revenue" else "Invoices",
                    "nameLocation": "middle",
                    "nameGap": 48,
                    "scale": True,
                },
                "series": [
                    {
                        "name": trend_metric,
                        "type": "line",
                        "smooth": 0.28,
                        "showSymbol": True,
                        "symbolSize": 7,
                        "lineStyle": {"width": 3},
                        "areaStyle": {"opacity": 0.12},
                        "encode": {"x": "Month", "y": trend_column},
                    }
                ],
            },
            key="overview_monthly_trend",
            height=300,
            alt=(
                "Monthly retail sales revenue across the dataset period"
                if trend_metric == "Revenue"
                else "Monthly retail invoice volume across the dataset period"
            ),
        )
with pulse_col:
    with st.container(border=True, height="stretch"):
        st.markdown("**Shopper pulse**")
        st.metric("Average invoice value", f"£{summary['average_invoice']:,.2f}")
        st.metric("Returning customers", f"{summary['repeat_rate']:.1%}")
        st.caption(
            f"{summary['top_country']} leads with "
            f"{summary['top_country_transactions']:,} invoices."
        )
        st.caption(
            f"Top-selling item: **{summary['top_product']}** "
            f"({summary['top_product_units']:,} units)."
        )

st.subheader("Customer mix and value", icon=":material/groups:")
customer_col, profile_col = st.columns([1, 1.25], gap="large")
clean, _ = get_project_data()
with customer_col.container(border=True):
    st.markdown("**RFM customer segments**")
    st.caption("Share of customers grouped by purchase recency, frequency, and spend")
    assets = ensure_model_assets(clean)
    if assets is not None:
        segment_mix = assets["profiles"][["Segment", "Customers"]].copy()
        segment_mix["Segment"] = segment_mix["Segment"].astype(str)
        st.echarts_chart(
            {
                "animationDuration": 650,
                "tooltip": {"trigger": "item"},
                "legend": {"bottom": 0, "left": "center", "type": "scroll"},
                "dataset": {"source": segment_mix},
                "series": [
                    {
                        "name": "Customers",
                        "type": "pie",
                        "radius": ["48%", "72%"],
                        "center": ["50%", "45%"],
                        "avoidLabelOverlap": True,
                        "label": {"show": True, "formatter": "{d}%"},
                        "labelLine": {"length": 10, "length2": 8},
                        "encode": {
                            "itemName": "Segment",
                            "value": "Customers",
                            "tooltip": ["Segment", "Customers"],
                        },
                    }
                ],
            },
            key="overview_customer_segment_mix",
            height=320,
            alt="Share of customers across the High-Value, Regular, Occasional, and At-Risk RFM segments",
        )
with profile_col.container(border=True):
    st.markdown("**Segment profiles**")
    if assets is not None:
        st.dataframe(
            assets["profiles"],
            hide_index=True,
            column_config={
                "Customers": st.column_config.NumberColumn(format="localized"),
                "Recency": st.column_config.NumberColumn(format="%.1f days"),
                "Frequency": st.column_config.NumberColumn(format="%.1f invoices"),
                "Monetary": st.column_config.NumberColumn(format="£%.2f"),
            },
            alt="Customer counts and average recency, invoice frequency, and spend by RFM segment",
        )
        st.caption("Average profile values are measured across each segment. Recency is in days.")
    else:
        st.caption("Generate the model artifacts once to see customer counts and average RFM values by segment.")

st.subheader("From insight to action", icon=":material/arrow_outward:")
explore_col, segment_col, recommend_col = st.columns(3, gap="medium")
with explore_col.container(border=True, height="stretch"):
    st.markdown("**01 · Explore behavior**")
    st.write("See where orders come from, what sells, and how spend changes over time.")
    st.page_link("app_pages/exploration.py", label="Open retail insights", icon=":material/arrow_forward:", width="stretch")
with segment_col.container(border=True, height="stretch"):
    st.markdown("**02 · Understand customers**")
    st.write("Group shoppers by recency, invoice frequency, and total spend.")
    st.page_link("app_pages/segmentation.py", label="Explore customer segments", icon=":material/arrow_forward:", width="stretch")
with recommend_col.container(border=True, height="stretch"):
    st.markdown("**03 · Discover products**")
    st.write("Find products purchased by customers with similar shopping habits.")
    st.page_link("app_pages/recommendations.py", label="Get product ideas", icon=":material/arrow_forward:", width="stretch")

details = st.expander("Source quality and preparation", icon=":material/verified:", on_change="rerun")
if details.open:
    with details:
        quality_col, cleaning_col = st.columns([1, 1.2], gap="large")
        with quality_col:
            st.dataframe(
                analytics["quality"],
                hide_index=True,
                column_config={"Rows": st.column_config.NumberColumn(format="localized")},
                alt="Counts of duplicate, missing, cancelled, and invalid transaction rows before cleaning",
            )
        with cleaning_col:
            st.markdown("**Preparation applied**")
            st.markdown(
                "- Removed exact duplicate rows and records without a customer or product description.\n"
                "- Excluded cancelled invoices whose number starts with `C`.\n"
                "- Kept positive quantities and unit prices, and valid invoice dates.\n"
                "- Calculated line sales as quantity × unit price."
            )
            st.caption(
                "RFM recency is measured from the final valid invoice date plus one day, "
                "so the analysis is reproducible across machines."
            )

