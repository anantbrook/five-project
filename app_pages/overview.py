"""Executive overview of the retail dataset and customer analytics."""

import pandas as pd
import streamlit as st

from app_pages.common import (
    DATA_PATH,
    ensure_model_assets,
    get_overview_analytics,
    get_project_data,
    partial_month_note,
    render_segment_profile_cards,
)
from app_pages.charting import line_chart_options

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

complete_monthly = analytics["monthly"].copy()
latest_month = complete_monthly.iloc[-1]["Month"]
latest_date = summary["date_end"]
latest_month_is_partial = latest_date.day < latest_date.days_in_month
if latest_month_is_partial:
    complete_monthly = complete_monthly.loc[complete_monthly["Month"].ne(latest_month)]
top_market_share = summary["top_country_transactions"] / max(summary["invoices"], 1)
if complete_monthly.empty:
    sales_readout = "No complete calendar month is available yet for a fair month-to-month comparison."
else:
    peak_month = complete_monthly.loc[complete_monthly["Revenue"].idxmax()]
    sales_readout = (
        f"The highest complete month was {pd.Timestamp(peak_month['Month']):%B %Y} "
        f"at £{peak_month['Revenue']:,.0f}."
    )
if latest_month_is_partial:
    sales_readout += f" The final month is partial through {latest_date:%b %d}; compare complete months when judging changes."
else:
    sales_readout += f" The latest month is complete through {latest_date:%b %d}."
with st.container(border=True):
    st.subheader("What the data is saying", icon=":material/auto_awesome:")
    insight_cols = st.columns(3, gap="medium")
    insight_cols[0].markdown(
        f"**Repeat behavior**\n\n{summary['repeat_rate']:.1%} of customers placed more than one invoice. "
        f"Median customer spend is £{summary['median_customer_spend']:,.0f}; the top 10% spend at least "
        f"£{summary['p90_customer_spend']:,.0f}, so typical and high-value customers differ substantially."
    )
    insight_cols[1].markdown(
        f"**Market concentration**\n\n{summary['top_country']} contributed "
        f"{summary['top_country_transactions']:,} invoices ({top_market_share:.1%} of all invoices). "
        f"The next market is much smaller, so these results mainly describe {summary['top_country']} purchasing behavior."
    )
    insight_cols[2].markdown(
        f"**Observed sales pattern**\n\n{sales_readout}"
    )
st.caption(
    f"**Data quality:** {summary['clean_sales_lines']:,} valid positive transaction lines remain from "
    f"{analytics['audit']['rows']:,} source rows ({summary['clean_sales_lines'] / analytics['audit']['rows']:.1%}) "
    "after duplicate, missing-field, cancellation, invalid-date, quantity, and price filters."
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
            line_chart_options(
                trend_data,
                "Month",
                trend_column,
                "Revenue (£)" if trend_metric == "Revenue" else "Invoices",
                smooth=0.28,
                fill=True,
            ),
            key="overview_monthly_trend",
            height=300,
            alt=(
                "Monthly retail sales revenue across the dataset period"
                if trend_metric == "Revenue"
                else "Monthly retail invoice volume across the dataset period"
            ),
        )
        note = partial_month_note(summary["date_end"])
        if note:
            st.caption(note)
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
        segment_order = ["High-Value", "Regular", "Occasional", "At-Risk"]
        segment_mix["_order"] = segment_mix["Segment"].map({name: i for i, name in enumerate(segment_order)})
        segment_mix = segment_mix.sort_values("_order").drop(columns="_order")
        st.echarts_chart(
            {
                "animationDuration": 650,
                "tooltip": {"trigger": "item"},
                "legend": {
                    "bottom": 2,
                    "left": "center",
                    "type": "scroll",
                    "itemWidth": 12,
                    "itemHeight": 8,
                    "itemGap": 8,
                    "textStyle": {"fontSize": 10},
                },
                "dataset": {"source": segment_mix},
                "series": [
                    {
                        "name": "Customers",
                        "type": "pie",
                        "radius": ["48%", "72%"],
                        "center": ["50%", "45%"],
                        "avoidLabelOverlap": True,
                        "label": {"show": False},
                        "labelLine": {"show": False},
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
        render_segment_profile_cards(assets["profiles"])
    else:
        st.caption("Generate the model artifacts once to see customer counts and average RFM values by segment.")

if assets is not None:
    profiles = assets["profiles"].copy()
    largest = profiles.loc[profiles["Customers"].idxmax()]
    high_value = profiles.loc[profiles["Segment"].astype(str).eq("High-Value")].iloc[0]
    total = int(profiles["Customers"].sum())
    st.caption(
        f"**Segment readout:** {largest['Segment']} is the largest group "
        f"({int(largest['Customers']):,}, {largest['Customers'] / total:.1%}). "
        f"High-Value customers average {high_value['Recency']:.0f} days since purchase, "
        f"{high_value['Frequency']:.1f} invoices, and £{high_value['Monetary']:,.0f} spend. "
        "These are descriptive cluster profiles, not fixed rules for individual shoppers."
    )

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

