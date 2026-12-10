"""Exploratory analytics and model diagnostics."""

import numpy as np
import pandas as pd
import streamlit as st

from app_pages.charting import (
    histogram_options,
    horizontal_bar_options,
    line_chart_options,
    recommender_metrics_options,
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
        market_leaders = analytics["country"].sort_values("Transactions", ascending=False)
        leader, runner_up = market_leaders.iloc[0], market_leaders.iloc[1]
        invoice_total = int(clean["InvoiceNo"].nunique())
        st.caption(
            f"**Readout:** {leader['Country']} leads with {int(leader['Transactions']):,} invoices "
            f"({leader['Transactions'] / invoice_total:.1%} of all orders), versus "
            f"{int(runner_up['Transactions']):,} in {runner_up['Country']}. The observed order mix is strongly concentrated in the leading market."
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
        product_leaders = analytics["products"].sort_values("Units", ascending=False)
        first, second = product_leaders.iloc[0], product_leaders.iloc[1]
        st.caption(
            f"**Readout:** {first['Description']} is the unit leader ({int(first['Units']):,} units), "
            f"ahead of {second['Description']} ({int(second['Units']):,}). This ranks quantity sold, not revenue or profit."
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
    month_data = analytics["monthly"].copy()
    final_date = clean["InvoiceDate"].max()
    if final_date.day < final_date.days_in_month:
        month_data = month_data.iloc[:-1]
    peak = month_data.loc[month_data["Revenue"].idxmax()]
    low = month_data.loc[month_data["Revenue"].idxmin()]
    st.caption(
        f"**Readout:** among complete months, revenue ranged from £{low['Revenue']:,.0f} "
        f"({pd.Timestamp(low['Month']):%b %Y}) to £{peak['Revenue']:,.0f} "
        f"({pd.Timestamp(peak['Month']):%b %Y}). The final partial month is excluded from this comparison."
    )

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
        spend = analytics["spend_summary"]
        st.caption(
            f"**Readout:** median invoice £{spend['invoice_median']:,.0f}; 90th percentile "
            f"£{spend['invoice_p90']:,.0f}. A small number of large baskets extend the upper tail."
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
        spend = analytics["spend_summary"]
        st.caption(
            f"**Readout:** median customer spend £{spend['customer_median']:,.0f}; 90th percentile "
            f"£{spend['customer_p90']:,.0f}. The mean (£{spend['customer_mean']:,.0f}) exceeds the median, "
            "confirming a right-skewed customer value distribution."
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
        stats = analytics["rfm_summary"][key[0]]
        if key[0] == "Monetary":
            readout = f"Median £{stats['median']:,.0f}; 90th percentile £{stats['p90']:,.0f}."
        elif key[0] == "Recency":
            readout = f"Median {stats['median']:.0f} days; 90th percentile {stats['p90']:.0f} days."
        else:
            readout = f"Median {stats['median']:.0f} invoices; 90th percentile {stats['p90']:.0f}."
        st.caption(f"**Readout:** {readout}")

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
    deployed = assets["metrics"].loc[assets["metrics"]["k"].eq(4)].iloc[0]
    st.caption(
        f"**Model readout:** k={int(best['k'])} has the strongest sampled silhouette ({best['silhouette']:.3f}); "
        f"the app keeps k=4 ({deployed['silhouette']:.3f}) to preserve the four requested personas. "
        "Inertia always falls as clusters are added, so use its bend with silhouette rather than treating its minimum as the answer."
    )
    cluster_comparison = assets["metrics"].rename(
        columns={"k": "Clusters (k)", "inertia": "Inertia", "silhouette": "Sampled silhouette"}
    )
    st.dataframe(
        cluster_comparison.style.format({"Inertia": "{:.0f}", "Sampled silhouette": "{:.3f}"}),
        hide_index=True,
        alt="Inertia and sampled silhouette for every tested KMeans cluster count",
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
    largest_segment = assets["profiles"].loc[assets["profiles"]["Customers"].idxmax()]
    customer_total = int(assets["profiles"]["Customers"].sum())
    st.caption(
        f"**Segment readout:** {largest_segment['Segment']} is the largest group "
        f"({int(largest_segment['Customers']):,} customers, {largest_segment['Customers'] / customer_total:.1%}). "
        "The profile cards show how recency, invoice frequency, and spend separate each group."
    )

    recommendation_metrics = assets["recommendation_metrics"]
    recommendation_summary = assets["recommendation_summary"]
    with st.container(border=True):
        st.subheader("Recommendation model benchmark", icon=":material/leaderboard:")
        st.caption(
            f"Ranked on future purchases after {recommendation_summary['train_cutoff'][:10]} "
            f"from {recommendation_summary['evaluated_customers']:,} customers. "
            f"{recommendation_summary['cold_start_products']:,} products first appear in the holdout "
            "and are excluded from recommendations because they have no training history."
        )
        st.echarts_chart(
            recommender_metrics_options(recommendation_metrics),
            height=355,
            alt="Precision at five, recall at five, and F1 at five for five recommenders on held-out future purchases",
        )
        method_notes = {
            "Jaccard similarity": "Shared shoppers divided by all shoppers who bought either product.",
            "Binary cosine": "Compares item overlap after treating each purchase as present or absent.",
            "Shopper-activity IDF cosine": "Reduces the influence of shoppers with broad product histories.",
            "Weighted cosine (log invoice frequency)": "Keeps repeat-purchase strength with log-scaled weights.",
            "TruncatedSVD item embeddings": "Compares products in a reduced latent shopper-pattern space.",
        }
        with st.grid("auto", min_column_width=245, gap="small"):
            for _, model_row in recommendation_metrics.sort_values(
                "f1_at_5", ascending=False
            ).iterrows():
                with st.container(border=True, height="stretch"):
                    st.markdown(f"**{model_row['model']}**")
                    metric_cols = st.columns(3, gap="small")
                    metric_cols[0].metric("Precision@5", f"{model_row['precision_at_5']:.1%}")
                    metric_cols[1].metric("Recall@5", f"{model_row['recall_at_5']:.1%}")
                    metric_cols[2].metric("F1@5", f"{model_row['f1_at_5']:.1%}")
                    st.caption(f"Catalog coverage {model_row['catalog_coverage']:.1%}")
                    st.caption(method_notes[model_row["model"]])
        st.caption(
            f"Selected for Product Discovery: **{recommendation_summary['selected_model']}**. "
            "The chart reports macro averages per eligible customer."
        )
        winner = recommendation_metrics.sort_values("f1_at_5", ascending=False).iloc[0]
        runners_up = recommendation_metrics.sort_values("f1_at_5", ascending=False).iloc[1]
        st.caption(
            f"**Model readout:** {winner['model']} leads at F1@5 {winner['f1_at_5']:.1%}, "
            f"with Precision@5 {winner['precision_at_5']:.1%}, Recall@5 {winner['recall_at_5']:.1%}, "
            f"and {winner['catalog_coverage']:.1%} catalog coverage. "
            f"{runners_up['model']} follows at F1@5 {runners_up['f1_at_5']:.1%}. "
            "The scores count matches to known future purchases across eligible customers; they are not purchase probabilities."
        )
        with st.expander("Read every recommendation model", icon=":material/list:"):
            ranked_models = recommendation_metrics.sort_values(
                ["f1_at_5", "recall_at_5", "precision_at_5"], ascending=False
            )
            for rank, (_, model_row) in enumerate(ranked_models.iterrows(), start=1):
                st.markdown(
                    f"**{rank}. {model_row['model']}** — {method_notes[model_row['model']]} "
                    f"On the holdout it scored Precision@5 {model_row['precision_at_5']:.1%}, "
                    f"Recall@5 {model_row['recall_at_5']:.1%}, F1@5 {model_row['f1_at_5']:.1%}, "
                    f"with {model_row['catalog_coverage']:.1%} catalog coverage."
                )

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
    frequency_spend_corr = float(rfm[["Frequency", "Monetary"]].corr().loc["Frequency", "Monetary"])
    recency_frequency_corr = float(rfm[["Recency", "Frequency"]].corr().loc["Recency", "Frequency"])
    st.caption(
        f"**Readout:** frequency and spend move together (Pearson r={frequency_spend_corr:.2f}); "
        f"recency and frequency are inversely related (r={recency_frequency_corr:.2f}). "
        "Log axes make lower-activity customers visible alongside the high-value tail."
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
    off_diagonal = similarity.copy()
    np.fill_diagonal(off_diagonal, -1)
    strongest = np.unravel_index(int(np.argmax(off_diagonal)), off_diagonal.shape)
    st.caption(
        f"**Readout:** the strongest pair among these popular products is **{names[strongest[0]]}** and "
        f"**{names[strongest[1]]}** (cosine similarity {similarity[strongest]:.2f}). "
        "Higher values mean more overlap in shopper histories, not that one product causes the other purchase. "
        "Expand the product key to read the numbered axes."
    )
    with st.expander("Product key · ranked by purchase count", icon=":material/list:"):
        with st.grid("auto", min_column_width=260, gap="small"):
            for rank, name in enumerate(names, start=1):
                with st.container(border=True):
                    st.markdown(f"**{rank:02d}** · {name}")
else:
    st.caption("Cluster evaluation, cluster profiles, scatter plot, and similarity heatmap appear after the model artifacts are generated.")

