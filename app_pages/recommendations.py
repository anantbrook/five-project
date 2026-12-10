"""Item-based collaborative filtering product recommendations."""

import pandas as pd
import streamlit as st

from app_pages.common import ensure_model_assets, get_project_data
from shopper_spectrum.core import recommend_products

st.title("Product discovery", icon=":material/recommend:")
st.markdown("Find products that appear in the purchase histories of similar shoppers.")

clean, _ = get_project_data()
assets = ensure_model_assets(clean)
if assets is None:
    st.stop()

summary = assets["recommendation_summary"]
selected_metrics = assets["recommendation_metrics"].loc[
    assets["recommendation_metrics"]["model_key"].eq(summary["selected_model_key"])
].iloc[0]
st.badge(f"Selected model · {summary['selected_model']}", icon=":material/verified:", color="green")
metric_columns = st.columns(3, gap="medium")
for column, label, key in zip(
    metric_columns,
    ("Precision@5", "Recall@5", "F1@5"),
    ("precision_at_5", "recall_at_5", "f1_at_5"),
):
    with column:
        st.metric(label, f"{float(selected_metrics[key]):.1%}", border=True)
st.caption(
    f"Chosen on a {summary['holdout_days']}-day future-purchase holdout from "
    f"{summary['evaluated_customers']:,} customers. Scores are macro averages; "
    "they describe historical offline ranking quality, not the chance of a sale."
)

with st.form("product_recommendation", border=True):
    query = st.text_input(
        "Product name",
        placeholder="For example: WHITE HANGING HEART T-LIGHT HOLDER",
        help="Enter a product description. Matching ignores letter case.",
    )
    submitted = st.form_submit_button("Get recommendations", type="primary", icon=":material/recommend:")

if submitted:
    selected, recommendations, suggestions = recommend_products(
        query,
        assets["catalog"],
        assets["matrix"],
        limit=5,
        neighbors=assets["product_neighbors"],
    )
    if selected is None:
        st.warning("I couldn't find that product description.", title="No matching product")
        if suggestions:
            st.markdown("**Closest catalog names**")
            for suggestion in suggestions:
                st.markdown(f"- {suggestion}")
    else:
        st.subheader("Products shoppers also buy", icon=":material/auto_awesome:")
        st.caption(f"Related to **{selected}** · ranked by {summary['selected_model']}")
        if recommendations.empty:
            st.info("No other products share purchase history with this item.")
        else:
            with st.grid("auto", min_column_width=220, gap="medium"):
                for rank, (_, row) in enumerate(recommendations.iterrows(), start=1):
                    with st.container(border=True, height="stretch"):
                        st.caption(f"MATCH {rank:02d}")
                        st.markdown(f"**{row['Description']}**")
                        if row.get("ranking_basis") == "popularity_fallback" or pd.isna(
                            row["similarity_score"]
                        ):
                            st.metric("Ranking basis", "Popular fallback")
                        else:
                            st.metric("Model similarity", f"{row['similarity_score']:.2f}")
                        st.caption(
                            f"Seen in {int(row['transaction_count']):,} invoices · "
                            f"{int(row['units_sold']):,} units sold"
                        )
            st.caption(
                "Similarity is a ranking score, not the probability that a customer will buy the item. "
                "When two products have no positive model score, the catalog's popular items fill the list."
            )

st.subheader("Popular products to try", icon=":material/trending_up:")
popular = assets["catalog"].nlargest(8, "transaction_count")[
    ["Description", "transaction_count", "units_sold"]
].reset_index(drop=True)
with st.grid("auto", min_column_width=250, gap="small"):
    for rank, (_, row) in enumerate(popular.iterrows(), start=1):
        with st.container(border=True, height="stretch"):
            st.caption(f"POPULAR ITEM {rank:02d}")
            st.markdown(f"**{row['Description']}**")
            st.caption(
                f"{int(row['transaction_count']):,} invoices · "
                f"{int(row['units_sold']):,} units sold"
            )
st.caption("Recommendations are associations in this dataset. They are a discovery aid, not a forecast of product quality or future demand.")

