"""Item-based collaborative filtering product recommendations."""

import streamlit as st

from app_pages.common import ensure_model_assets, get_project_data
from shopper_spectrum.core import recommend_products

st.title("Product discovery", icon=":material/recommend:")
st.markdown("Find products that appear in the purchase histories of similar shoppers.")
st.caption("Item-based collaborative filtering · cosine similarity · up to five matches")

clean, _ = get_project_data()
assets = ensure_model_assets(clean)
if assets is None:
    st.stop()

with st.form("product_recommendation", border=True):
    query = st.text_input(
        "Product name",
        placeholder="For example: WHITE HANGING HEART T-LIGHT HOLDER",
        help="Enter a product description. Matching ignores letter case.",
    )
    submitted = st.form_submit_button("Get recommendations", type="primary", icon=":material/recommend:")

if submitted:
    selected, recommendations, suggestions = recommend_products(
        query, assets["catalog"], assets["matrix"], limit=5
    )
    if selected is None:
        st.warning("I couldn't find that product description.", title="No matching product")
        if suggestions:
            st.markdown("**Closest catalog names**")
            for suggestion in suggestions:
                st.markdown(f"- {suggestion}")
    else:
        st.subheader("Products shoppers also buy", icon=":material/auto_awesome:")
        st.caption(f"Related to **{selected}** · ranked by shared customer purchase patterns")
        if recommendations.empty:
            st.info("No other products share purchase history with this item.")
        else:
            with st.grid("auto", min_column_width=220, gap="medium"):
                for rank, (_, row) in enumerate(recommendations.iterrows(), start=1):
                    with st.container(border=True, height="stretch"):
                        st.caption(f"MATCH {rank:02d}")
                        st.markdown(f"**{row['Description']}**")
                        st.metric("Purchase-pattern similarity", f"{row['cosine_similarity']:.2f}")
                        st.caption(
                            f"Seen in {int(row['transaction_count']):,} invoices · "
                            f"{int(row['units_sold']):,} units sold"
                        )
            st.caption("Similarity is a ranking score, not the probability that a customer will buy the item.")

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

