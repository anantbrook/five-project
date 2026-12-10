"""Shopper Spectrum Streamlit entry point."""

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_icon=":material/shopping_bag:",
    layout="wide",
)

pages = [
    st.Page(ROOT / "app_pages/overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
    st.Page(ROOT / "app_pages/exploration.py", title="Explore behavior", icon=":material/query_stats:"),
    st.Page(ROOT / "app_pages/segmentation.py", title="Customer segments", icon=":material/groups:"),
    st.Page(ROOT / "app_pages/recommendations.py", title="Product discovery", icon=":material/recommend:"),
]

page = st.navigation(pages, position="sidebar")
with st.sidebar:
    st.markdown("### :material/shopping_bag: Shopper Spectrum")
    st.caption("Retail intelligence from transaction history")
    st.badge("RFM segmentation", icon=":material/groups:", color="green")
    st.badge("Product discovery", icon=":material/recommend:", color="orange")

page.run()

