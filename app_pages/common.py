"""Shared loading and model helpers for the Streamlit pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from shopper_spectrum.core import (
    artifact_bundle_is_current,
    artifact_paths,
    audit_transactions,
    build_rfm,
    preprocess_transactions,
    read_transactions,
    save_artifacts,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "online_retail.csv"
ARTIFACT_DIR = ROOT / "artifacts"


def partial_month_note(date_end: Any) -> str | None:
    """Explain the final trend point when the source ends before month-end."""
    final_date = pd.Timestamp(date_end)
    if final_date.day == final_date.days_in_month:
        return None
    return f"The latest month is partial: source data ends on {final_date:%b %d, %Y}."


def render_segment_profile_cards(profiles: pd.DataFrame) -> None:
    """Show complete segment profiles in a grid that stacks cleanly on phones."""
    badge_colors = {
        "High-Value": "green",
        "Regular": "blue",
        "Occasional": "orange",
        "At-Risk": "red",
    }
    total_customers = max(int(profiles["Customers"].sum()), 1)
    with st.grid("auto", min_column_width=220, gap="small"):
        for _, row in profiles.iterrows():
            segment = str(row["Segment"])
            customers = int(row["Customers"])
            with st.container(border=True, height="stretch"):
                st.badge(segment, icon=":material/groups:", color=badge_colors.get(segment, "gray"))
                st.markdown(f"**{customers:,} customers · {customers / total_customers:.1%}**")
                st.caption(
                    f"Recency {float(row['Recency']):.1f} days · "
                    f"Frequency {float(row['Frequency']):.1f} invoices"
                )
                st.caption(f"Monetary £{float(row['Monetary']):,.2f}")


@st.cache_data(show_spinner="Reading and cleaning the retail transactions...")
def load_project_data(path: str, modified_ns: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cache the cleaned dataset; mtime invalidates the cache after CSV changes."""
    del modified_ns
    raw = read_transactions(path)
    audit = audit_transactions(raw)
    clean = preprocess_transactions(raw)
    return clean, audit


def get_project_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`. Place `online_retail.csv` beside `app.py`.")
        st.stop()
    return load_project_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)


def get_overview_analytics() -> dict[str, Any]:
    """Return cached executive metrics and chart data for the landing page."""
    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`. Place `online_retail.csv` beside `app.py`.")
        st.stop()
    return load_overview_analytics(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def load_overview_analytics(path: str, modified_ns: int) -> dict[str, Any]:
    """Compute a compact dashboard summary once for each source-file version."""
    clean, audit = load_project_data(path, modified_ns)
    rfm, _ = build_rfm(clean)
    revenue = float(clean["Sales"].sum())
    invoices = int(clean["InvoiceNo"].nunique())
    customers = int(clean["CustomerID"].nunique())

    country = (
        clean.groupby("Country", as_index=False, observed=True)
        .agg(Transactions=("InvoiceNo", "nunique"), Revenue=("Sales", "sum"))
        .sort_values(["Transactions", "Revenue"], ascending=False)
        .head(10)
    )
    products = (
        clean.groupby("Description", as_index=False, observed=True)
        .agg(Units=("Quantity", "sum"), Transactions=("InvoiceNo", "nunique"))
        .sort_values("Units", ascending=False)
    )
    monthly = (
        clean.assign(Month=clean["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("Month", as_index=False)
        .agg(Revenue=("Sales", "sum"), Transactions=("InvoiceNo", "nunique"))
    )
    top_country = country.iloc[0]
    top_product = products.iloc[0]
    repeat_customers = int(rfm["Frequency"].gt(1).sum())
    summary = {
        "clean_sales_lines": len(clean),
        "customers": customers,
        "invoices": invoices,
        "products": int(clean["Description"].nunique()),
        "countries": int(clean["Country"].nunique()),
        "revenue": revenue,
        "average_invoice": revenue / invoices if invoices else 0.0,
        "repeat_customers": repeat_customers,
        "repeat_rate": repeat_customers / customers if customers else 0.0,
        "median_customer_spend": float(rfm["Monetary"].median()),
        "p90_customer_spend": float(rfm["Monetary"].quantile(0.90)),
        "median_customer_recency": float(rfm["Recency"].median()),
        "median_customer_frequency": float(rfm["Frequency"].median()),
        "date_start": clean["InvoiceDate"].min(),
        "date_end": clean["InvoiceDate"].max(),
        "top_country": str(top_country["Country"]),
        "top_country_transactions": int(top_country["Transactions"]),
        "top_product": str(top_product["Description"]),
        "top_product_units": int(top_product["Units"]),
    }
    quality = pd.DataFrame(
        [
            ("Rows in source", audit["rows"]),
            ("Exact duplicate rows", audit["duplicate_rows"]),
            ("Missing customer IDs", audit["missing_customer_id"]),
            ("Missing product descriptions", audit["missing_description"]),
            ("Cancelled invoice rows", audit["cancelled_invoice_rows"]),
            ("Nonpositive quantity rows", audit["nonpositive_quantity_rows"]),
            ("Nonpositive price rows", audit["nonpositive_price_rows"]),
        ],
        columns=["Quality check", "Rows"],
    )
    return {"summary": summary, "monthly": monthly, "country": country, "quality": quality, "audit": audit}


def get_exploration_analytics() -> dict[str, Any]:
    """Return cached chart summaries for EDA and the RFM analysis."""
    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`. Place `online_retail.csv` beside `app.py`.")
        st.stop()
    return load_exploration_analytics(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def load_exploration_analytics(path: str, modified_ns: int) -> dict[str, Any]:
    """Cache chart aggregations so normal widget reruns stay lightweight."""
    clean, _ = load_project_data(path, modified_ns)
    country = (
        clean.groupby("Country", as_index=False, observed=True)
        .agg(Transactions=("InvoiceNo", "nunique"), Customers=("CustomerID", "nunique"), Revenue=("Sales", "sum"))
        .sort_values("Transactions", ascending=False)
        .head(12)
        .sort_values("Transactions")
    )
    products = (
        clean.groupby("Description", as_index=False, observed=True)
        .agg(Units=("Quantity", "sum"), Transactions=("InvoiceNo", "nunique"))
        .sort_values("Units", ascending=False)
        .head(15)
        .sort_values("Units")
    )
    monthly = (
        clean.assign(Month=clean["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("Month", as_index=False)
        .agg(Revenue=("Sales", "sum"), Transactions=("InvoiceNo", "nunique"))
    )
    transaction_value = clean.groupby("InvoiceNo", observed=True)["Sales"].sum()
    customer_value = clean.groupby("CustomerID", observed=True)["Sales"].sum()
    rfm, reference_date = build_rfm(clean)
    spend_summary = {
        "invoice_median": float(transaction_value.median()),
        "invoice_p90": float(transaction_value.quantile(0.90)),
        "invoice_mean": float(transaction_value.mean()),
        "customer_median": float(customer_value.median()),
        "customer_p90": float(customer_value.quantile(0.90)),
        "customer_mean": float(customer_value.mean()),
    }
    rfm_summary = {
        feature: {
            "median": float(rfm[feature].median()),
            "p90": float(rfm[feature].quantile(0.90)),
        }
        for feature in ("Recency", "Frequency", "Monetary")
    }
    rfm_histograms = {
        ("Recency", False): _histogram(rfm["Recency"], "Customers", "Recency (days)", log_scale=False),
        ("Frequency", True): _histogram(rfm["Frequency"], "Customers", "Invoice frequency", log_scale=True),
        ("Monetary", True): _histogram(rfm["Monetary"], "Customers", "Customer spend", log_scale=True),
    }
    return {
        "country": country,
        "products": products,
        "monthly": monthly,
        "transaction_hist": _histogram(transaction_value, "Invoices", "log(1 + sales value)", log_scale=True),
        "customer_hist": _histogram(customer_value, "Customers", "log(1 + sales value)", log_scale=True),
        "rfm": rfm,
        "reference_date": reference_date,
        "rfm_histograms": rfm_histograms,
        "spend_summary": spend_summary,
        "rfm_summary": rfm_summary,
    }


def _histogram(values: pd.Series, count_label: str, x_label: str, *, log_scale: bool) -> pd.DataFrame:
    numbers = values.clip(lower=0).to_numpy(dtype="float64")
    if log_scale:
        numbers = np.log1p(numbers)
    counts, edges = np.histogram(numbers, bins=30)
    return pd.DataFrame({count_label: counts, x_label: (edges[:-1] + edges[1:]) / 2})[[x_label, count_label]]


def get_rfm_data() -> tuple[pd.DataFrame, Any]:
    """Load cached customer-level RFM values for the interactive form."""
    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`. Place `online_retail.csv` beside `app.py`.")
        st.stop()
    return load_rfm_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def load_rfm_data(path: str, modified_ns: int) -> tuple[pd.DataFrame, Any]:
    clean, _ = load_project_data(path, modified_ns)
    return build_rfm(clean)


@st.cache_data(show_spinner=False)
def _artifact_status_cached(
    source_path: str,
    source_mtime_ns: int,
    source_size: int,
    artifact_dir: str,
    artifact_marker: tuple[int, ...],
) -> bool:
    """Avoid re-hashing the CSV on every Streamlit rerun."""
    del source_mtime_ns, source_size, artifact_marker
    return artifact_bundle_is_current(source_path, artifact_dir)


@st.cache_resource
def load_model_assets(artifact_dir: str, marker: tuple[int, ...]) -> dict[str, Any]:
    """Load saved model assets once per Streamlit process."""
    del marker
    import joblib
    from scipy import sparse

    paths = artifact_paths(artifact_dir)
    return {
        "segmentation": joblib.load(paths["segmentation"]),
        "catalog": pd.read_csv(paths["catalog"]),
        "matrix": sparse.load_npz(paths["matrix"]).tocsr(),
        "metrics": pd.read_csv(paths["metrics"]),
        "profiles": pd.read_csv(paths["profiles"]),
        "recommendation_metrics": pd.read_csv(paths["recommendation_metrics"]),
        "product_neighbors": pd.read_csv(paths["product_neighbors"]),
        "recommendation_summary": json.loads(paths["manifest"].read_text(encoding="utf-8"))[
            "recommendation_model"
        ],
    }


def ensure_model_assets(clean: pd.DataFrame) -> dict[str, Any] | None:
    """Offer one explicit action to train and persist the models when needed."""
    paths = artifact_paths(ARTIFACT_DIR)
    artifact_marker = tuple(
        path.stat().st_mtime_ns if path.is_file() else -1 for path in paths.values()
    )
    source_stat = DATA_PATH.stat()
    current = _artifact_status_cached(
        str(DATA_PATH),
        source_stat.st_mtime_ns,
        source_stat.st_size,
        str(ARTIFACT_DIR),
        artifact_marker,
    )
    if current:
        return load_model_assets(str(ARTIFACT_DIR), artifact_marker)

    existing_manifest = artifact_paths(ARTIFACT_DIR)["manifest"].exists()
    if existing_manifest:
        st.warning(
            "The dataset or model package versions changed since these artifacts were trained. Rebuild them before making predictions.",
            title="Saved models are out of date",
        )
    else:
        st.info(
            "The saved segmentation and recommendation models are not present yet. "
            "Generate them once from the cleaned dataset to enable predictions.",
            title="Model setup",
        )
    if st.button(
        "Rebuild model artifacts" if existing_manifest else "Generate model artifacts",
        type="primary",
        icon=":material/model_training:",
        key="generate_model_artifacts",
    ):
        with st.spinner("Evaluating five product models and fitting the customer segments..."):
            try:
                save_artifacts(clean, ARTIFACT_DIR, source_path=DATA_PATH)
            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()
        st.success("Models saved. Loading the prediction tools...")
        st.rerun()
    st.caption("You can also run `python train_models.py --ensure` from the project folder after installing requirements.")
    return None


def segment_description(segment: str) -> str:
    descriptions = {
        "High-Value": "Recent customers who buy often and contribute strong revenue. Consider loyalty benefits and early access.",
        "Regular": "Steady customers with consistent activity. Use relevant cross-sells and dependable replenishment offers.",
        "Occasional": "Lower-frequency or lower-spend customers. Introduce popular products and simple incentives to build habits.",
        "At-Risk": "Customers with older purchases and weaker activity. Consider a timely, personalized win-back message.",
    }
    return descriptions.get(segment, "Review the RFM profile and tailor the next campaign to the customer's recent activity.")

