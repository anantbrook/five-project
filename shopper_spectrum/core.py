"""Data preparation, RFM modeling, and item-based recommendations."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

RFM_FEATURES = ["Recency", "Frequency", "Monetary"]
SEGMENT_NAMES = ["High-Value", "Regular", "Occasional", "At-Risk"]
ARTIFACT_SCHEMA_VERSION = 2


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file incrementally without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def read_transactions(path: str | Path) -> pd.DataFrame:
    """Read the source CSV with stable identifiers and compact numeric columns."""
    path = Path(path)
    required = {
        "InvoiceNo": "string",
        "StockCode": "string",
        "Description": "string",
        "Quantity": "float32",
        "InvoiceDate": "string",
        "UnitPrice": "float32",
        "CustomerID": "string",
        "Country": "string",
    }
    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=required,
        usecols=list(required),
        low_memory=False,
    )
    missing_columns = sorted(set(required) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")
    return frame


def audit_transactions(raw: pd.DataFrame) -> dict[str, Any]:
    """Summarize quality issues and dataset scope before cleaning."""
    dates = pd.to_datetime(raw["InvoiceDate"], errors="coerce")
    invoice = raw["InvoiceNo"].fillna("").astype("string").str.strip().str.upper()
    quantity = pd.to_numeric(raw["Quantity"], errors="coerce")
    price = pd.to_numeric(raw["UnitPrice"], errors="coerce")
    description = raw["Description"].astype("string").str.strip()
    return {
        "rows": int(len(raw)),
        "columns": int(len(raw.columns)),
        "duplicate_rows": int(raw.duplicated().sum()),
        "missing_customer_id": int(raw["CustomerID"].isna().sum()),
        "missing_description": int((description.isna() | description.eq("")).sum()),
        "cancelled_invoice_rows": int(invoice.str.startswith("C").sum()),
        "nonpositive_quantity_rows": int((quantity <= 0).sum()),
        "nonpositive_price_rows": int((price <= 0).sum()),
        "invalid_invoice_date_rows": int(dates.isna().sum()),
        "customers": int(raw["CustomerID"].nunique(dropna=True)),
        "products": int(description.nunique(dropna=True)),
        "countries": int(raw["Country"].nunique(dropna=True)),
        "invoices": int(raw["InvoiceNo"].nunique(dropna=True)),
        "date_start": dates.min().isoformat() if dates.notna().any() else None,
        "date_end": dates.max().isoformat() if dates.notna().any() else None,
        "missing_by_column": {
            str(column): int(count) for column, count in raw.isna().sum().items()
        },
    }


def preprocess_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, cancellations, incomplete customers, and invalid sales."""
    clean = raw.drop_duplicates()
    clean["InvoiceNo"] = clean["InvoiceNo"].astype("string").str.strip()
    clean["CustomerID"] = clean["CustomerID"].astype("string").str.strip()
    clean["Description"] = clean["Description"].astype("string").str.strip()
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"], errors="coerce")
    clean["Quantity"] = pd.to_numeric(clean["Quantity"], errors="coerce")
    clean["UnitPrice"] = pd.to_numeric(clean["UnitPrice"], errors="coerce")

    keep = (
        clean["CustomerID"].notna()
        & clean["CustomerID"].ne("")
        & clean["Description"].notna()
        & clean["Description"].ne("")
        & clean["InvoiceDate"].notna()
        & ~clean["InvoiceNo"].str.upper().str.startswith("C", na=False)
        & clean["Quantity"].gt(0)
        & clean["UnitPrice"].gt(0)
    )
    clean = clean.loc[keep].copy()
    clean["Sales"] = clean["Quantity"].astype("float64") * clean["UnitPrice"].astype("float64")
    # Categorical keys substantially reduce memory use for the repeated retail labels.
    for column in ("InvoiceNo", "CustomerID", "Description", "Country"):
        clean[column] = clean[column].astype("category")
    return clean.reset_index(drop=True)


def build_rfm(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Aggregate customer recency (days), invoice frequency, and net spend."""
    if clean.empty:
        raise ValueError("No transactions remain after preprocessing.")
    reference_date = clean["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = (
        clean.groupby("CustomerID", observed=True)
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Sales", "sum"),
        )
        .reset_index()
    )
    rfm["Recency"] = (reference_date - rfm["LastPurchase"].dt.normalize()).dt.days
    rfm = rfm[["CustomerID", *RFM_FEATURES]].sort_values("CustomerID").reset_index(drop=True)
    return rfm, reference_date


def _segment_label_map(profiles: pd.DataFrame) -> dict[int, str]:
    """Map arbitrary KMeans cluster IDs to readable RFM personas."""
    z = (profiles[RFM_FEATURES] - profiles[RFM_FEATURES].mean()) / profiles[RFM_FEATURES].std(ddof=0).replace(0, 1)
    high_value_score = -z["Recency"] + z["Frequency"] + z["Monetary"]
    high_value = int(high_value_score.idxmax())
    remaining = [int(cluster) for cluster in profiles.index if int(cluster) != high_value]
    at_risk_score = z.loc[remaining, "Recency"] - z.loc[remaining, "Frequency"] - z.loc[remaining, "Monetary"]
    at_risk = int(at_risk_score.idxmax())
    middle = [cluster for cluster in remaining if cluster != at_risk]
    activity = z.loc[middle, "Frequency"] + z.loc[middle, "Monetary"] - z.loc[middle, "Recency"]
    regular = int(activity.idxmax())
    occasional = next(cluster for cluster in middle if cluster != regular)
    return {
        high_value: "High-Value",
        regular: "Regular",
        occasional: "Occasional",
        at_risk: "At-Risk",
    }


def fit_segmentation(
    rfm: pd.DataFrame,
    reference_date: pd.Timestamp,
    max_k: int = 8,
    silhouette_sample_size: int = 1500,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit a four-persona KMeans model and compare candidate cluster counts."""
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError("Install project dependencies with `pip install -r requirements.txt`.") from exc

    if len(rfm) < 4:
        raise ValueError("At least four customers are needed to fit the four RFM segments.")

    transformed = np.log1p(rfm[RFM_FEATURES].astype("float64"))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(transformed)
    upper_k = min(max_k, len(rfm) - 1)
    candidate_models: dict[int, Any] = {}
    evaluations: list[dict[str, float | int]] = []
    sample_size = min(silhouette_sample_size, len(rfm))

    for k in range(2, upper_k + 1):
        candidate = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
            max_iter=300,
            algorithm="lloyd",
        )
        candidate_labels = candidate.fit_predict(scaled)
        candidate_models[k] = candidate
        score = silhouette_score(
            scaled,
            candidate_labels,
            sample_size=sample_size,
            random_state=42,
        )
        evaluations.append(
            {"k": k, "inertia": float(candidate.inertia_), "silhouette": float(score)}
        )

    # Four clusters retain the four business personas named in the project brief.
    chosen_k = 4 if 4 in candidate_models else max(candidate_models)
    model = candidate_models[chosen_k]
    assignments = rfm.copy()
    assignments["Cluster"] = model.labels_.astype(int)
    cluster_profiles = assignments.groupby("Cluster")[RFM_FEATURES].mean()
    label_map = _segment_label_map(cluster_profiles)
    assignments["Segment"] = assignments["Cluster"].map(label_map)
    profiles = (
        assignments.groupby("Segment", as_index=False, observed=True)
        .agg(
            Customers=("CustomerID", "nunique"),
            Recency=("Recency", "mean"),
            Frequency=("Frequency", "mean"),
            Monetary=("Monetary", "mean"),
        )
    )
    profiles["Segment"] = pd.Categorical(profiles["Segment"], categories=SEGMENT_NAMES, ordered=True)
    profiles = profiles.sort_values("Segment").reset_index(drop=True)
    bundle: dict[str, Any] = {
        "scaler": scaler,
        "model": model,
        "label_map": label_map,
        "features": RFM_FEATURES,
        "n_clusters": chosen_k,
        "reference_date": reference_date,
    }
    return bundle, assignments, pd.DataFrame(evaluations), profiles


def predict_segment(bundle: dict[str, Any], recency: int, frequency: int, monetary: float) -> str:
    """Predict the persona for one customer using the saved scaler and model."""
    values = pd.DataFrame(
        [[recency, frequency, monetary]],
        columns=bundle["features"],
        dtype="float64",
    )
    if (values.to_numpy() < 0).any():
        raise ValueError("Recency, frequency, and monetary values must be nonnegative.")
    scaled = bundle["scaler"].transform(np.log1p(values))
    cluster = int(bundle["model"].predict(scaled)[0])
    return str(bundle["label_map"][cluster])


def build_recommendation_matrix(clean: pd.DataFrame) -> tuple[pd.DataFrame, sparse.csr_matrix]:
    """Build the normalized sparse item-by-customer matrix used by the recommenders."""
    from .recommenders import build_purchase_matrix

    catalog, matrix, _ = build_purchase_matrix(clean)
    return catalog, matrix


def recommend_products(
    query: str,
    catalog: pd.DataFrame,
    item_customer_matrix: sparse.csr_matrix,
    limit: int = 5,
    neighbors: pd.DataFrame | None = None,
) -> tuple[str | None, pd.DataFrame, list[str]]:
    """Return saved model neighbors or legacy cosine neighbors with tolerant lookup."""
    from difflib import get_close_matches

    query = " ".join(query.split())
    if not query:
        return None, pd.DataFrame(), []
    names = catalog["Description"].astype(str).tolist()
    exact = {name.casefold(): index for index, name in enumerate(names)}
    index = exact.get(query.casefold())
    suggestions: list[str] = []
    if index is None:
        matches = catalog.loc[
            catalog["Description"].str.casefold().str.contains(query.casefold(), regex=False, na=False)
        ].sort_values("transaction_count", ascending=False)
        if matches.empty:
            suggestions = get_close_matches(query, names, n=5, cutoff=0.35)
            return None, pd.DataFrame(), suggestions
        index = int(matches.index[0])

    selected_name = names[index]
    if neighbors is not None:
        matching = neighbors.loc[
            neighbors["query_description"].astype(str).eq(selected_name)
        ].sort_values("rank", kind="stable").head(limit)
        if matching.empty:
            return selected_name, pd.DataFrame(), suggestions
        products = catalog.copy()
        products["Description"] = products["Description"].astype(str)
        results = matching.merge(
            products,
            left_on="recommended_description",
            right_on="Description",
            how="left",
            sort=False,
        )
        results = results.dropna(subset=["Description"]).sort_values("rank", kind="stable")
        results = results[
            [
                "Description",
                "similarity_score",
                "ranking_basis",
                "transaction_count",
                "units_sold",
                "revenue",
            ]
        ]
        return selected_name, results.reset_index(drop=True), suggestions

    scores = (item_customer_matrix.getrow(index) @ item_customer_matrix.transpose()).toarray().ravel()
    scores[index] = -1.0
    take = np.argsort(scores)[::-1]
    take = [int(i) for i in take if scores[i] > 0][:limit]
    results = catalog.iloc[take][["Description", "transaction_count", "units_sold", "revenue"]].copy()
    results.insert(1, "similarity_score", scores[take])
    results.insert(2, "ranking_basis", "model_similarity")
    return selected_name, results.reset_index(drop=True), suggestions


def artifact_paths(artifact_dir: str | Path) -> dict[str, Path]:
    folder = Path(artifact_dir)
    return {
        "segmentation": folder / "segmentation_model.joblib",
        "catalog": folder / "product_catalog.csv",
        "matrix": folder / "item_customer_matrix.npz",
        "metrics": folder / "cluster_metrics.csv",
        "profiles": folder / "cluster_profiles.csv",
        "recommendation_metrics": folder / "recommendation_metrics.csv",
        "product_neighbors": folder / "product_neighbors.csv",
        "manifest": folder / "manifest.json",
    }


def artifact_bundle_is_current(source_path: str | Path, artifact_dir: str | Path) -> bool:
    """Return whether a complete artifact bundle matches the CSV and model runtime."""
    paths = artifact_paths(artifact_dir)
    if not all(path.is_file() for path in paths.values()):
        return False
    source = Path(source_path)
    if not source.is_file():
        return False
    try:
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        versions = manifest.get("versions", {})
        import sklearn
        from .recommenders import RECOMMENDER_VERSION

        return (
            manifest.get("artifact_schema_version") == ARTIFACT_SCHEMA_VERSION
            and manifest.get("recommender_version") == RECOMMENDER_VERSION
            and manifest.get("source_sha256") == sha256_file(source)
            and versions.get("python") == platform.python_version()
            and versions.get("numpy") == np.__version__
            and versions.get("pandas") == pd.__version__
            and versions.get("scikit_learn") == sklearn.__version__
        )
    except (OSError, ValueError, ImportError, json.JSONDecodeError):
        return False


def save_artifacts(
    clean: pd.DataFrame,
    artifact_dir: str | Path,
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train and save reusable model and recommender assets."""
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("Install project dependencies with `pip install -r requirements.txt`.") from exc

    source = Path(source_path) if source_path is not None else None
    source_digest = sha256_file(source) if source is not None else None
    source_size = source.stat().st_size if source is not None else None
    rfm, reference_date = build_rfm(clean)
    bundle, assignments, metrics, profiles = fit_segmentation(rfm, reference_date)
    catalog, matrix = build_recommendation_matrix(clean)
    from .recommenders import RECOMMENDER_VERSION, benchmark_recommenders

    recommendation_metrics, product_neighbors, recommendation_summary = benchmark_recommenders(
        clean, catalog, matrix
    )
    paths = artifact_paths(artifact_dir)
    paths["segmentation"].parent.mkdir(parents=True, exist_ok=True)
    # A missing manifest marks an incomplete write; the app only loads a complete set.
    paths["manifest"].unlink(missing_ok=True)
    joblib.dump(bundle, paths["segmentation"])
    catalog.to_csv(paths["catalog"], index=False, encoding="utf-8")
    sparse.save_npz(paths["matrix"], matrix)
    metrics.to_csv(paths["metrics"], index=False)
    profiles.to_csv(paths["profiles"], index=False)
    recommendation_metrics.to_csv(paths["recommendation_metrics"], index=False)
    product_neighbors.to_csv(paths["product_neighbors"], index=False, float_format="%.8f")
    import sklearn

    manifest = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "recommender_version": RECOMMENDER_VERSION,
        "clean_transaction_rows": int(len(clean)),
        "customers": int(rfm["CustomerID"].nunique()),
        "products": int(len(catalog)),
        "reference_date": reference_date.isoformat(),
        "n_clusters": int(bundle["n_clusters"]),
        "segment_labels": list(SEGMENT_NAMES),
        "recommendation_model": recommendation_summary,
        "source_name": source.name if source is not None else None,
        "source_size_bytes": source_size,
        "source_sha256": source_digest,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "metrics": metrics,
        "profiles": profiles,
        "recommendation_metrics": recommendation_metrics,
        "product_neighbors": product_neighbors,
        "recommendation_summary": recommendation_summary,
        "manifest": manifest,
        "paths": paths,
    }

