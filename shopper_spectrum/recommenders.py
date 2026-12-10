"""Temporal evaluation and item-based recommendation models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

MODEL_NAMES = {
    "weighted_cosine": "Weighted cosine (log invoice frequency)",
    "binary_cosine": "Binary cosine",
    "jaccard": "Jaccard similarity",
    "shopper_idf_cosine": "Shopper-activity IDF cosine",
    "svd_cosine": "TruncatedSVD item embeddings",
}
TOP_K = 5
RECOMMENDER_VERSION = 2


def build_purchase_matrix(clean: pd.DataFrame) -> tuple[pd.DataFrame, sparse.csr_matrix, list[str]]:
    """Return a description-sorted catalog and normalized log-frequency matrix."""
    catalog = (
        clean.groupby("Description", as_index=False, observed=True)
        .agg(
            transaction_count=("InvoiceNo", "nunique"),
            units_sold=("Quantity", "sum"),
            revenue=("Sales", "sum"),
        )
        .sort_values("Description", kind="stable")
        .reset_index(drop=True)
    )
    descriptions = clean["Description"].astype(str)
    customer_values = clean["CustomerID"].astype(str)
    customers = sorted(customer_values.unique().tolist())
    customer_index = pd.Series(np.arange(len(customers), dtype="int32"), index=customers)
    product_index = pd.Series(
        np.arange(len(catalog), dtype="int32"), index=catalog["Description"].astype(str)
    )
    pairs = (
        pd.DataFrame(
            {
                "Description": descriptions.to_numpy(),
                "CustomerID": customer_values.to_numpy(),
                "InvoiceNo": clean["InvoiceNo"].astype(str).to_numpy(),
            }
        )
        .groupby(["Description", "CustomerID"], as_index=False, sort=False)
        .agg(purchase_count=("InvoiceNo", "nunique"))
    )
    rows = pairs["Description"].map(product_index).to_numpy(dtype="int32")
    cols = pairs["CustomerID"].map(customer_index).to_numpy(dtype="int32")
    values = np.log1p(pairs["purchase_count"].to_numpy(dtype="float32"))
    matrix = sparse.csr_matrix(
        (values, (rows, cols)), shape=(len(catalog), len(customers)), dtype="float32"
    )
    matrix = _row_normalize(matrix)
    return catalog, matrix, customers


def _row_normalize(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
    inverse = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    return sparse.diags(inverse.astype("float32")).dot(matrix).tocsr()


def fit_similarity_model(model_key: str, item_customer: sparse.csr_matrix) -> dict[str, Any]:
    """Fit one item-item model from a row-normalized log-frequency matrix."""
    if model_key == "weighted_cosine":
        return {"kind": "sparse", "similarity": (item_customer @ item_customer.T).tocsr()}

    binary = item_customer.copy().tocsr()
    binary.data = np.ones_like(binary.data, dtype="float32")

    if model_key == "binary_cosine":
        binary = _row_normalize(binary)
        similarity = (binary @ binary.T).tocsr()
        return {"kind": "sparse", "similarity": similarity}

    if model_key == "jaccard":
        overlap = (binary @ binary.T).tocoo()
        degree = np.asarray(binary.getnnz(axis=1)).ravel()
        union = degree[overlap.row] + degree[overlap.col] - overlap.data
        values = np.divide(
            overlap.data,
            union,
            out=np.zeros_like(overlap.data, dtype="float32"),
            where=union > 0,
        )
        similarity = sparse.csr_matrix(
            (values, (overlap.row, overlap.col)), shape=overlap.shape, dtype="float32"
        )
        return {"kind": "sparse", "similarity": similarity}

    if model_key == "shopper_idf_cosine":
        # Shoppers who buy very broadly carry less weight in the item relationship.
        breadth = np.maximum(np.asarray(binary.getnnz(axis=0)).ravel(), 1)
        inverse_breadth = np.log1p(item_customer.shape[0] / breadth).astype("float32")
        weighted = _row_normalize(item_customer.multiply(inverse_breadth).tocsr())
        return {"kind": "sparse", "similarity": (weighted @ weighted.T).tocsr()}

    if model_key == "svd_cosine":
        from sklearn.decomposition import TruncatedSVD

        components = max(1, min(64, item_customer.shape[0] - 1, item_customer.shape[1] - 1))
        svd = TruncatedSVD(n_components=components, n_iter=7, random_state=42)
        embeddings = svd.fit_transform(item_customer).astype("float32", copy=False)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = np.divide(
            embeddings,
            norms,
            out=np.zeros_like(embeddings),
            where=norms > 0,
        )
        return {"kind": "embedding", "embeddings": embeddings}

    raise ValueError(f"Unknown recommendation model: {model_key}")


def _score_seeds(model: dict[str, Any], seed_indices: list[int]) -> np.ndarray:
    if not seed_indices:
        raise ValueError("At least one known product is required to make recommendations.")
    if model["kind"] == "sparse":
        values = model["similarity"][seed_indices].mean(axis=0)
        return np.asarray(values).ravel()
    embeddings = model["embeddings"]
    query = embeddings[seed_indices].mean(axis=0)
    return query @ embeddings.T


def _rank_products(
    scores: np.ndarray,
    excluded: set[int],
    popularity: np.ndarray,
    popularity_order: np.ndarray,
    limit: int = TOP_K,
) -> list[int]:
    """Rank positive model scores; use the same popularity fallback for every model."""
    available = np.ones(len(scores), dtype=bool)
    if excluded:
        available[np.fromiter(excluded, dtype=np.int32)] = False
    candidates = np.flatnonzero(available & (scores > 1e-12))
    take = min(limit, len(candidates))
    chosen: list[int] = []
    if take:
        candidate_scores = scores[candidates]
        threshold = np.partition(candidate_scores, -take)[-take]
        above = candidates[candidate_scores > threshold]
        tied = candidates[candidate_scores == threshold]
        needed = take - len(above)
        if needed and len(tied) > needed:
            tied = tied[np.lexsort((tied, -popularity[tied]))[:needed]]
        chosen = np.concatenate((above, tied[:needed] if needed else np.array([], dtype=int))).tolist()
        chosen.sort(key=lambda index: (-float(scores[index]), -int(popularity[index]), index))

    if len(chosen) < limit:
        chosen_set = set(chosen)
        for index in popularity_order:
            value = int(index)
            if available[value] and value not in chosen_set:
                chosen.append(value)
                chosen_set.add(value)
                if len(chosen) == limit:
                    break
    return chosen[:limit]


def _sets_by_customer(frame: pd.DataFrame, column: str) -> dict[str, set[str]]:
    return frame.groupby("_customer", sort=False)[column].agg(lambda values: set(values)).to_dict()


def _prepare_temporal_holdout(
    clean: pd.DataFrame, holdout_days: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    latest = pd.Timestamp(clean["InvoiceDate"].max())
    cutoff = latest - pd.Timedelta(days=holdout_days)
    train = clean.loc[clean["InvoiceDate"] < cutoff].copy()
    future = clean.loc[clean["InvoiceDate"] >= cutoff].copy()
    if train.empty or future.empty:
        raise ValueError(
            f"A {holdout_days}-day temporal evaluation needs transactions before and after the cutoff."
        )
    return train, future, cutoff


def benchmark_recommenders(
    clean: pd.DataFrame,
    full_catalog: pd.DataFrame,
    full_item_customer: sparse.csr_matrix,
    *,
    holdout_days: int = 60,
    neighbors_per_product: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare five item recommenders on future purchases, then refit the winner."""
    if clean["Description"].nunique() < 2 or clean["CustomerID"].nunique() < 2:
        raise ValueError("Recommendation benchmarking needs at least two products and two customers.")

    train, future, cutoff = _prepare_temporal_holdout(clean, holdout_days)
    train_catalog, train_matrix, train_customers = build_purchase_matrix(train)
    if len(train_catalog) < 2 or len(train_customers) < 2:
        raise ValueError("The training period needs at least two products and two customers.")

    train_names = train_catalog["Description"].astype(str).tolist()
    train_index = {name: index for index, name in enumerate(train_names)}
    popularity = train_catalog["transaction_count"].to_numpy(dtype="int64")
    train_popularity_order = np.lexsort((np.arange(len(popularity)), -popularity))
    customer_index = {customer: index for index, customer in enumerate(train_customers)}

    train_rows = train[["CustomerID", "InvoiceNo", "InvoiceDate", "Description"]].copy()
    train_rows["_customer"] = train_rows["CustomerID"].astype(str)
    train_rows["_product"] = train_rows["Description"].astype(str)
    future_rows = future[["CustomerID", "Description"]].copy()
    future_rows["_customer"] = future_rows["CustomerID"].astype(str)
    future_rows["_product"] = future_rows["Description"].astype(str)

    latest_by_customer = train_rows.groupby("_customer", sort=False)["InvoiceDate"].transform("max")
    last_invoice_products = _sets_by_customer(
        train_rows.loc[train_rows["InvoiceDate"].eq(latest_by_customer)], "_product"
    )
    future_products = _sets_by_customer(future_rows, "_product")
    catalog_names = set(train_names)
    item_customer_by_customer = train_matrix.T.tocsr()

    evaluation_users: list[tuple[list[int], set[int], set[int]]] = []
    active_customers = set(last_invoice_products) & set(future_products)
    cold_start_pairs = 0
    for customer in sorted(active_customers):
        if customer not in customer_index:
            continue
        column = customer_index[customer]
        start, end = item_customer_by_customer.indptr[column : column + 2]
        prior = set(map(int, item_customer_by_customer.indices[start:end]))
        seed_names = last_invoice_products.get(customer, set())
        seed_indices = sorted(train_index[name] for name in seed_names if name in train_index)
        if not seed_indices:
            continue
        relevant: set[int] = set()
        for name in future_products[customer]:
            item_index = train_index.get(name)
            if item_index is None:
                cold_start_pairs += 1
            elif item_index not in prior:
                relevant.add(item_index)
        if relevant:
            evaluation_users.append((seed_indices, prior, relevant))

    if not evaluation_users:
        raise ValueError("No customers have a new future product available in the training catalog.")

    metric_rows: list[dict[str, Any]] = []
    for model_key, model_name in MODEL_NAMES.items():
        fitted = fit_similarity_model(model_key, train_matrix)
        precisions: list[float] = []
        recalls: list[float] = []
        f1_scores: list[float] = []
        recommended_products: set[int] = set()
        for seeds, prior, relevant in evaluation_users:
            ranked = _rank_products(
                _score_seeds(fitted, seeds), prior, popularity, train_popularity_order, TOP_K
            )
            recommended_products.update(ranked)
            hits = len(set(ranked) & relevant)
            precision = hits / TOP_K
            recall = hits / len(relevant)
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        metric_rows.append(
            {
                "model_key": model_key,
                "model": model_name,
                "precision_at_5": float(np.mean(precisions)),
                "recall_at_5": float(np.mean(recalls)),
                "f1_at_5": float(np.mean(f1_scores)),
                "catalog_coverage": len(recommended_products) / len(train_catalog),
                "evaluated_customers": len(evaluation_users),
                "train_products": len(train_catalog),
                "holdout_days": int(holdout_days),
                "train_cutoff": cutoff.isoformat(),
                "future_end": pd.Timestamp(future["InvoiceDate"].max()).isoformat(),
                "cold_start_products": len(set(future_rows["_product"]) - catalog_names),
                "cold_start_customer_product_pairs": int(cold_start_pairs),
            }
        )

    leaderboard = pd.DataFrame(metric_rows).sort_values(
        ["f1_at_5", "recall_at_5", "precision_at_5", "model_key"],
        ascending=[False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    selected_key = str(leaderboard.iloc[0]["model_key"])
    selected_model = fit_similarity_model(selected_key, full_item_customer)
    final_names = full_catalog["Description"].astype(str).tolist()
    if len(final_names) != full_item_customer.shape[0]:
        raise ValueError("The full product catalog does not align with the saved item matrix.")
    final_popularity = full_catalog["transaction_count"].to_numpy(dtype="int64")
    final_popularity_order = np.lexsort(
        (np.arange(len(final_popularity)), -final_popularity)
    )

    neighbor_rows: list[dict[str, Any]] = []
    for product_index in range(len(final_names)):
        scores = _score_seeds(selected_model, [product_index])
        ranked = _rank_products(
            scores,
            {product_index},
            final_popularity,
            final_popularity_order,
            neighbors_per_product,
        )
        for rank, neighbor_index in enumerate(ranked, start=1):
            neighbor_rows.append(
                {
                    "query_description": final_names[product_index],
                    "rank": rank,
                    "recommended_description": final_names[neighbor_index],
                    "similarity_score": (
                        float(scores[neighbor_index]) if scores[neighbor_index] > 1e-12 else np.nan
                    ),
                    "ranking_basis": (
                        "model_similarity" if scores[neighbor_index] > 1e-12 else "popularity_fallback"
                    ),
                }
            )

    summary = {
        "selected_model_key": selected_key,
        "selected_model": MODEL_NAMES[selected_key],
        "holdout_days": int(holdout_days),
        "train_cutoff": cutoff.isoformat(),
        "train_transactions": int(len(train)),
        "future_transactions": int(len(future)),
        "active_customers": int(len(active_customers)),
        "evaluated_customers": int(len(evaluation_users)),
        "customers_without_known_new_targets": int(len(active_customers) - len(evaluation_users)),
        "train_products": int(len(train_catalog)),
        "cold_start_products": int(len(set(future_rows["_product"]) - catalog_names)),
        "cold_start_customer_product_pairs": int(cold_start_pairs),
    }
    return leaderboard, pd.DataFrame(neighbor_rows), summary
