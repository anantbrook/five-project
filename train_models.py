"""Train and save the RFM segmentation and product recommendation assets."""

from __future__ import annotations

import argparse
from pathlib import Path

from shopper_spectrum.core import (
    artifact_bundle_is_current,
    audit_transactions,
    preprocess_transactions,
    read_transactions,
    save_artifacts,
)

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "online_retail.csv", help="Path to online_retail.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts", help="Directory for saved model assets")
    parser.add_argument("--ensure", action="store_true", help="Skip training when artifacts already match the CSV and runtime")
    args = parser.parse_args()

    if args.ensure and artifact_bundle_is_current(args.data, args.output):
        print("Model artifacts already match the dataset and installed package versions.")
        print(f"Artifacts: {args.output.resolve()}")
        return

    raw = read_transactions(args.data)
    audit = audit_transactions(raw)
    clean = preprocess_transactions(raw)
    result = save_artifacts(clean, args.output, source_path=args.data)

    print(f"Source rows: {audit['rows']:,}")
    print(f"Clean rows: {len(clean):,}")
    print(f"Customers: {result['manifest']['customers']:,}")
    print(f"Products: {result['manifest']['products']:,}")
    print(f"KMeans clusters: {result['manifest']['n_clusters']}")
    print(f"Artifacts saved to: {args.output.resolve()}")
    selected = result["recommendation_summary"]
    print(
        f"Selected recommender: {selected['selected_model']} "
        f"(F1@5={result['recommendation_metrics'].iloc[0]['f1_at_5']:.3f}, "
        f"{selected['evaluated_customers']:,} held-out customers)"
    )
    print("Candidate cluster metrics:")
    print(result["metrics"].to_string(index=False, formatters={"inertia": "{:,.1f}".format, "silhouette": "{:.3f}".format}))
    print("Temporal recommendation benchmark:")
    columns = ["model", "precision_at_5", "recall_at_5", "f1_at_5", "catalog_coverage"]
    print(
        result["recommendation_metrics"][columns].to_string(
            index=False,
            formatters={
                name: "{:.3f}".format
                for name in ("precision_at_5", "recall_at_5", "f1_at_5", "catalog_coverage")
            },
        )
    )


if __name__ == "__main__":
    main()

