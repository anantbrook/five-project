# Shopper Spectrum system plan

## Goal

Provide a reproducible retail analytics system that takes the supplied CSV through data quality checks, customer segmentation, item-based recommendations, and an interactive Streamlit experience. The same analysis must run from the project folder or as a standalone Google Colab notebook.

## System map

```mermaid
flowchart LR
    CSV[online_retail.csv] --> Audit[Schema and quality audit]
    Audit --> Clean[Deduplicate and clean transactions]
    Clean --> RFM[Customer RFM aggregation]
    RFM --> KMeans[Scale, compare k, fit KMeans]
    Clean --> ItemMatrix[Sparse product-customer matrix]
    KMeans --> Artifacts[Versioned model artifacts]
    ItemMatrix --> Artifacts
    Artifacts --> App[Streamlit dashboard]
    Clean --> App
    CSV --> Notebook[Standalone local / Colab notebook]
    Notebook --> Artifacts
    Launcher[Windows batch launcher] --> App
    Launcher --> Notebook
```

## Components and responsibilities

1. **Input and audit**
   - Resolve the CSV relative to the project, never through a machine-specific path.
   - Check the expected transaction columns and report missing values, duplicate rows, cancellations, invalid quantities/prices, and date coverage.

2. **Canonical data preparation**
   - Remove exact duplicate rows, rows without a customer or product description, cancelled invoices, invalid dates, and nonpositive quantities or prices.
   - Preserve invoice/customer identifiers as strings and use compact/categorical types for repeated values.
   - Compute positive line sales as quantity multiplied by unit price.

3. **Analytics and models**
   - RFM: recency relative to the latest valid dataset date plus one day; frequency as distinct invoices; monetary as total positive sales.
   - Log-transform and standardize RFM, compare candidate KMeans values with inertia and sampled silhouette, then interpret four business personas.
   - Build a sparse product-by-customer purchase-frequency matrix and use cosine similarity for recommendations.

4. **Artifact contract**
   - Save the segmentation model, product catalog, sparse matrix, candidate metrics, segment profiles, and manifest under `artifacts/`.
   - Record the source CSV SHA-256, artifact schema, and library versions. The app must refuse stale or incomplete artifacts and offer a rebuild.
   - Use the same filenames and manifest fields from the CLI, app setup action, and notebook.

5. **User interfaces**
   - Streamlit overview: KPIs, a selectable revenue/invoice trend, a model-backed RFM segment pie, and segment profiles.
   - Streamlit pages: overview/data quality, EDA, segment prediction, and product recommendations; model setup is available from the overview when artifacts are missing or stale.
   - Use theme-aware ECharts for interactive time series and cluster diagnostics, while retaining native Streamlit controls and responsive cards.
   - Notebook: self-contained local/Colab analysis with CSV discovery/upload, plots, evaluation, and app-compatible artifact export.
   - Windows launcher: create `.venv`, install requirements, then train, launch the app, or open the notebook.

## Brief and screenshot review

The supplied project brief defines two model outputs: four interpretable RFM customer segments and up to five item-based recommendations for a product. It also calls for country/product sales, monthly trends, monetary and RFM distributions, cluster evaluation/profiles, a customer scatter plot, a product-similarity heatmap, a Colab-ready notebook, and a Streamlit app with both prediction flows.

The supplied document contains nine pages and two older Streamlit reference screenshots:

- The recommendation screenshot enters `GREEN VINTAGE SPOT BEAKER` and displays five related products.
- The segmentation screenshot enters Recency `325`, Frequency `1`, and Monetary `765322.00`, then displays `Occasional Shopper`. The current model predicts `Regular` for those same inputs, so the interface should disclose that the amount is outside the observed customer range instead of forcing a label to match an older model.

Review of the current notebook outputs and app screenshots found:

- The notebook's top-country and top-product charts still display unused pandas category levels, causing labels for the full catalog to crowd charts intended to show only the leading items.
- The last month in the supplied data ends on Dec 9, 2023. Both the notebook and dashboard show a sharp final-month drop without explaining that it is a partial month.
- The app mixes ECharts with built-in Vega charts, and its product-similarity matrix is a styled dataframe rather than an interactive heatmap.
- The segment colors differ between the notebook and app. The product discovery popular-product table and the segment profile tables clip or hide fields at phone width. Long heatmap axes and cell labels make the item matrix hard to read on a phone.

## Review-driven implementation plan

1. [x] Keep the cleaning, model, artifact, and recommendation contracts as the source of truth. Retain the four business labels and do not hardcode outputs from the legacy screenshots.
2. [x] Standardize app charts on theme-aware ECharts: country/product bars, spend/RFM distributions, cluster counts and diagnostics, customer scatter, and an interactive product-similarity heatmap. Keep chart tooltips and `alt` descriptions useful.
3. [x] Use the same ordered High-Value, Regular, Occasional, and At-Risk palette in the app and notebook, with colors that remain distinguishable in both light and dark themes.
4. [x] Mark December 2023 as partial in the overview, exploration page, and notebook. Make the notebook's top-country/top-product filters remove unused category levels and make its monetary distributions comparable.
5. [x] Add a clear extrapolation note for unusual segment inputs; replace clipped product and RFM tables with responsive cards and use numbered heatmap axes with full names available by hover and in a product key.
6. [x] Execute the complete notebook and verify artifact freshness. Exercise all dashboard pages, both prediction flows, both themes, and desktop/phone layouts; inspect screenshots and update the README preview.

## Review verification

- The DOCX was rendered to nine pages and all nine page images, both embedded app screenshots, the existing dashboard screenshots, and each notebook chart were reviewed. The customer screenshot example is reported honestly as `Regular` by the current model when its monetary value is far outside the observed range.
- The 30-cell notebook was executed twice after the analysis changes. It completed with no cell errors and saved its charts and app-compatible model artifacts. `python train_models.py --ensure` confirmed that the saved artifacts match the bundled CSV and installed package versions.
- The Streamlit app was exercised through its sidebar on all four pages. The sample product returns five ranked products; an unknown name shows close catalog suggestions; the typical RFM input returns a segment; and the supplied extreme monetary input returns a segment with an extrapolation warning.
- Light and dark theme screenshots were reviewed on desktop. The 390-pixel phone layout was checked for the prediction form, recommendation cards, overview charts/profiles, and numbered similarity heatmap; the page has no horizontal overflow.
- A fresh browser session recorded no console errors while loading the overview and navigating to Explore. The Windows launcher, requirements, README, and portable notebook entry points were reviewed.

## Implementation sequence

1. Define the data and artifact contracts in the shared Python module.
2. Make training and stale-artifact detection use those contracts.
3. Wire the Streamlit setup flow and Windows launcher to rebuild only when needed.
4. Keep the standalone notebook's cleaning and artifact formats aligned with the app.
5. Run the real CSV through training and notebook execution; exercise each app page and both prediction forms; inspect server output for errors.

## Completion criteria

- A fresh project environment installs from `requirements.txt`.
- `train_models.py` produces a complete manifest and all model artifacts from the bundled CSV.
- Re-running with unchanged data recognizes current artifacts; changing the CSV invalidates them.
- The notebook executes top-to-bottom and writes artifacts the app can load.
- All Streamlit pages load, segment prediction returns a label, and product search returns up to five neighbors.
- `run_project.bat` reaches its menu and each launch path uses the project-local environment.

