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

