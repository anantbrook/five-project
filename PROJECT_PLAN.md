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
   - Windows launcher: create `.venv`, install requirements, ensure current artifacts, and launch the app in one flow.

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
- The updated 43-cell notebook was executed top-to-bottom after adding data readouts. All 29 code cells completed with no cell errors and saved charts plus app-compatible artifacts. `python train_models.py --ensure` confirmed that artifacts match the bundled CSV and installed package versions.
- The Streamlit app was exercised through its sidebar on all four pages. The sample product returns five ranked products; an unknown name shows close catalog suggestions; the typical RFM input returns a segment; and the supplied extreme monetary input returns a segment with an extrapolation warning.
- Light and dark theme screenshots were reviewed on desktop. The 390-pixel phone layout was checked for the prediction form, recommendation cards, overview charts/profiles, and numbered similarity heatmap; the page has no horizontal overflow.
- The latest desktop Overview screenshot with its data summary and the Explore benchmark screenshot were reviewed. At 390-pixel width, the Overview and benchmark have no horizontal overflow; each of the five recommendation methods fits in a readable model card.
- The one-click Windows launcher was run end-to-end: requirements passed, current artifacts were recognized without retraining, and Streamlit started on port 8501. The launched app returned five recommendations for the brief's beaker example and correctly labeled the extreme monetary input as an extrapolation. A fresh browser session navigated through the app pages with zero console errors.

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
- `run_project.bat` completes setup, checks model artifacts, and launches the app using the project-local environment.

## Recommendation benchmark and one-click launch plan

### Review findings

- The nine-page project brief requires the four RFM personas, five product recommendations, a working Streamlit prediction flow, a portable notebook, and evaluation. It does not provide supervised class labels for recommendation outcomes.
- The two embedded legacy screenshots show five neighbors for `GREEN VINTAGE SPOT BEAKER` and a segmentation example with Recency `325`, Frequency `1`, Monetary `765322.00`. The current app should keep its model output and disclose the extreme monetary extrapolation rather than hardcode the old example label.
- The current dashboard preview and recent desktop/phone screenshots show the existing theme, responsive customer cards, charts, and numbered phone heatmap are in good shape. The recommendation page currently reports cosine only and has no held-out precision/recall/F1 comparison.
- The current notebook has 30 cells and its saved plot output for the top-country/top-product chart is stale: it still shows all category labels crowded together despite the source cell filtering those categories. Regenerate notebook outputs as part of the work.
- A quick temporal split of the cleaned source data (392,692 rows, dates Dec 1, 2022 to Dec 9, 2023) at 60 days before the latest timestamp yields 277,534 training rows, 115,158 future rows, and 1,790 customers present in both periods. Of these, 1,703 have at least one previously unseen-to-that-customer future product that exists in training; 147 future products are cold-start items absent from training.

### Evaluation decision

Precision, recall, and F1 need known relevant outcomes, so they will measure whether product recommendations recover customers' purchases in a later time period. They will not be computed against KMeans clusters or labels invented from RFM.

1. Hold out the last 60 days of valid transactions. Build every model and its product catalog from training-period purchases only.
2. For each eligible customer, query from products in that customer's most recent training invoice; evaluate against distinct future products the customer had not bought before and that the training catalog can recommend. Exclude all previously purchased products from the recommendation list. Report the cold-start count separately.
3. Compare five item-based methods: the current log-frequency weighted cosine baseline, binary cosine, Jaccard similarity, shopper-activity IDF weighted cosine, and TruncatedSVD item-embedding cosine.
4. Report macro Precision@5, Recall@5, and per-customer macro F1@5 for each method, along with the evaluation population and split date. Select by F1@5, then Recall@5 and Precision@5 as deterministic tie-breakers; refit the winner on all valid history for app use.

### Implementation sequence

1. [x] Add shared sparse item-model, temporal-holdout evaluation, ranking, and recommendation artifact functions. Bump the artifact schema and make freshness checks require the evaluation table and full-catalog top-neighbor export.
2. [x] Extend CLI training and Streamlit setup to save the selected model's leaderboard and top neighbors. Keep the existing segmentation and similarity-heatmap artifacts intact.
3. [x] Update Product Discovery with the selected method and its three top-5 metrics; add a five-model comparison chart and responsive score cards with holdout context to Explore behavior. Use the selected model's neighbor list for product results.
4. [x] Update the existing standalone notebook with the same five methods and temporal protocol, export the app recommendation artifacts, and rebuild saved outputs. Keep local and Colab dataset selection/upload behavior.
5. [x] Replace the launcher menu with one default path: create/check the project virtual environment, install requirements, validate the CSV, run `train_models.py --ensure`, then launch Streamlit. Update README instructions and explain the separate notebook workflow.
6. [ ] Run training and ensure twice, execute the notebook top-to-bottom, check the exported artifacts, exercise product search and all app pages, inspect desktop and phone screenshots, and check logs/console output. Review `git diff --check`, commit the completed changes, and push `main` to the configured GitHub repository.

### Completion criteria

- All five recommenders are evaluated without using future transactions during fitting; Precision@5, Recall@5, and F1@5 are finite, clearly defined, and displayed with split/population context.
- The highest-ranked model is refit on all cleaned data; product lookup returns up to five neighbors with close-match suggestions for unknown input.
- CLI and app setup produce a complete current artifact bundle and skip retraining when source and runtime are unchanged.
- The standalone notebook runs in the local project and Colab, has no stale outputs/errors, and produces app-compatible recommendation exports.
- The batch file performs setup, artifact preparation, and app launch in one double-click flow on Windows. README, screenshot preview, git commit, and GitHub `main` are current.

### Results

- The 60-day temporal evaluation used 1,703 eligible customers. Jaccard similarity was selected: Precision@5 8.5%, Recall@5 3.1%, and macro F1@5 3.4%; it led the other four methods on F1@5. Results are model-quality measurements, not guarantees for individual recommendations.
- The latest 147 products in the holdout had no training-period history and are reported as cold-start items. Future transactions are not used to fit or select each candidate's product similarities.
- Overview and Explore now provide data-driven written readouts alongside their charts. The notebook prints the corresponding interpretation for EDA, RFM distributions, KMeans diagnostics/personas, shopper correlations, the similarity heatmap, and each recommendation model.
- Desktop and 390-pixel phone screenshots were reviewed after the final chart/UI changes. The launcher run and browser flows succeeded; the final notebook executed 29 code cells without errors. The `main` push is the remaining completion step.

