# Shopper Spectrum

Customer segmentation and item-based product recommendations for the supplied online retail data.

![Shopper Spectrum dashboard showing retail KPIs, monthly revenue, and customer insights](docs/dashboard-preview.png)

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full system map, data/artifact contracts, and completion criteria.

## Windows quick start

Double-click [`run_project.bat`](run_project.bat). It creates `.venv` on first launch, installs the packages, checks or builds model artifacts, then starts the dashboard. Keep `online_retail.csv` beside the batch file and leave the terminal window open while using the app.

## Run the app manually

From this project folder:

```shell
python --version  # Python 3.10 or newer
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

The model training command creates `artifacts/` with a reusable KMeans model, candidate cluster metrics, customer segment profiles, a product catalog, a sparse product-by-customer matrix, a five-model recommendation benchmark, and the selected model's product neighbors. Its manifest records the source CSV SHA-256, package versions, and selected recommendation method. `python train_models.py --ensure` skips work when those still match and rebuilds stale or incomplete artifacts otherwise. The app applies the same check and offers a rebuild action. Run training on each machine after installing its packages; serialized scikit-learn models may not be portable across library versions.

## Google Colab

Open [`shopper_spectrum_analysis.ipynb`](output/jupyter-notebook/shopper_spectrum_analysis.ipynb) in Colab and run it from top to bottom. The notebook is self-contained: it checks for missing packages, prompts you to upload `online_retail.csv`, runs the analysis and five-model benchmark, and downloads a ZIP of app artifacts at the end. Set `SAVE_TO_GOOGLE_DRIVE = True` in the setup cell if you prefer to keep artifacts in Drive. The notebook does not require uploading this whole project folder.

## App pages

- **Overview**: retail KPIs, an interactive revenue/invoice trend, repeat-customer share, top market and product, a model-backed RFM segment pie, and responsive segment profile cards.
- **Explore behavior**: country and product activity, an interactive monthly revenue trend, spend and RFM distributions, cluster diagnostics, segment profiles, a five-model Precision@5/Recall@5/F1@5 comparison, a log-scale customer scatter plot, and an item similarity heatmap. The heatmap uses numbered axes on narrow screens; hover details and its product key show full names.
- **Customer segments**: enter recency, invoice frequency, and monetary value to predict a customer segment and review the customer mix. Predictions outside the observed customer range include a clear extrapolation note; profile cards keep every RFM value visible on phones.
- **Product discovery**: enter a product description to see up to five products from the selected collaborative-filtering model as ranked recommendation cards, with its held-out Precision@5, Recall@5, and F1@5. Popular items use responsive cards that stay readable on phones.

The dashboard uses a local light/dark theme, theme-aware interactive charts, and caches the cleaned dataset and chart summaries by source-file modification time. Monthly charts identify the partial final month so it is not mistaken for a complete month. It does not need machine-specific file paths or hosted font downloads. If model artifacts are missing or stale, the overview offers a one-time rebuild action before showing model-backed segment charts.

The Overview and Explore behavior pages include plain-language readouts for the displayed charts. They call out the leading market and product, complete-month sales range, spend percentiles, RFM medians, the selected KMeans trade-off, segment size/profile, customer correlations, the strongest product pair, and every recommender's held-out scores. The explanations are calculated from the loaded data and artifacts rather than manually copied into the app.

## Analysis workflow

The notebook at [`output/jupyter-notebook/shopper_spectrum_analysis.ipynb`](output/jupyter-notebook/shopper_spectrum_analysis.ipynb) documents the data audit, cleaning, EDA, RFM modeling, evaluation, cluster interpretation, five-model recommendation benchmark, and app artifact export. It adds a plain-language readout after each chart group, names the strongest product pair, compares every KMeans candidate and recommender, and explains the selected model. Its plots use the same ordered segment colors as the app, compare invoice and customer spend as separately normalized distributions, and mark the incomplete final month. It runs independently of the app package, so it can also run when opened by itself in Colab.

The reusable implementation is in [`shopper_spectrum/core.py`](shopper_spectrum/core.py). `train_models.py` is the command-line entry point for saving the app assets.

## Data and modeling choices

- Source file: `online_retail.csv`, with 541,909 rows, 8 transaction fields, and dates from December 2022 through December 2023.
- The app measures recency relative to the latest valid invoice date in the file plus one day. This keeps model training and predictions repeatable.
- Cleaning removes exact duplicate rows, records without a customer or product description, cancelled invoices (invoice numbers beginning with `C`), nonpositive quantities or prices, and invalid dates.
- RFM is customer-level recency in days, frequency as distinct invoice count, and monetary value as total positive sales. Values are log-transformed and standardized before KMeans.
- The model compares `k=2` through `k=8` with inertia and a sampled silhouette score. It saves a four-cluster model to match the four business personas in the brief; cluster IDs are mapped to High-Value, Regular, Occasional, and At-Risk using the relative RFM profiles.
- Recommendations compare five methods on future purchases: log-frequency weighted cosine, binary cosine, Jaccard, shopper-activity IDF cosine, and TruncatedSVD item embeddings. The last 60 days are held out; the training period defines the available catalog. Each customer's latest training invoice seeds recommendations, products already bought by that customer are excluded, and future products absent from training are counted as cold start rather than scored.
- The benchmark reports macro Precision@5, Recall@5, and per-customer F1@5 over customers with at least one known new product in the holdout. It selects by F1@5 with recall and precision tie-breakers, then refits the selected method on all valid transactions. Similarity values are ranking scores, not purchase probabilities; popular training-period items fill cases without positive neighbor scores.
- Repeated invoice, customer, description, and country keys are stored as categories after cleaning to reduce memory use. Silhouette is sampled deterministically to avoid calculating all customer-to-customer distances.

### Readout for the supplied data

The current bundled file cleans to 392,692 transaction rows, 4,338 customers, and 18,532 invoices. The United Kingdom accounts for 16,646 invoices (89.8%); 65.6% of customers placed more than one invoice. `PAPER CRAFT , LITTLE BIRDIE` leads by quantity at 80,995 units. November 2023 is the highest complete month (£1,156,206); December ends on the 9th and is partial. Median customer spend is £669 versus a £3,641 90th percentile, showing that customer spend has a long upper tail.

The four-cluster app model is retained to match the requested personas. The candidate with the best sampled silhouette is k=2 (0.427); the deployed k=4 model scores 0.331 and offers four interpretable groups. At-Risk is currently the largest group (1,549 customers, 35.7%). These segment names summarize learned RFM profiles; they are not manually assigned customer rules.

The five recommenders were compared on the same 60-day future-purchase holdout from 1,703 eligible customers. Jaccard similarity is selected by macro F1@5. The scores are modest and describe historical ranking quality for this holdout, not an individual customer's probability to buy.

| Recommender | Precision@5 | Recall@5 | F1@5 | Catalog coverage |
| --- | ---: | ---: | ---: | ---: |
| Jaccard similarity | 8.5% | 3.1% | 3.4% | 31.9% |
| Binary cosine | 8.0% | 3.0% | 3.3% | 27.9% |
| Shopper-activity IDF cosine | 8.0% | 3.0% | 3.3% | 29.6% |
| Weighted cosine (log invoice frequency) | 7.7% | 2.8% | 3.1% | 25.6% |
| TruncatedSVD item embeddings | 6.9% | 2.6% | 2.8% | 26.1% |

All monetary values use the currency units represented in the source data. Similarity indicates shared purchasing patterns and should be treated as a discovery aid rather than a guarantee of future demand.

## GitHub

The complete project is published at [github.com/anantbrook/five-project](https://github.com/anantbrook/five-project). The repository includes the source CSV and standalone notebook; generated model artifacts and local virtual environments are kept out of version control and are created on first use.

