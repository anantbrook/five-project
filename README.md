# Shopper Spectrum

Customer segmentation and item-based product recommendations for the supplied online retail data.

![Shopper Spectrum dashboard showing retail KPIs, monthly revenue, and customer insights](docs/dashboard-preview.png)

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full system map, data/artifact contracts, and completion criteria.

## Windows quick start

Double-click [`run_project.bat`](run_project.bat). On first launch it creates a local `.venv`, installs the packages, and opens a menu to train models, launch the dashboard, or open the notebook. Keep `online_retail.csv` beside the batch file.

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

The model training command creates `artifacts/` with a reusable KMeans model, candidate cluster metrics, customer segment profiles, a product catalog, and a sparse product-by-customer matrix. Its manifest records the source CSV SHA-256 and package versions. `python train_models.py --ensure` skips work when those still match and rebuilds stale or incomplete artifacts otherwise. The app applies the same check and offers a rebuild action. Run training on each machine after installing its packages; serialized scikit-learn models may not be portable across library versions.

## Google Colab

Open [`shopper_spectrum_analysis.ipynb`](output/jupyter-notebook/shopper_spectrum_analysis.ipynb) in Colab and run it from top to bottom. The notebook is self-contained: it checks for missing packages, prompts you to upload `online_retail.csv`, runs the analysis, and downloads a ZIP of app artifacts at the end. Set `SAVE_TO_GOOGLE_DRIVE = True` in the setup cell if you prefer to keep artifacts in Drive. The notebook does not require uploading this whole project folder.

## App pages

- **Overview**: retail KPIs, an interactive revenue/invoice trend, repeat-customer share, top market and product, a model-backed RFM segment pie, and responsive segment profile cards.
- **Explore behavior**: country and product activity, an interactive monthly revenue trend, spend and RFM distributions, cluster diagnostics, segment profiles, a log-scale customer scatter plot, and an item similarity heatmap. The heatmap uses numbered axes on narrow screens; hover details and its product key show full names.
- **Customer segments**: enter recency, invoice frequency, and monetary value to predict a customer segment and review the customer mix. Predictions outside the observed customer range include a clear extrapolation note; profile cards keep every RFM value visible on phones.
- **Product discovery**: enter a product description to see up to five similar products as ranked recommendation cards. Popular items use responsive cards that stay readable on phones.

The dashboard uses a local light/dark theme, theme-aware interactive charts, and caches the cleaned dataset and chart summaries by source-file modification time. Monthly charts identify the partial final month so it is not mistaken for a complete month. It does not need machine-specific file paths or hosted font downloads. If model artifacts are missing or stale, the overview offers a one-time rebuild action before showing model-backed segment charts.

## Analysis workflow

The notebook at [`output/jupyter-notebook/shopper_spectrum_analysis.ipynb`](output/jupyter-notebook/shopper_spectrum_analysis.ipynb) documents the data audit, cleaning, EDA, RFM modeling, evaluation, cluster interpretation, and recommendation similarity analysis. Its plots use the same ordered segment colors as the app, compare invoice and customer spend as separately normalized distributions, and mark the incomplete final month. It runs independently of the app package, so it can also run when opened by itself in Colab.

The reusable implementation is in [`shopper_spectrum/core.py`](shopper_spectrum/core.py). `train_models.py` is the command-line entry point for saving the app assets.

## Data and modeling choices

- Source file: `online_retail.csv`, with 541,909 rows, 8 transaction fields, and dates from December 2022 through December 2023.
- The app measures recency relative to the latest valid invoice date in the file plus one day. This keeps model training and predictions repeatable.
- Cleaning removes exact duplicate rows, records without a customer or product description, cancelled invoices (invoice numbers beginning with `C`), nonpositive quantities or prices, and invalid dates.
- RFM is customer-level recency in days, frequency as distinct invoice count, and monetary value as total positive sales. Values are log-transformed and standardized before KMeans.
- The model compares `k=2` through `k=8` with inertia and a sampled silhouette score. It saves a four-cluster model to match the four business personas in the brief; cluster IDs are mapped to High-Value, Regular, Occasional, and At-Risk using the relative RFM profiles.
- Recommendations use a sparse item-by-customer matrix. Each value is the log of one plus the number of distinct invoices containing that product for that customer; cosine similarity ranks related products.
- Repeated invoice, customer, description, and country keys are stored as categories after cleaning to reduce memory use. Silhouette is sampled deterministically to avoid calculating all customer-to-customer distances.

All monetary values use the currency units represented in the source data. Similarity indicates shared purchasing patterns and should be treated as a discovery aid rather than a guarantee of future demand.

## GitHub

The complete project is published at [github.com/anantbrook/five-project](https://github.com/anantbrook/five-project). The repository includes the source CSV and standalone notebook; generated model artifacts and local virtual environments are kept out of version control and are created on first use.

