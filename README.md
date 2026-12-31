# Customer Segmentation Using Gaussian Mixture Models

A customer segmentation project using customer-level Recency, Frequency and Monetary (RFM) features derived from the **UCI Online Retail** dataset. The project applies a Gaussian Mixture Model (GMM) to identify groups of customers with different historical purchasing behaviours and translates those groups into potential business actions.

## Project objective

The objective is to identify customer groups using three behavioural dimensions:

- **Recency:** number of days since the customer's most recent purchase. A lower value means more recent activity.
- **Frequency:** number of distinct invoices associated with the customer.
- **Monetary:** total value of retained positive transactions associated with the customer.

The project uses GMM because it models customer data as a mixture of probability distributions and provides posterior membership probabilities, rather than only hard cluster assignments.

## Dataset

**Source:** [UCI Machine Learning Repository — Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)

The dataset contains transactions from a UK-based online retailer. The original data is transaction-level; this project aggregates eligible transactions to one row per customer for RFM analysis.

The source dataset is publicly available. Refer to the UCI dataset page for its description, citation and usage information.

## Project structure

```text
e2eml_project/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   └── Online Retail.xlsx
│   └── processed/
│       ├── customer_rfm_features.csv
│       ├── customer_segments_gmm.csv
│       └── customer_segment_business_summary.csv
├── notebooks/
│   ├── 01_business_understanding.ipynb
│   ├── 02_data_cleaning_eda.ipynb
│   ├── 03_rfm_feature_engineering.ipynb
│   ├── 04_gmm_customer_segmentation.ipynb
│   └── 05_business_recommendations.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── gmm_model.py
│   └── visualisation.py
├── reports/
│   └── figures/
└── tests/
    ├── test_preprocessing.py
    └── test_features.py
```

## Methodology and workflow

1. **Business understanding:** define the customer segmentation problem, the business objective and the RFM measures.
2. **Data cleaning and exploratory analysis:** inspect the transaction data, handle missing customer identifiers and invalid transaction values, examine cancellations and explore transaction-level distributions.
3. **RFM feature engineering:** aggregate eligible transactions by customer to calculate Recency, Frequency and Monetary. Apply `log1p` transformations to reduce skewness and inspect the transformed distributions.
4. **GMM customer segmentation:** standardise the three log-transformed RFM features, compare candidate component counts using AIC and BIC, fit the selected GMM, assign customer segments and calculate posterior membership probabilities.
5. **Business recommendations:** profile each segment using the original RFM units, examine customer counts and monetary contribution, review membership confidence and develop segment-specific recommendations.

## Current modelling results

The current run contains **4,338 customers** and uses three log-transformed RFM features.

| Model selection item | Current result |
|---|---:|
| Candidate components evaluated | 1–8 |
| Component count with lowest BIC | 7 |
| Component count with lowest AIC | 8 |
| Primary model selected for analysis | 7 components |

The seven-component solution was selected using BIC. AIC favoured eight components, so the eight-component model remains a reasonable candidate for a sensitivity comparison rather than being ignored.

### Customer and monetary distribution

| Segment | Customers | Share of customers | Share of total monetary value |
|---:|---:|---:|---:|
| 0 | 528 | 12.17% | 13.97% |
| 1 | 1,492 | 34.39% | 6.04% |
| 2 | 81 | 1.87% | 37.05% |
| 3 | 834 | 19.23% | 6.40% |
| 4 | 509 | 11.73% | 23.94% |
| 5 | 506 | 11.66% | 6.35% |
| 6 | 388 | 8.95% | 6.24% |

Segment 2 is particularly notable: it contains 81 customers (about 1.87% of the customer base) but contributes approximately 37.05% of the total historical monetary value. Segment 4 contributes approximately 23.94%. These findings make it important to examine the original RFM profiles and representative customers before deciding on marketing actions.

The segment labels are arbitrary GMM component identifiers; a higher segment number does not mean a better or more valuable segment.

## Visualisations

The notebooks generate visualisations using a dark background with pink and complementary accent colours. The modelling and business analysis include:

- Transaction-level and customer-level distributions.
- Original versus log-transformed RFM distributions.
- RFM outlier analysis.
- AIC and BIC model-selection curves.
- Customer segment scatterplots and a three-dimensional RFM segment plot.
- RFM cluster-profile heatmap.
- Segment-size and historical monetary-contribution charts.
- Membership-confidence distribution.

Figures are saved in `reports/figures/`.

## Setup

Create and activate a virtual environment from the project root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name e2eml-project --display-name "Python (e2eml-project)"
```

Open the project in VS Code, select the `Python (e2eml-project)` notebook kernel, and run the notebooks in numerical order.

Run the tests from the project root:

```powershell
pytest -q
```

## Reproducibility

Run the notebooks in this order:

1. `01_business_understanding.ipynb`
2. `02_data_cleaning_eda.ipynb`
3. `03_rfm_feature_engineering.ipynb`
4. `04_gmm_customer_segmentation.ipynb`
5. `05_business_recommendations.ipynb`

Notebook 04 produces `data/processed/customer_segments_gmm.csv`, which Notebook 05 uses for segment profiling and business analysis.

The raw dataset should be placed at the path expected by the data-loading code in the notebooks. Confirm the filename and path in the relevant notebook before execution.

## Important considerations and limitations

- RFM measures summarise historical transactions; they do not establish why a customer purchased or predict future behaviour.
- The cleaning policy affects the resulting RFM values. In particular, cancellation invoices, missing customer IDs, non-positive quantities and non-positive unit prices need to be handled consistently and documented.
- Log transformation reduces skewness but does not guarantee that the joint feature distribution is Gaussian.
- GMM component selection depends on the candidate range, covariance assumptions, initialisation and data. AIC and BIC are model-selection criteria, not proof that the selected segments are commercially optimal.
- A high posterior membership probability is confidence under the fitted mixture model; it is not a probability that a marketing action will succeed.
- Segment 2 is relatively small and has a very high monetary contribution. Its customers and transactions should be checked to ensure the pattern is genuine and not driven by a small number of exceptional purchases.
- Monetary contribution in this analysis is based on the monetary values retained during preprocessing. It should not be described as audited net revenue unless returns, cancellations, discounts, tax and other accounting treatments have been reconciled.
- Recommendations should be tested through controlled campaigns before implementation.

## Technology

Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Jupyter and pytest.

## Data source citation

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

