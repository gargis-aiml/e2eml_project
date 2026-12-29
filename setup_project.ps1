$ErrorActionPreference = "Stop"

# Verify project root
if (-not (Test-Path ".git")) {
    throw "Open the e2eml_project Git repository before running this script."
}

Write-Host "Creating project folders..." -ForegroundColor Cyan

# 1. Directories
$folders = @(
    "data",
    "data/raw",
    "data/processed",
    "notebooks",
    "src",
    "reports",
    "reports/figures",
    "tests"
)

foreach ($folder in $folders) {
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
    Write-Host "Folder ready: $folder"
}

# 2. Empty folder placeholders
$files = @{
    "data/raw/.gitkeep" = ""
    "data/processed/.gitkeep" = ""
    "reports/figures/.gitkeep" = ""
}

foreach ($file in $files.Keys) {
    if (-not (Test-Path $file)) {
        Set-Content -Path $file -Value $files[$file] -Encoding UTF8
    }
}

# 3. Requirements
$requirements = @'
numpy>=1.26,<3
pandas>=2.1,<3
scipy>=1.11,<2
scikit-learn>=1.4,<2
matplotlib>=3.8,<4
seaborn>=0.13,<1
openpyxl>=3.1,<4
jupyterlab>=4,<5
ipykernel>=6.29,<7
pytest>=8,<10
'@

if (-not (Test-Path "requirements.txt")) {
    Set-Content "requirements.txt" $requirements -Encoding UTF8
}

# 4. Git ignore
$gitignore = @'
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
.vscode/
.idea/
.DS_Store
Thumbs.db

data/raw/*
data/processed/*
!data/raw/.gitkeep
!data/processed/.gitkeep
!reports/figures/.gitkeep

models/
*.joblib
*.pkl
'@

if (-not (Test-Path ".gitignore")) {
    Set-Content ".gitignore" $gitignore -Encoding UTF8
}

# 5. Source modules
$sourceFiles = @{
    "src/preprocessing.py" = @'
"""Transaction data cleaning utilities."""
import pandas as pd

def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "InvoiceNo", "StockCode", "Description", "Quantity",
        "InvoiceDate", "UnitPrice", "CustomerID", "Country"
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df.copy()
    data["InvoiceNo"] = data["InvoiceNo"].astype(str).str.strip()
    data["CustomerID"] = pd.to_numeric(data["CustomerID"], errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")

    data = data.dropna(
        subset=["CustomerID", "Quantity", "UnitPrice", "InvoiceDate"]
    )
    data = data[~data["InvoiceNo"].str.upper().str.startswith("C")]
    data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)]
    data["CustomerID"] = data["CustomerID"].astype("int64")

    return data.drop_duplicates().reset_index(drop=True)
'@

    "src/feature_engineering.py" = @'
"""RFM feature engineering."""
import pandas as pd

def create_rfm_features(transactions, reference_date=None):
    required = {
        "CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"
    }
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = transactions.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])
    data["Sales"] = data["Quantity"] * data["UnitPrice"]

    if reference_date is None:
        reference_date = data["InvoiceDate"].max() + pd.Timedelta(days=1)
    else:
        reference_date = pd.Timestamp(reference_date)

    rfm = data.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Sales", "sum")
    )

    rfm["Recency"] = (reference_date - rfm["last_purchase"]).dt.days

    return rfm[["Recency", "Frequency", "Monetary"]].reset_index()
'@

    "src/gmm_model.py" = @'
"""Gaussian Mixture Model utilities."""
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

def fit_gmm(features, n_components, random_state=42):
    if n_components < 1:
        raise ValueError("n_components must be at least 1.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        n_init=5,
        random_state=random_state
    )
    model.fit(scaled)

    return model, scaler

def select_gmm_components(features, component_values=range(1, 9)):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    results = []

    for n in component_values:
        model = GaussianMixture(
            n_components=n,
            n_init=5,
            random_state=42
        )
        model.fit(scaled)
        results.append({
            "n_components": n,
            "aic": model.aic(scaled),
            "bic": model.bic(scaled)
        })

    return results
'@

    "src/visualisation.py" = @'
"""Customer segmentation visualisation utilities."""
import matplotlib.pyplot as plt
import seaborn as sns

def plot_rfm_distributions(rfm):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for column, ax in zip(["Recency", "Frequency", "Monetary"], axes):
        sns.histplot(rfm[column], kde=True, ax=ax)
        ax.set_title(f"{column} distribution")
    plt.tight_layout()
    return fig

def plot_customer_segments(rfm, x="Recency", y="Monetary"):
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=rfm, x=x, y=y, hue="Segment", ax=ax)
    ax.set_title("Customer segments")
    return fig
'@
}

foreach ($file in $sourceFiles.Keys) {
    if (-not (Test-Path $file)) {
        Set-Content -Path $file -Value $sourceFiles[$file] -Encoding UTF8
    }
}

# 6. Test files
$testFiles = @{
    "tests/test_preprocessing.py" = @'
import pandas as pd
import pytest
from src.preprocessing import clean_transactions

def test_clean_transactions_removes_invalid_records():
    data = pd.DataFrame({
        "InvoiceNo": ["1001", "C1002", "1003"],
        "StockCode": ["A", "B", "C"],
        "Description": ["A", "B", "C"],
        "Quantity": [2, 3, -1],
        "InvoiceDate": ["2011-01-01", "2011-01-02", "2011-01-03"],
        "UnitPrice": [10, 10, 10],
        "CustomerID": [101, 102, 103],
        "Country": ["UK", "UK", "UK"]
    })

    result = clean_transactions(data)
    assert len(result) == 1
    assert result.iloc[0]["CustomerID"] == 101

def test_missing_columns_raise_error():
    with pytest.raises(ValueError):
        clean_transactions(pd.DataFrame({"InvoiceNo": ["1001"]}))
'@

    "tests/test_features.py" = @'
import pandas as pd
from src.feature_engineering import create_rfm_features

def test_rfm_calculation():
    data = pd.DataFrame({
        "CustomerID": [101, 101, 102],
        "InvoiceNo": ["A", "B", "C"],
        "InvoiceDate": pd.to_datetime([
            "2011-01-01", "2011-01-10", "2011-01-05"
        ]),
        "Quantity": [2, 1, 3],
        "UnitPrice": [10, 20, 5]
    })

    result = create_rfm_features(data, "2011-01-11").set_index("CustomerID")

    assert result.loc[101, "Recency"] == 1
    assert result.loc[101, "Frequency"] == 2
    assert result.loc[101, "Monetary"] == 40
'@
}

foreach ($file in $testFiles.Keys) {
    if (-not (Test-Path $file)) {
        Set-Content -Path $file -Value $testFiles[$file] -Encoding UTF8
    }
}

# 7. Five valid Jupyter notebooks
$notebookTitles = @(
    "01_business_understanding",
    "02_data_cleaning_eda",
    "03_rfm_feature_engineering",
    "04_gmm_customer_segmentation",
    "05_business_recommendations"
)

foreach ($name in $notebookTitles) {
    $title = $name.Replace("_", " ")

    $notebook = @{
        cells = @(
            @{
                cell_type = "markdown"
                metadata = @{}
                source = @(
                    "# $title`n",
                    "`n",
                    "Customer Segmentation Using Gaussian Mixture Models"
                )
            },
            @{
                cell_type = "code"
                execution_count = $null
                metadata = @{}
                outputs = @()
                source = @("# Project analysis goes here.")
            }
        )
        metadata = @{
            kernelspec = @{
                display_name = "Python 3"
                language = "python"
                name = "python3"
            }
            language_info = @{ name = "python" }
        }
        nbformat = 4
        nbformat_minor = 5
    } | ConvertTo-Json -Depth 10

    $path = "notebooks/$name.ipynb"
    if (-not (Test-Path $path)) {
        Set-Content -Path $path -Value $notebook -Encoding UTF8
    }
}

# 8. README
# 8. README
if (-not (Test-Path "README.md")) {

    $readmeLines = @(
        "# Customer Segmentation Using Gaussian Mixture Models",
        "",
        "A customer segmentation project using Recency, Frequency and Monetary features derived from the UCI Online Retail dataset.",
        "",
        "## Objective",
        "Identify groups of customers with similar purchasing behaviour using Gaussian Mixture Models (GMM).",
        "",
        "## Dataset",
        "UCI Online Retail:",
        "https://archive.ics.uci.edu/dataset/352/online+retail",
        "",
        "## Project Structure",
        "- data: raw and processed data",
        "- notebooks: analysis workflow",
        "- src: reusable Python modules",
        "- reports: generated figures and outputs",
        "- tests: automated tests",
        "",
        "## Setup",
        "Install dependencies:",
        "pip install -r requirements.txt",
        "",
        "Run tests:",
        "pytest -q"
    )

    Set-Content -Path "README.md" -Value $readmeLines -Encoding UTF8
}

Write-Host ""
Write-Host "SUCCESS: Project structure is ready." -ForegroundColor Green