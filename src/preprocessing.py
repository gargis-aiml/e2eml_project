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
