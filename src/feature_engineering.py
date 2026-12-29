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
