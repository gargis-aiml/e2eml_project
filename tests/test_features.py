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
