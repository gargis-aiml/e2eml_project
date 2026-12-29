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
