import duckdb
import pandas as pd

# Connect to DuckDB
con = duckdb.connect(database='data/telco.duckdb')

def preview_data(limit=5):
    """Return the first few rows of the dataset"""
    query = f"SELECT * FROM customers LIMIT {limit}"
    return con.execute(query).fetchdf()

def churn_summary():
    """Return churn counts"""
    query = "SELECT Churn, COUNT(*) AS count FROM customers GROUP BY Churn"
    return con.execute(query).fetchdf()

def top_contract_churn(n=5):
    """Return top contract types by churn"""
    query = f"""
    SELECT Contract, COUNT(*) AS churn_count
    FROM customers
    WHERE Churn='Yes'
    GROUP BY Contract
    ORDER BY churn_count DESC
    LIMIT {n}
    """
    return con.execute(query).fetchdf()
