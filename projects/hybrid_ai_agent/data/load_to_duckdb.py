import duckdb
import pandas as pd
import os

# Path to CSV
csv_path = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Load CSV into pandas DataFrame
df = pd.read_csv(csv_path)

# Optional: clean column names
df.columns = [c.strip().replace(" ", "_").replace("(", "").replace(")", "") for c in df.columns]

# Connect to DuckDB (creates a new database file)
con = duckdb.connect(database='data/telco.duckdb')

# Drop table if exists and create new
con.execute("DROP TABLE IF EXISTS customers")
con.register('customers_df', df)
con.execute("CREATE TABLE customers AS SELECT * FROM customers_df")

print("Telco dataset loaded into DuckDB successfully!")
