import pandas as pd
import pyodbc

# 1. Connect to SQL Server

conn = pyodbc.connect(
"DRIVER={ODBC Driver 17 for SQL Server};"
"SERVER=localhost;"
"DATABASE=bi;"
"Trusted_Connection=yes;"
)

print("Connected to SQL Server successfully!")

# 2. Load Sales Data

query = "SELECT * FROM [Power BI]"
df = pd.read_sql(query, conn)

print("\nData loaded successfully!")

# 3. First 5 Rows

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

# 4. Dataset Shape

print("\n========== DATASET SHAPE ==========")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

# 5. Column Names

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# 6. Data Types

print("\n========== DATA TYPES ==========")
print(df.dtypes)

# 7. Statistical Summary

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

# 8. Missing Values

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 9. Duplicate Rows

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

# 10. Unique Values

print("\n========== UNIQUE VALUES ==========")

for column in df.columns:
    print(f"{column}: {df[column].nunique()} unique values")

# 11. Export Dataset

df.to_csv("sales_data.csv", index=False, encoding="utf-8-sig")

print("\nDataset exported successfully!")
print("\nDATA UNDERSTANDING COMPLETED!")

# 12. Close Connection

conn.close()
