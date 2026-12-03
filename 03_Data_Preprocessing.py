import pandas as pd
import numpy as np

print("=" * 50)
print("DATA PREPROCESSING")
print("=" * 50)

# =====================================
# 1. Load Dataset
# =====================================

df = pd.read_csv("sales_data.csv")

print("\nOriginal Dataset Shape:")
print(df.shape)

# =====================================
# 2. Remove Exact Duplicates
# =====================================

duplicates = df.duplicated().sum()

print("\nNumber of Duplicate Rows:", duplicates)

df = df.drop_duplicates()

print("Shape after removing duplicates:")
print(df.shape)

# =====================================
# 3. Clean Text Columns
# =====================================

text_columns = df.select_dtypes(
    include=["object"]
).columns

for column in text_columns:
    df[column] = df[column].astype("string").str.strip()

    df[column] = df[column].replace(
        ["", "nan", "None"],
        pd.NA
    )

# =====================================
# 4. Handle Missing Values
# =====================================

print("\nMissing Values Before Processing:")
print(df.isnull().sum())

# Fill missing categorical values
for column in text_columns:
    df[column] = df[column].fillna("Unknown")

# Fill missing numerical values using median
numeric_columns = df.select_dtypes(
    include=np.number
).columns

for column in numeric_columns:

    if df[column].isnull().any():

        median_value = df[column].median()

        df[column] = df[column].fillna(median_value)

# =====================================
# 5. Check Invalid Values
# =====================================

print("\nChecking Invalid Values:")

invalid_prices = (df["price"] <= 0).sum()
invalid_sales = (df["Sales_Volume"] < 0).sum()

print("Invalid Prices:", invalid_prices)
print("Invalid Sales Volumes:", invalid_sales)

# Remove rows with invalid prices or sales
df = df[
    (df["price"] > 0) &
    (df["Sales_Volume"] >= 0)
].copy()

# =====================================
# 6. Convert Data Types
# =====================================

df["Promotion"] = df["Promotion"].astype(int)
df["Seasonal"] = df["Seasonal"].astype(int)

df["Product_ID"] = df["Product_ID"].astype(int)

# =====================================
# 7. Check Missing Values Again
# =====================================

print("\nMissing Values After Processing:")
print(df.isnull().sum())

# =====================================
# 8. Final Dataset Information
# =====================================

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nFinal Data Types:")
print(df.dtypes)

# =====================================
# 9. Export Clean Dataset
# =====================================

df.to_csv(
    "cleaned_sales_data.csv",
    index=False
)

print("\nCleaned Dataset Exported Successfully!")

print("=" * 50)
print("DATA PREPROCESSING COMPLETED!")
print("=" * 50)