import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =====================================
# 1. Load Dataset
# =====================================

df = pd.read_csv("sales_data.csv")

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

# =====================================
# 2. Basic Statistics
# =====================================

print("\nNumerical Statistics:")
print(df.describe())

print("\nCategorical Statistics:")
print(df.describe(include="object"))

# =====================================
# 3. Missing Values
# =====================================

print("\nMissing Values:")
print(df.isnull().sum())

# =====================================
# 4. Sales Analysis
# =====================================

print("\nTop 10 Products by Sales Volume:")

top_products = df.nlargest(10, "Sales_Volume")

print(top_products[["Product_ID", "Sales_Volume"]])

plt.figure(figsize=(10, 6))
sns.barplot(
    data=top_products,
    x="Product_ID",
    y="Sales_Volume"
)

plt.title("Top 10 Products by Sales Volume")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("top_products.png")
plt.show()

# =====================================
# 5. Brand Analysis
# =====================================

brand_sales = (
    df.groupby("brand")["Sales_Volume"]
    .sum()
    .sort_values(ascending=False)
)

print("\nSales Volume by Brand:")
print(brand_sales)

plt.figure(figsize=(12, 6))
brand_sales.plot(kind="bar")

plt.title("Sales Volume by Brand")
plt.xlabel("Brand")
plt.ylabel("Total Sales Volume")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("brand_sales.png")
plt.show()

# =====================================
# 6. Revenue Analysis
# =====================================

print("\nTotal Revenue:")
print(df["Revenue"].sum())

print("\nAverage Revenue:")
print(df["Revenue"].mean())

revenue_by_brand = (
    df.groupby("brand")["Revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nRevenue by Brand:")
print(revenue_by_brand)

# =====================================
# 7. Promotion Analysis
# =====================================

promotion_sales = (
    df.groupby("Promotion")["Sales_Volume"]
    .mean()
)

print("\nAverage Sales with and without Promotion:")
print(promotion_sales)

plt.figure(figsize=(7, 5))
sns.barplot(
    x=promotion_sales.index.astype(str),
    y=promotion_sales.values
)

plt.title("Average Sales by Promotion")
plt.xlabel("Promotion (0 = No, 1 = Yes)")
plt.ylabel("Average Sales Volume")
plt.tight_layout()
plt.savefig("promotion_analysis.png")
plt.show()

# =====================================
# 8. Seasonal Analysis
# =====================================

season_sales = (
    df.groupby("season")["Sales_Volume"]
    .sum()
    .sort_values(ascending=False)
)

print("\nSales by Season:")
print(season_sales)

plt.figure(figsize=(8, 5))
season_sales.plot(kind="bar")

plt.title("Sales Volume by Season")
plt.xlabel("Season")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("season_analysis.png")
plt.show()

# =====================================
# 9. Correlation Analysis
# =====================================

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

print("\nCorrelation Matrix:")
print(correlation)

plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_matrix.png")
plt.show()

# =====================================
# 10. Outlier Analysis
# =====================================

plt.figure(figsize=(8, 5))
sns.boxplot(y=df["Sales_Volume"])

plt.title("Sales Volume Outliers")
plt.tight_layout()
plt.savefig("sales_outliers.png")
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(y=df["price"])

plt.title("Price Outliers")
plt.tight_layout()
plt.savefig("price_outliers.png")
plt.show()

# =====================================
# 11. Export Analysis Results
# =====================================

brand_sales.to_csv("brand_sales_analysis.csv")

print("\n" + "=" * 50)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 50)