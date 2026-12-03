import pandas as pd
import numpy as np

df = pd.read_csv("cleaned_sales_data.csv")

# Compare Revenue with Price * Sales Volume
df["Calculated_Revenue"] = (
    df["price"] * df["Sales_Volume"]
)

df["Difference"] = (
    df["Revenue"] - df["Calculated_Revenue"]
)

print("=" * 50)
print("REVENUE ANALYSIS")
print("=" * 50)

print("\nActual Revenue Statistics:")
print(df["Revenue"].describe())

print("\nCalculated Revenue Statistics:")
print(df["Calculated_Revenue"].describe())

print("\nRevenue Difference Statistics:")
print(df["Difference"].describe())

# Check how many records match
matching = np.isclose(
    df["Revenue"],
    df["Calculated_Revenue"],
    rtol=0.01,
    atol=0.01
)

print("\nMatching Records:", matching.sum())
print("Non-Matching Records:", (~matching).sum())

print(
    "\nMatching Percentage:",
    round(matching.mean() * 100, 2),
    "%"
)

print("\nSample Comparison:")
print(
    df[
        [
            "Product_ID",
            "price",
            "Sales_Volume",
            "Revenue",
            "Calculated_Revenue"
        ]
    ].head(10)
)