from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "historical_data" / "historical_sales_data.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError("شغّلي 05_Historical_Data_Preprocessing.py أولاً.")

    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    print("\n--- معلومات عامة ---")
    print("Shape:", df.shape)
    print("\nColumns:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum())
    print("\nDate range:", df["date"].min(), "to", df["date"].max())
    print("Number of stores:", df["store_nbr"].nunique())
    print("Number of product families:", df["family"].nunique())
    print("Total sales:", f'{df["sales"].sum():,.2f}')

    daily = df.groupby("date", as_index=False).agg(
        total_sales=("sales", "sum"),
        total_promotions=("onpromotion", "sum")
    )
    daily.to_csv(OUT / "daily_sales_summary.csv", index=False)

    print("\nDaily sales statistics:\n", daily["total_sales"].describe())
    print("\nTop 10 product families by sales:\n",
          df.groupby("family")["sales"].sum().sort_values(ascending=False).head(10))

    plt.figure(figsize=(14, 5))
    plt.plot(daily["date"], daily["total_sales"])
    plt.title("Total Daily Sales Over Time")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(OUT / "daily_sales_over_time.png", dpi=150)
    plt.show()

    family_sales = df.groupby("family")["sales"].sum().sort_values(ascending=False).head(10)
    plt.figure(figsize=(12, 6))
    family_sales.sort_values().plot(kind="barh")
    plt.title("Top 10 Product Families by Total Sales")
    plt.xlabel("Sales")
    plt.tight_layout()
    plt.savefig(OUT / "top_product_families.png", dpi=150)
    plt.show()

    daily["month"] = daily["date"].dt.month
    monthly_pattern = daily.groupby("month")["total_sales"].mean()
    plt.figure(figsize=(10, 4))
    monthly_pattern.plot(kind="bar")
    plt.title("Average Daily Sales by Month")
    plt.xlabel("Month")
    plt.ylabel("Average Daily Sales")
    plt.tight_layout()
    plt.savefig(OUT / "monthly_sales_pattern.png", dpi=150)
    plt.show()

    print(f"\nتم حفظ الجداول والرسوم داخل: {OUT}")

if __name__ == "__main__":
    main()
