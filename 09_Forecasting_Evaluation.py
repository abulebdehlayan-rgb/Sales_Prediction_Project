from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
PRED_FILE = ROOT / "outputs" / "forecast_predictions.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    if not PRED_FILE.exists():
        raise FileNotFoundError("شغّلي 08_Sales_Forecasting.py أولاً.")

    df = pd.read_csv(PRED_FILE, parse_dates=["date"])
    model_columns = [c for c in df.columns if c.endswith("_prediction")]

    for col in model_columns:
        name = col.replace("_prediction", "")
        actual = df["actual_sales"]
        predicted = df[col]
        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        print(f"\n{name}")
        print(f"MAE:  {mae:,.3f}")
        print(f"RMSE: {rmse:,.3f}")

        plt.figure(figsize=(14, 5))
        plt.plot(df["date"], actual, label="Actual")
        plt.plot(df["date"], predicted, label="Predicted")
        plt.title(f"Actual vs Predicted Sales - {name}")
        plt.xlabel("Date")
        plt.ylabel("Sales")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / f"actual_vs_predicted_{name.lower()}.png", dpi=150)
        plt.show()

    print("\nتم حفظ رسوم مقارنة القيم الحقيقية والمتوقعة.")

if __name__ == "__main__":
    main()
