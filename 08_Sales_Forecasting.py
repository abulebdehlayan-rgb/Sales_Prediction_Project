from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "outputs" / "forecasting_features.csv"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

def calculate_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred))
    }

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError("شغّلي 07_Time_Series_Feature_Engineering.py أولاً.")

    df = pd.read_csv(DATA_FILE, parse_dates=["date"]).sort_values("date")
    target = "total_sales"
    excluded = ["date", target]
    features = [c for c in df.columns if c not in excluded]

    print("Rows:", len(df))
    print("Number of features:", len(features))

    # تقسيم زمني: الأقدم للتدريب والأحدث للاختبار، وليس تقسيمًا عشوائيًا.
    split_index = int(len(df) * 0.80)
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    print("Train rows:", len(train), "| Test rows:", len(test))

    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=400, max_depth=18, min_samples_leaf=2,
            max_features=0.7, random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=10, l2_regularization=1.0, random_state=42
        )
    }

    results = []
    predictions = pd.DataFrame({
        "date": test["date"].values,
        "actual_sales": y_test.values
    })

    fitted = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        metrics = calculate_metrics(y_test, pred)
        metrics["Model"] = name
        results.append(metrics)
        predictions[f"{name}_prediction"] = pred

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_df.to_csv(OUT / "model_comparison.csv", index=False)
    predictions.to_csv(OUT / "forecast_predictions.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    joblib.dump(
        {"model": fitted[best_name], "features": features, "model_name": best_name},
        MODELS / "best_sales_forecasting_model.joblib"
    )

    with open(OUT / "best_model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {"best_model": best_name, "metrics": results_df.iloc[0].to_dict()},
            f, ensure_ascii=False, indent=4
        )

    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print("Saved predictions, metrics, and model.")

if __name__ == "__main__":
    main()