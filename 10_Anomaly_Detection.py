from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parent
PRED_FILE = ROOT / "outputs" / "forecast_predictions.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    if not PRED_FILE.exists():
        raise FileNotFoundError("شغّلي 08_Sales_Forecasting.py أولاً.")

    df = pd.read_csv(PRED_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # نختار عمود التوقع الخاص بأفضل موديل (من ملف 08)
    best_file = OUT / "best_model_metrics.json"
    if best_file.exists():
        with open(best_file, encoding="utf-8") as f:
            best_name = json.load(f)["best_model"]
        model_col = f"{best_name}_prediction"
    else:
        model_col = next((c for c in df.columns if c.endswith("_prediction")), None)

    if model_col is None or model_col not in df.columns:
        raise ValueError("لا يوجد عمود توقعات مناسب في ملف النتائج.")
    print("Using model:", model_col)

    # ------------------------------------------------------------------
    # 1) أخطاء التنبؤ (الكشف بيتم عليها وليس على المبيعات الفعلية)
    # ------------------------------------------------------------------
    df["prediction_error"] = df["actual_sales"] - df[model_col]
    df["absolute_error"] = df["prediction_error"].abs()

    # ------------------------------------------------------------------
    # 2) الطريقة الأولى: Isolation Forest على الخطأ فقط
    # ------------------------------------------------------------------
    detector = IsolationForest(
        n_estimators=300,
        contamination=0.02,
        random_state=42,
    )
    df["anomaly_label"] = detector.fit_predict(df[["prediction_error"]])
    df["is_anomaly_if"] = (df["anomaly_label"] == -1).astype(int)

    # ------------------------------------------------------------------
    # 3) الطريقة الثانية: IQR على الخطأ
    # ------------------------------------------------------------------
    q1 = df["prediction_error"].quantile(0.25)
    q3 = df["prediction_error"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    df["is_anomaly_iqr"] = (
        (df["prediction_error"] < lower) | (df["prediction_error"] > upper)
    ).astype(int)

    # ------------------------------------------------------------------
    # 4) الطريقة الثالثة: Z-score (Robust باستخدام الوسيط و MAD)
    # ------------------------------------------------------------------
    median = df["prediction_error"].median()
    mad = (df["prediction_error"] - median).abs().median()
    if mad == 0:
        mad = df["prediction_error"].std()
    df["robust_z"] = 0.6745 * (df["prediction_error"] - median) / mad
    df["is_anomaly_z"] = (df["robust_z"].abs() > 3.5).astype(int)

    # ------------------------------------------------------------------
    # 5) درجة الثقة: كم طريقة اتفقت على اليوم
    # ------------------------------------------------------------------
    df["methods_agree"] = (
        df["is_anomaly_if"] + df["is_anomaly_iqr"] + df["is_anomaly_z"]
    )
    df["is_anomaly"] = (df["methods_agree"] >= 1).astype(int)   # أي طريقة
    df["confirmed"] = (df["methods_agree"] >= 2).astype(int)    # طريقتين أو أكثر

    # ------------------------------------------------------------------
    # 6) نوع الأنومالي + معلومات تساعدك تفسر السبب
    # ------------------------------------------------------------------
    df["anomaly_type"] = np.where(
        df["prediction_error"] > 0,
        "Spike (higher than expected)",
        "Drop (lower than expected)",
    )
    df.loc[df["is_anomaly"] == 0, "anomaly_type"] = "Normal"

    df["day_name"] = df["date"].dt.day_name()
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_new_year"] = ((df["date"].dt.month == 1) & (df["date"].dt.day == 1)).astype(int)

    # ------------------------------------------------------------------
    # 7) حفظ النتائج
    # ------------------------------------------------------------------
    result_file = OUT / "sales_anomalies.csv"
    df.to_csv(result_file, index=False)

    anomalies = df[df["is_anomaly"] == 1]
    confirmed = df[df["confirmed"] == 1]
    anomalies.to_csv(OUT / "anomalies_only.csv", index=False)

    # ------------------------------------------------------------------
    # 8) الطباعة
    # ------------------------------------------------------------------
    print("\nTotal test days:", len(df))
    print("Isolation Forest :", int(df["is_anomaly_if"].sum()))
    print("IQR              :", int(df["is_anomaly_iqr"].sum()))
    print("Robust Z-score   :", int(df["is_anomaly_z"].sum()))
    print("Flagged by >=1   :", len(anomalies))
    print("Confirmed (>=2)  :", len(confirmed))
    print(f"IQR bounds       : [{lower:,.0f}, {upper:,.0f}]")

    cols = [
        "date", "day_name", "actual_sales", model_col,
        "prediction_error", "anomaly_type", "methods_agree",
        "is_month_start", "is_new_year",
    ]
    print("\nLargest anomalies (by absolute error):")
    print(
        anomalies.sort_values("absolute_error", ascending=False)[cols]
        .head(15)
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # 9) الرسمة الأولى: المبيعات الفعلية مع الأنومالي
    # ------------------------------------------------------------------
    plt.figure(figsize=(14, 5))
    plt.plot(df["date"], df["actual_sales"], label="Actual sales")
    plt.scatter(
        anomalies["date"], anomalies["actual_sales"],
        color="orange", label="Flagged by 1 method", zorder=3,
    )
    plt.scatter(
        confirmed["date"], confirmed["actual_sales"],
        color="red", label="Confirmed (2+ methods)", zorder=4,
    )
    plt.title("Sales Anomaly Detection on Test Period")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "sales_anomalies.png", dpi=150)

    # ------------------------------------------------------------------
    # 10) الرسمة الثانية: أخطاء التنبؤ (هاي اللي الكشف مبني عليها فعلياً)
    # ------------------------------------------------------------------
    plt.figure(figsize=(14, 4))
    plt.plot(df["date"], df["prediction_error"], label="Prediction error")
    plt.axhline(upper, color="red", linestyle="--", label="IQR bounds")
    plt.axhline(lower, color="red", linestyle="--")
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.scatter(
        anomalies["date"], anomalies["prediction_error"],
        color="orange", label="Flagged by 1 method", zorder=3,
    )
    plt.scatter(
        confirmed["date"], confirmed["prediction_error"],
        color="red", label="Confirmed (2+ methods)", zorder=4,
    )
    plt.title("Prediction Errors and Detected Anomalies")
    plt.xlabel("Date")
    plt.ylabel("Actual - Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "error_anomalies.png", dpi=150)

    print(f"\nSaved: {result_file}")
    print(f"Saved: {OUT / 'anomalies_only.csv'}")
    print(f"Saved: {OUT / 'sales_anomalies.png'}")
    print(f"Saved: {OUT / 'error_anomalies.png'}")

    plt.show()


if __name__ == "__main__":
    main()