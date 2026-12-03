from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "outputs" / "daily_sales_summary.csv"
OUTPUT_FILE = ROOT / "outputs" / "forecasting_features.csv"

# ===== قواعد التجاهل =====
# 1) تواريخ تتكرر كل سنة (شهر، يوم)
IGNORE_YEARLY = [
    (1, 1),    # رأس السنة (المحلات مسكرة)
    (1, 2),    # اليوم بعده (تأثير مباشر)
    (5, 1),    # عيد العمال
]
# 2) تواريخ محددة (الأيام غير المفسّرة، شيل # لو بدك تتجاهلها، مش منصوح)
IGNORE_DATES = [
    # "2016-11-05",
    # "2017-02-28",
    # "2017-04-01",
    # "2017-06-11",
]

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError("شغّلي 06_Historical_Data_Analysis.py أولاً.")

    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- تحديد الأيام اللي بدنا نتجاهلها ---
    mask = pd.Series(False, index=df.index)
    for month, day in IGNORE_YEARLY:
        mask |= (df["date"].dt.month == month) & (df["date"].dt.day == day)
    if IGNORE_DATES:
        mask |= df["date"].isin(pd.to_datetime(IGNORE_DATES))
    df["is_ignored"] = mask.astype(int)
    print("Ignored days:", int(mask.sum()))

    # --- سلسلة نظيفة تُستخدم للـ lag والـ rolling فقط ---
    clean = df["total_sales"].where(~mask).interpolate(limit_direction="both")

    # ميزات التاريخ
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_month_start"] = (df["day_of_month"] == 1).astype(int)
    df["is_payday"] = df["day_of_month"].isin([15, 30, 31]).astype(int)

    # ميزات التأخير من السلسلة النظيفة
    for lag in [1, 7, 14, 21, 28, 364]:
        df[f"sales_lag_{lag}"] = clean.shift(lag)

    for window in [7, 14, 28]:
        df[f"sales_rolling_mean_{window}"] = clean.shift(1).rolling(window).mean()
        df[f"sales_rolling_std_{window}"] = clean.shift(1).rolling(window).std()

    df["lag_diff_1_7"] = df["sales_lag_1"] - df["sales_lag_7"]
    lag_cols = ["sales_lag_7", "sales_lag_14", "sales_lag_21", "sales_lag_28"]
    df["same_weekday_mean_4w"] = df[lag_cols].mean(axis=1)

    df = df.dropna().reset_index(drop=True)

    # --- الموديل ما بيشوف الأيام المتجاهلة نهائياً ---
    df = df[df["is_ignored"] == 0].drop(columns=["is_ignored"]).reset_index(drop=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("تم إنشاء خصائص السلسلة الزمنية.")
    print("Shape:", df.shape)
    print("Date range:", df["date"].min(), "to", df["date"].max())
    print("Saved to:", OUTPUT_FILE)
    print("\nFeatures:", [c for c in df.columns if c not in ["date", "total_sales"]])

if __name__ == "__main__":
    main()