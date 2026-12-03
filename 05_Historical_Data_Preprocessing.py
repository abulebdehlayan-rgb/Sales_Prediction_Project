from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "historical_data" / "train.csv"
OUTPUT_FILE = ROOT / "historical_data" / "historical_sales_data.csv"

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"لم يتم العثور على الملف: {INPUT_FILE}\n"
            "ضعي train.csv داخل مجلد historical_data."
        )

    # الملف كبير، لذلك نقرأه على دفعات لتقليل استهلاك الذاكرة.
    chunksize = 250_000
    first_chunk = True
    saved_rows = 0

    for chunk in pd.read_csv(INPUT_FILE, chunksize=chunksize):
        chunk.columns = chunk.columns.str.strip().str.lower()

        required = {"date", "store_nbr", "family", "sales", "onpromotion"}
        missing = required - set(chunk.columns)
        if missing:
            raise ValueError(f"أعمدة مطلوبة غير موجودة: {sorted(missing)}")

        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk["family"] = chunk["family"].astype("string").str.strip()
        chunk["store_nbr"] = pd.to_numeric(chunk["store_nbr"], errors="coerce")
        chunk["sales"] = pd.to_numeric(chunk["sales"], errors="coerce")
        chunk["onpromotion"] = pd.to_numeric(chunk["onpromotion"], errors="coerce")

        chunk = chunk.dropna(
            subset=["date", "store_nbr", "family", "sales", "onpromotion"]
        )
        # المبيعات الصفرية صحيحة، أما السالبة فغير منطقية في هذه البيانات.
        chunk = chunk[chunk["sales"] >= 0]
        chunk["store_nbr"] = chunk["store_nbr"].astype("int16")
        chunk["onpromotion"] = chunk["onpromotion"].clip(lower=0).astype("int32")
        chunk["date"] = chunk["date"].dt.strftime("%Y-%m-%d")

        chunk.to_csv(
            OUTPUT_FILE,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk
        )
        saved_rows += len(chunk)
        first_chunk = False

    print("تم تجهيز البيانات التاريخية بنجاح.")
    print(f"عدد الصفوف المحفوظة: {saved_rows:,}")
    print(f"الملف الناتج: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
