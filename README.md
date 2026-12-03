# Sales Prediction Project

An end-to-end data analysis and sales forecasting project in Python. It covers data understanding, EDA, preprocessing, daily sales forecasting with machine learning, and anomaly detection on prediction errors.

## Project Structure

| File | Description |
|---|---|
| `01_Data_Understanding.py` | Loads sales data from SQL Server and exports `sales_data.csv` |
| `02_EDA.py` | Exploratory data analysis and charts |
| `03_Data_Preprocessing.py` | Cleaning duplicates, missing values, invalid records |
| `04_Revenue_Analysis.py` | Compares revenue with price × sales volume |
| `05_Historical_Data_Preprocessing.py` | Cleans the historical `train.csv` dataset |
| `06_Historical_Data_Analysis.py` | Daily sales summary and trend charts |
| `07_Time_Series_Feature_Engineering.py` | Builds date, lag and rolling features |
| `08_Sales_Forecasting.py` | Trains and compares forecasting models |
| `09_Forecasting_Evaluation.py` | Actual vs predicted plots and metrics |
| `10_Anomaly_Detection.py` | Detects anomalies using 3 methods |

## Dataset

The historical data comes from Kaggle: **Store Sales - Time Series Forecasting**.
Download `train.csv` and place it in a folder named `historical_data/` (not included in this repo because of its size).

The first series (files 01-04) reads from a local SQL Server database (`bi`, table `[Power BI]`).

## Models

- Random Forest
- HistGradientBoosting

Time-based split (80% train / 20% test), no random shuffling, and all lag features use past data only to avoid leakage.

## Anomaly Detection

Applied on prediction errors using:

1. Isolation Forest
2. IQR
3. Robust Z-score (median and MAD)

A day is **confirmed** as an anomaly when 2 or more methods agree.

## Results

| Setting | R² |
|---|---|
| All test days | 0.655 |
| After excluding explained special days (Jan 1, Jan 2, May 1) | 0.746 |

Excluded days are caused by external events (store closures, holidays), and the metrics for both settings are reported for transparency.

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib pyodbc
```

Run the files in order:

```bash
python 05_Historical_Data_Preprocessing.py
python 06_Historical_Data_Analysis.py
python 07_Time_Series_Feature_Engineering.py
python 08_Sales_Forecasting.py
python 09_Forecasting_Evaluation.py
python 10_Anomaly_Detection.py
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, SQL Server (pyodbc)