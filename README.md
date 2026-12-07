# 🌲 Forest Fire Burned Area Prediction

A machine learning dashboard that estimates **forest fire burned area in hectares** from weather, location, calendar, and fire-weather measurements. Built with **Random Forest Regression** and **Streamlit**, it supports individual predictions, CSV batch processing, and analysis of model errors.

## 🎯 Problem Statement

When a forest fire is recorded, its total burned area may still be unknown. This project explores whether the recorded conditions can help estimate that area. It trains a regression model on historical fires and provides an interface for testing individual scenarios and processing multiple fire records.

## 🖥️ Dashboard Features

| Section | What you can do |
|---|---|
| **Overview** | Explore a held-out fire record and compare its predicted area, recorded area, and absolute error |
| **Predict Burned Area** | Enter conditions for one fire or upload a CSV to estimate multiple fires |
| **Model Evaluation** | Compare the Random Forest with a median baseline and inspect the largest prediction errors |
| **Methodology** | Review the dataset, training workflow, and limitations |

The batch workflow provides an example CSV, checks uploaded records for missing columns and invalid values, and exports predictions in a `predicted_area_ha` column.

## 📂 Dataset

The [UCI Forest Fires dataset](https://archive.ics.uci.edu/dataset/162/forest+fires) contains **517 historical fire records** from northeastern Portugal. It includes **12 input features** and the target column `area`.

| Feature group | Columns |
|---|---|
| Location | `X`, `Y` |
| Calendar | `month`, `day` |
| Weather | `temp`, `RH`, `wind`, `rain` |
| Fire-weather indices | `FFMC`, `DMC`, `DC`, `ISI` |
| Prediction target | `area` in hectares |

**Dataset credit:** Paulo Cortez and Aníbal de Jesus Raimundo Morais, *Forest Fires*, UCI Machine Learning Repository.

## ⚙️ Training Workflow

1. Inspect the dataset and visualize the burned-area distribution.
2. Split the data into **413 training records** and **104 held-out test records** using a fixed random seed.
3. One-hot encode `month` and `day` inside the fitted preprocessing pipeline.
4. Train a Random Forest regressor on `log1p(area)` to compress the range of the target.
5. Convert predictions back to hectares with `expm1`.
6. Compare predictions with a baseline that always estimates the training-set median burned area.

## 📊 Results

The Random Forest produced the following results on the held-out test split:

| Metric | Result | Interpretation |
|---|---:|---|
| **Mean Absolute Error (MAE)** | **19.83 ha** | Average absolute difference between predicted and recorded area |
| **Root Mean Squared Error (RMSE)** | **109.93 ha** | Error metric that gives larger misses more weight |

The gap between MAE and RMSE makes it useful to inspect the highest-error fires individually. The **Model Evaluation** tab and `outputs/metrics.csv` contain the full comparison with the median baseline.

## 📁 Project Structure

```text
forest-fire-burned-area-prediction/
├── .streamlit/
│   └── config.toml          # Dashboard theme
├── app.py                  # Streamlit dashboard
├── inspect_data.py         # Data inspection and target distribution plot
├── train.py                # Training, evaluation, and model export
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

Place the dataset in `data/`. The scripts generate the trained model, evaluation results, and plots in `outputs/`.

## 🚀 Run Locally

Use **Python 3.11**. Open PowerShell and run:

```powershell
git clone https://github.com/roushani191/forest-fire-burned-area-prediction.git
cd forest-fire-burned-area-prediction

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
New-Item -ItemType Directory -Force data
```

Download the [UCI Forest Fires dataset](https://archive.ics.uci.edu/dataset/162/forest+fires), extract the archive, and save `forestfires.csv` at `data/forestfires.csv`. Then run:

```powershell
.\.venv\Scripts\python.exe .\inspect_data.py
.\.venv\Scripts\python.exe .\train.py
.\.venv\Scripts\python.exe -m streamlit run .\app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

### Try a Batch Prediction

1. Open **Predict Burned Area → Batch upload**.
2. Download the example CSV and upload it back.
3. Download the output containing the `predicted_area_ha` column.

## 🔍 Limitations and Future Work

The reported results come from one held-out split of historical fires in one region. Performance on large fires, other regions, and prospective fire records needs further evaluation. Future work includes repeated cross-validation, error analysis by fire size, and validation on an independent dataset.

## 🛠️ Built With

**Python** · **pandas** · **NumPy** · **scikit-learn** · **Matplotlib** · **joblib** · **Streamlit**
