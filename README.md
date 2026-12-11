# Airfare Component Price Estimation

**Course:** INT395 — Supervised Learning (CA1 Project)  
**Problem Statement:** Problem #17 (`SIH26056`)  
**Tech Stack:** Python 3.12, scikit-learn, XGBoost, LightGBM, Pandas, Matplotlib, Seaborn, Plotly, Streamlit

---

## 1. Project Overview & Problem Statement

Domestic airfare pricing is highly dynamic and depends on interacting itinerary components such as cabin class, carrier tier, route corridor, number of stops, flight duration, and booking lead time. Estimating ticket prices accurately helps travelers identify optimal booking windows and evaluate cheaper carrier or schedule alternatives.

This project formulates **Airfare Component Price Estimation** as a supervised tabular regression problem (`price` in INR). It includes:
1. Automated Exploratory Data Analysis (`src/eda.py`) producing summary statistics and high-resolution visualizations.
2. A leak-free preprocessing and multi-model benchmarking pipeline (`src/train.py`) comparing linear and tree-based ensemble models.
3. An interactive Streamlit web application (`app.py`) providing live fare predictions, 1–50 day booking-window trends, cheaper itinerary alternatives, model evaluation benchmarks, and feature insights.

---

## 2. Dataset Summary

The models are trained and evaluated on `data/Clean_Dataset.csv`, containing **300,153** Indian domestic flight records across **6 airlines** and **6 major metro cities** with **0 missing values** and **0 duplicate rows**.

### Target Variable
- `price` (INR): Min `1,105` | Median `7,425` | Mean `20,889.66` | Std `22,697.77` | Max `123,071`

### Input Features Used (`9` Features)
| Feature | Type | Values / Range |
| --- | --- | --- |
| `airline` | Nominal Categorical | `Vistara` (42.60%), `Air_India` (26.95%), `Indigo` (14.37%), `GO_FIRST` (7.72%), `AirAsia` (5.36%), `SpiceJet` (3.00%) |
| `source_city` | Nominal Categorical | `Delhi`, `Mumbai`, `Bangalore`, `Kolkata`, `Hyderabad`, `Chennai` |
| `destination_city` | Nominal Categorical | `Delhi`, `Mumbai`, `Bangalore`, `Kolkata`, `Hyderabad`, `Chennai` |
| `departure_time` | Nominal Categorical | `Early_Morning`, `Morning`, `Afternoon`, `Evening`, `Night`, `Late_Night` |
| `arrival_time` | Nominal Categorical | `Early_Morning`, `Morning`, `Afternoon`, `Evening`, `Night`, `Late_Night` |
| `stops` | Ordinal Categorical | `zero` (12.00%), `one` (83.58%), `two_or_more` (4.43%) |
| `class` | Ordinal Categorical | `Economy` (68.85%), `Business` (31.15%) |
| `duration` | Numerical (`float64`) | `0.83` – `49.83` hours (Mean: `12.22`, Median: `11.25`) |
| `days_left` | Numerical (`int64`) | `1` – `49` days before departure (Mean: `26.00`, Median: `26`) |

### Dropped Columns & Rationale
- **`Unnamed: 0`**: Redundant CSV index column created during export; carries no domain or predictive signal.
- **`flight`**: High-cardinality flight-number identifier (e.g., `UK-995`, `SG-8709`) dropped to prevent memorization of specific flight codes and overfitting, ensuring the regressor generalizes from structural airfare components.

---

## 3. Methodology

### Train–Test Split
The dataset is partitioned into **80% training (`240,122` rows)** and **20% held-out testing (`60,031` rows)** using `train_test_split(test_size=0.2, random_state=42)`.

### Preprocessing Pipeline (`ColumnTransformer`)
Each estimator is wrapped in an independent `sklearn.pipeline.Pipeline` with a `ColumnTransformer` fitted exclusively on the training split to prevent data leakage:
1. **`OneHotEncoder(handle_unknown='ignore', sparse_output=False)`** on nominal categoricals: `airline`, `source_city`, `destination_city`, `departure_time`, `arrival_time`.
2. **`OrdinalEncoder`** with explicit domain ordering on:
   - `stops`: `['zero', 'one', 'two_or_more']`
   - `class`: `['Economy', 'Business']`
3. **`StandardScaler()`** on numerical features: `duration`, `days_left`.

### Candidate Models Evaluated
- **XGBoost Regressor:** `XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=8, n_jobs=-1, random_state=42)`
- **Random Forest Regressor:** `RandomForestRegressor(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)`
- **LightGBM Regressor:** `LGBMRegressor(n_estimators=300, learning_rate=0.1, n_jobs=-1, random_state=42)`
- **Ridge Regression (Linear Baseline):** `Ridge()`

---

## 4. Model Comparison Results

Evaluated on the held-out test set (`60,031` flights), sorted by lowest **RMSE** (`outputs/model_comparison.csv`):

| Model | MAE | RMSE | R2 | Train_Time_Sec |
| --- | ---: | ---: | ---: | ---: |
| **XGBoost** | 1508.98 | 2803.23 | 0.9848 | 4.79 |
| Random Forest | 1287.90 | 2821.98 | 0.9846 | 29.10 |
| LightGBM | 2018.39 | 3465.30 | 0.9767 | 2.29 |
| Ridge Regression | 4500.70 | 6814.93 | 0.9099 | 0.88 |

**Selection Outcome:** **XGBoost** achieved the lowest test RMSE (**₹2,803.23**) and highest coefficient of determination (**R² = 0.9848**) in **4.79 seconds**, reducing RMSE by **58.9%** compared to the linear Ridge Regression baseline (**₹6,814.93**) and saving the best pipeline to `models/best_airfare_model.joblib`.

---

## 5. Key Insights & Model Explainability

### Top Price Drivers
- **Cabin Class (`81.6%` XGBoost relative importance):** `Business` class averages **₹52,540.08** compared to **₹6,572.34** for `Economy` (**7.99×** higher), creating a strongly bimodal distribution (`outputs/plots/price_distribution.png`).
- **Airline Tier (`Air India: 1.9%`):** Only `Vistara` (overall mean **₹30,396.54**) and `Air_India` carry Business-class inventory in the dataset, whereas low-cost carriers (`AirAsia` overall mean **₹4,091.07**, `Indigo`, `GO_FIRST`, `SpiceJet`) operate Economy-only routes (`outputs/plots/price_by_airline.png`).
- **Duration (`1.8%`) & Stops (`0.8%`):** `one`-stop flights (`83.58%` of records) average **₹22,900.99** versus **₹9,375.94** for non-stop (`zero`) and **₹14,113.45** for `two_or_more` stops (`outputs/plots/price_by_stops.png`).
- **Booking Window (`days_left`):** Overall average fares climb from **₹18,992.97** at `49` days before departure to **₹21,591.87** at `1` day left (**+13.7%**), with steep non-linear price surges concentrated within the final `15`–`18` days (`outputs/plots/price_vs_days_left.png`).
- **Route & Time Slots:** Major hubs (`Delhi`, `Mumbai`, `Hyderabad`, `Kolkata`) and arrival windows (`Early_Morning`, `Evening`, `Night`) capture corridor-specific demand premiums (`outputs/plots/feature_importance.png`).

### Residual & Diagnostic Analysis
- **Predicted vs. Actual (`outputs/plots/predicted_vs_actual.png`):** On a random `5,000`-row test sample, predictions align tightly along the ideal `y = x` diagonal across both Economy and Business fare bands, with slightly wider spread above `₹60,000`.
- **Residual Error Distribution (`outputs/plots/residuals.png`):** Residuals (`Actual - Predicted`) are sharply centered around zero (**Mean: -62.9 INR**, **Std Dev: 2,778.7 INR**), confirming minimal systematic bias across the test sample.

---

## 6. Limitations & Future Scope

### Current Limitations
- **No Calendar or Seasonal Signals:** The static historical dataset provides `days_left` (`1`–`49`) without actual travel dates, so the model cannot account for **festival/holiday spikes** (e.g., Diwali, Holi, long weekends) or **day-of-week (weekend vs. weekday)** demand effects.
- **No Live Inventory / Seat Occupancy:** Dynamic revenue-management signals such as remaining seat buckets, real-time load factors, or competitor flash sales are absent from static historical snapshots.
- **Carrier-Class Extrapolation:** Historical Business-class data exists only for `Vistara` and `Air_India`; querying `Business` class for Economy-only carriers extrapolates from Economy feature patterns.

### Future Scope
- Incorporate calendar attributes (departure date, day-of-week, holiday/festival indicators) and macroeconomic/fuel-cost features.
- Integrate live airline fare and seat-availability APIs for real-time calibration.
- Add quantile regression or conformal prediction intervals for fare-band uncertainty, alongside per-prediction SHAP waterfall explanations inside the Streamlit dashboard.

---

## 7. Project Structure & How to Run Locally

### Project Structure
```text
AirFarePriceEstimator/
├── data/
│   └── Clean_Dataset.csv            # Raw dataset (ignored by git)
├── models/
│   └── best_airfare_model.joblib    # Best trained pipeline (ignored by git)
├── notebooks/                       # Optional experimentation notebooks
├── outputs/
│   ├── model_comparison.csv         # Test-set metrics across all 4 models
│   └── plots/                       # EDA & model diagnostic PNGs (300 DPI)
│       ├── price_distribution.png
│       ├── price_by_airline.png
│       ├── price_vs_days_left.png
│       ├── price_by_stops.png
│       ├── feature_importance.png
│       ├── predicted_vs_actual.png
│       └── residuals.png
├── src/
│   ├── __init__.py
│   ├── eda.py                       # Exploratory data analysis & plots
│   └── train.py                     # Preprocessing, training, evaluation & plots
├── app.py                           # Interactive Streamlit web application
├── requirements.txt                 # Python dependencies
├── .gitignore
└── README.md
```

### Run Locally (Windows PowerShell)

1. **Create and activate the virtual environment:**
   ```powershell
   python -m venv .venv
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell script execution is already permitted on your machine, you can skip the `Set-ExecutionPolicy` line.)*

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run Exploratory Data Analysis:**
   ```powershell
   python src/eda.py
   ```

4. **Train, benchmark, and save the best model & diagnostic plots:**
   ```powershell
   python src/train.py
   ```

5. **Launch the Streamlit web application:**
   ```powershell
   streamlit run app.py
   ```
