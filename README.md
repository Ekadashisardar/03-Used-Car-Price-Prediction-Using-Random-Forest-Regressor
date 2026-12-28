# Used Car Price Prediction Using Random Forest Regressor

An end-to-end supervised machine learning regression project that predicts the fair market listing price (`selling_price`, in INR ₹) of pre-owned cars in India using vehicle attributes, usage history, and mechanical specifications.

## Project Overview & Objectives

Because the Indian used car market is fragmented, individual sellers and dealerships face wide pricing variance. This project builds a clean, leak-free predictive pipeline centered on a **Random Forest Regressor** to:

1. Explore pricing trends, distributions, data anomalies, and feature relationships across **15,411** used car listings.
2. Build a **leak-free preprocessing pipeline** (`ColumnTransformer` + `Pipeline`) handling imputation, scaling, cross-fitted target encoding, and one-hot encoding.
3. Benchmark multiple regression models (`LinearRegression`, `Ridge`, `Lasso`, `KNeighborsRegressor`, `DecisionTreeRegressor`, and `RandomForestRegressor`) using **RMSE**, **MAE**, and **$R^2$ Score**.
4. Tune the Random Forest Regressor via 5-fold `RandomizedSearchCV`.
5. Explain predictions using tree-based **feature importances** and **SHAP** (beeswarm & waterfall plots).
6. Provide a reusable in-memory inference helper (`predict_car_price`) that accepts raw numeric or unit-formatted inputs (e.g., `"18.5 kmpl"`, `"1493 cc"`, `"113.4 bhp"`) and gracefully handles unseen brands/models.

## Repository Structure

```text
03Used Car Price Prediction using Random Forest Regressor/
├── dataset/
│   └── original_dataset.csv          # Combined CarDekho dataset (15,411 rows)
├── used_car_price_prediction.ipynb   # Executed notebook with all embedded outputs & plots
├── README.md                         # Project documentation
├── requirements.txt                  # Python dependencies
└── .gitignore                        # Git ignore rules
```

## Dataset Description

`dataset/original_dataset.csv` combines the two uploaded CarDekho parts (`cardekho_imputated_part1.csv`: 7,706 rows + `cardekho_imputated_part2.csv`: 7,705 rows = **15,411 unique-ID rows**, 14 columns, 0 missing values).

| Feature | Type | Description |
|---|---|---|
| `Unnamed: 0` | Numeric | Original row index artifact (dropped during modeling) |
| `car_name` | Categorical | Full vehicle name (121 unique; dropped as redundant with `brand` + `model`) |
| `brand` | Categorical | Manufacturer / brand (32 unique) |
| `model` | Categorical | Specific car model (120 unique) |
| `vehicle_age` | Numeric | Age of the vehicle in years (0–29, mean 6.04) |
| `km_driven` | Numeric | Total kilometers driven (100–3,800,000, mean 55,616) |
| `seller_type` | Categorical | `Dealer` (9,539), `Individual` (5,699), `Trustmark Dealer` (173) |
| `fuel_type` | Categorical | `Petrol` (7,643), `Diesel` (7,419), `CNG` (301), `LPG` (44), `Electric` (4) |
| `transmission_type` | Categorical | `Manual` (12,225), `Automatic` (3,186) |
| `mileage` | Numeric | Fuel efficiency in km/l or km/kg (4.0–33.54, mean 19.70) |
| `engine` | Numeric | Engine displacement in cc (793–6,592, mean 1,486.06) |
| `max_power` | Numeric | Maximum engine power in BHP (38.4–626.0, mean 100.59) |
| `seats` | Numeric | Seating capacity (0–9; 2 invalid `seats == 0` rows flagged for imputation) |
| `selling_price` | Numeric | **Target** — listing price in INR ₹ (₹40,000–₹3,95,00,000, mean ₹7,74,971) |

**Verified Data Quality Findings:**
- **0 missing values** and mechanical attributes are already unit-stripped numeric columns.
- **167 exact duplicate rows** (excluding `Unnamed: 0`), removed prior to train–test splitting.
- **2 invalid records** with `seats == 0` (`Honda City`, `Nissan Kicks`), converted to `NaN` for leak-free mode imputation from `X_train`.
- **Extreme `km_driven` outliers** (e.g., 3,800,000 km on a 5-year-old vehicle) and **7 luxury listings ≥ ₹1 crore** retained for realistic market coverage and noted during EDA.

## Methodology

1. **EDA:** Target distribution (raw & log10 scale), categorical counts, top brands/models, numerical histograms (with 99th-percentile zoomed view for `km_driven`), age depreciation curve, brand equity comparison, power/engine scatter plots, seller/fuel/transmission price boxplots, and correlation heatmap.
2. **Leak-Free Preprocessing (`ColumnTransformer` inside `Pipeline`):**
   - Continuous numeric (`vehicle_age`, `km_driven`, `mileage`, `engine`, `max_power`): `SimpleImputer(strategy='median')` → `StandardScaler()`
   - Discrete numeric (`seats`): `SimpleImputer(strategy='most_frequent')` → `StandardScaler()`
   - High-cardinality categorical (`brand`, `model`): cross-fitted `TargetEncoder(target_type='continuous', smooth='auto', cv=5)`
   - Low-cardinality categorical (`seller_type`, `fuel_type`, `transmission_type`): `OneHotEncoder(drop='first', handle_unknown='ignore')`
3. **Modeling & Tuning:** 80/20 train–test split (`random_state=42`), baseline comparison across 6 regressors, and 5-fold `RandomizedSearchCV` (`n_iter=25`, optimizing $R^2$) on the full Random Forest `Pipeline`.
4. **Explainability:** Actual vs. predicted & residual diagnostics, Matplotlib `plot_tree` visualization (no Graphviz binary needed), impurity-based feature importances, and SHAP beeswarm & waterfall plots.
5. **Inference:** Reusable `predict_car_price()` function with unit-stripping support (`clean_numeric_value`) and safe handling of unseen categories.

## Installation & Running

```bash
# 1. Navigate to the project folder
cd "03Used Car Price Prediction using Random Forest Regressor"

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter Notebook and run all cells sequentially
jupyter notebook used_car_price_prediction.ipynb
```

Or execute headless from the command line to embed all outputs inside the notebook:

```bash
jupyter nbconvert --to notebook --execute --inplace used_car_price_prediction.ipynb
```

## Results

All 29 code cells in `used_car_price_prediction.ipynb` were executed sequentially with zero errors on **15,244 unique listings** after removing 167 exact duplicates (80/20 split: 12,195 train / 3,049 test), embedding all tables and **15 inline plots** inside the notebook.

*(Verified with Python 3.12.10, `pandas==3.1.2`, `scikit-learn==1.6.1`, `shap==0.54.1`. Note: `scikit-learn==1.6.1` was pinned in the execution environment because Windows Application Control blocked several `.pyd` binaries in `1.10.0`, and `nbclient` was used directly because Application Control blocked `nbconvert`'s `turbohtml` DLL.)*

### Baseline Model Comparison

| Model | Train RMSE (₹) | Test RMSE (₹) | Train MAE (₹) | Test MAE (₹) | Train $R^2$ | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest Regressor** | ₹168,477 | **₹234,022** | ₹57,062 | **₹98,031** | 0.9665 | **0.9099** |
| Decision Tree | ₹146,536 | ₹313,595 | ₹45,981 | ₹124,194 | 0.9747 | 0.8383 |
| K-Neighbors Regressor | ₹503,234 | ₹332,731 | ₹137,047 | ₹134,815 | 0.7015 | 0.8179 |
| Ridge | ₹436,254 | ₹377,294 | ₹227,178 | ₹216,192 | 0.7757 | 0.7659 |
| Lasso | ₹436,290 | ₹377,312 | ₹227,219 | ₹216,211 | 0.7757 | 0.7659 |
| Linear Regression | ₹436,293 | ₹377,313 | ₹227,221 | ₹216,209 | 0.7757 | 0.7659 |

### Hyperparameter Tuning (`RandomizedSearchCV`, 5-Fold CV, `n_iter=25`)

- **Best Parameters:** `n_estimators=100`, `max_depth=15`, `max_features=0.7`, `min_samples_split=2`, `min_samples_leaf=1`
- **Best 5-Fold CV $R^2$:** `0.8892`

| Model | Train RMSE (₹) | Test RMSE (₹) | Train MAE (₹) | Test MAE (₹) | Train $R^2$ | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Random Forest | ₹168,477 | ₹234,022 | ₹57,062 | ₹98,031 | 0.9665 | 0.9099 |
| **Tuned Random Forest** | ₹206,103 | **₹216,965** | ₹65,538 | **₹94,677** | 0.9499 | **0.9226** |

### Top Feature Importances (Tuned Random Forest)

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `max_power` | 0.4321 |
| 2 | `model` *(target-encoded)* | 0.2295 |
| 3 | `vehicle_age` | 0.1111 |
| 4 | `mileage` | 0.0671 |
| 5 | `km_driven` | 0.0577 |
| 6 | `brand` *(target-encoded)* | 0.0510 |
| 7 | `engine` | 0.0445 |

### Sample Car Predictions (`predict_car_price`)

| Scenario | Brand & Model | Age | Fuel / Transmission | Predicted Price |
|---|---|---:|---|---:|
| Popular Hatchback (Numeric) | Maruti Swift | 5 yrs | Petrol / Manual | ₹447,501 |
| Compact SUV (Raw Unit Strings) | Hyundai Creta | 3 yrs | Diesel / Automatic | ₹1,159,484 |
| Luxury Sedan | Mercedes-Benz C-Class | 4 yrs | Diesel / Automatic | ₹3,150,403 |
| Unseen Brand/Model Edge Case | NewBrand NewModelX | 4 yrs | Petrol / Manual | ₹737,755 |

## Conclusion

The tuned, leak-free Random Forest Regressor pipeline achieves **Test $R^2 = 0.9226$**, **Test RMSE = ₹216,965**, and **Test MAE = ₹94,677** — improving Test RMSE by ₹17,057 and narrowing the train–test $R^2$ gap from `0.0566` to `0.0273` over the baseline Random Forest, while substantially outperforming linear baselines (`R² ≈ 0.7659`) and a single Decision Tree (`R² = 0.8383`). Engine power (`max_power`), model tier, and `vehicle_age` are the dominant pricing drivers. All charts, SHAP plots, and outputs are saved inline inside `used_car_price_prediction.ipynb`.
