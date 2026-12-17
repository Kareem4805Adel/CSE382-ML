# CSE382 – Introduction to Machine Learning
# End-to-End Machine Learning Project Report
## City Hotel (`H2.csv`) Booking Demand: Regression, Classification, and Clustering

- **Repository URL:** https://github.com/Kareem4805Adel/CSE382-ML
- **Base Commit SHA (prior to final GUI/report additions):** `6f0aee322241cca00ac4b7190eefffc3ce602067` *(update in `README.md` after final commit)*
- **Dataset:** Hotel Booking Demand – City Hotel (`H2.csv`, 79,330 raw records, 31 source variables)
- **Date:** December 2026

---

## 1. Team Contributions (Git Commit History)

| GitHub Author | Commits | Primary Contributions |
|---|---:|---|
| `mini-hawser` | 5 | Dataset setup (`H2.csv`), Milestone 1 Task C clustering, K-Means (`baseline_manual_kmeans.py`, `optimized_kmeans.py`), GMM (`GMM.py`, `GMM_Optimzed.py`) |
| `Karem Adel` | 4 | Unified leakage-audited preprocessing (`Preprocessing.py`), Regression (`LinearRegression_*`, `DecisionTree_*`, `NeuralNetReg*`), Hierarchical & DBSCAN clustering (`AggHier*`, `DBSCAN*`) |
| `davidwagdy17-wf` | 4 | Task B Random Forest baseline & tuned pipelines (`rf_baseline.py`, `rf_tuned.py`) and classification integration |
| `Marwan123107` | 3 | Task B classification framework, Logistic Regression (`baseline.py`, `tuned_logistic_regression.py`), Decision Tree (`dt_baseline.py`, `dt_tuned.py`) |
| `TarekHassouna` | 2 | Task A Regression initial baseline & tuned Random Forest (`baseline.py`, `tuned.py`, `preprocess.py`) |
| `Kareem4805Adel` | 1 | Repository initialization and project setup |

---

## 2. Executive Summary & Project Objective

This project builds a complete, leakage-audited, end-to-end machine learning system for the **City Hotel (`H2.csv`)** Property Management System (PMS) booking dataset (António, Almeida, and Nunes, *Data in Brief*, Vol. 22, 2019). The system addresses three core ML tasks plus dimensionality reduction, hyperparameter optimization, saved-artifact deployment, and a multi-page **Streamlit GUI** (`app.py`) and **CLI** (`main.py`):

- **Task A — Regression (`ADR`):** Predict the Average Daily Rate at booking creation across Linear Regression (Original & PCA), Decision Tree Regressor, MLP Neural Network Regressor, and Random Forest Regressor.
- **Task B — Classification (`IsCanceled`):** Predict whether a booking will be canceled at booking creation across Decision Tree, Logistic Regression, and Random Forest in Baseline and Tuned configurations across **Original**, **PCA**, and **LDA** feature spaces (18 models).
- **Task C — Unsupervised Clustering:** Discover natural customer/booking segments from 18 leakage-free booking-time attributes across **K-Means**, **Gaussian Mixture Model (GMM)**, **Agglomerative Hierarchical Clustering**, and **DBSCAN** (Baseline vs. Optuna-optimized).

---

## 3. Data Understanding, EDA & Preprocessing

### 3.1 Raw Dataset Audit (`H2.csv`)
Using `src/data/eda.py` on `src/data/H2.csv` (strictly City Hotel only; `H1.csv` is never merged):

| Audit Metric | Value | Notes |
|---|---:|---|
| Raw Records × Source Variables | `79,330 × 31` | Bookings arriving July 1, 2015 – August 31, 2017 |
| Raw Missing Values (`NULL` / `NaN`) | `Children`: 4, `Country`: 24, `Agent`: 8,131, `Company`: 75,641 | Handled explicitly via imputation & presence flags |
| Exact Duplicate Rows Removed | `25,902` | Stripped whitespace first, then deduplicated |
| Invalid Zero-Guest Rows Removed | `167` | `Adults + Children + Babies <= 0` |
| Negative ADR Rows Removed | `0` | Verified `ADR >= 0` |
| Extreme Outlier (`ADR >= 5,000 EUR`) | `1` (`ADR = 5,400.0`) | Excluded in Regression and Clustering (`ADR < 5000`) |
| Cleaned Dataset Shape | `53,274 × 33` | After shared cleaning and pre-arrival feature engineering |
| Cancellation Rate (`IsCanceled`) | `41.73%` (raw) → `30.10%` (cleaned) | Moderate class imbalance (`69.90%` stay vs. `30.10%` cancel) |
| Cleaned ADR Mean / Median | `€111.27` / `€105.30` | Strongly right-skewed (`skewness = 25.88` with outlier) |

### 3.2 Exploratory Summary Statistics & Distributions

Selected numeric summary statistics (`outputs/eda_numeric_summary.csv`) on the `53,274` cleaned bookings:

| Feature | Mean | Std | Median (50%) | 75% | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|
| `LeadTime` | 77.79 | 82.11 | 51.0 | 118.0 | 629.0 | 1.58 |
| `TotalNights` | 3.14 | 2.04 | 3.0 | 4.0 | 48.0 | 3.20 |
| `TotalGuests` | 2.02 | 0.70 | 2.0 | 2.0 | 12.0 | 0.79 |
| `ADR` | 111.27 | 47.80 | 105.3 | 134.1 | 5400.0 | 25.88 |
| `PreviousCancellations` | 0.04 | 0.37 | 0.0 | 0.0 | 21.0 | 22.88 |
| `TotalOfSpecialRequests` | 0.71 | 0.83 | 1.0 | 1.0 | 5.0 | 1.05 |

Categorical cardinalities (`outputs/eda_categorical_summary.csv`): `Country` (`166` raw → capped to top `15` + `Other` = `16`), `MarketSegment` (`8`, top: `Online TA` at `65.56%`), `DistributionChannel` (`5`, top: `TA/TO` at `83.42%`), `Meal` (`4`, top: `BB` at `77.26%`), `ReservedRoomType` (`7` cleaned, top: `A` at `71.02%`), `DepositType` (`3`, top: `No Deposit` at `98.39%`), `CustomerType` (`4`, top: `Transient` at `83.57%`).

![ADR Distribution and Outlier Boxplot](outputs/eda/adr_distribution.png)
![Cancellation Balance and Market Segment](outputs/eda/cancellation_balance.png)
![Market Segment Cancellation](outputs/eda/market_segment_cancel.png)
![Monthly Demand and ADR](outputs/eda/monthly_demand_adr.png)
![LeadTime and Deposit Type](outputs/eda/leadtime_and_deposit.png)
![Correlation Heatmap](outputs/eda/correlation_heatmap.png)

### 3.3 Shared Cleaning & Pipeline Preprocessing (`src/preprocessing/Preprocessing.py`)
1. **Whitespace & Deduplication:** All string fields stripped; exact duplicates removed (`25,902` rows) so identical repeated rows do not leak across train/test splits.
2. **Nullable IDs to Presence Flags:** `Agent` (8,131 missing) and `Company` (75,641 missing) are transformed into binary indicators `HasAgent` and `HasCompany` instead of arbitrary numeric IDs.
3. **Justified Pre-Arrival Feature Engineering:**
   - `ArrivalMonthNum` (mapped `January..December` → `1..12`, replacing `ArrivalDateMonth`)
   - `TotalNights = StaysInWeekendNights + StaysInWeekNights`
   - `TotalGuests = Adults + Children + Babies`
   - `Country` capped to top 15 countries (`PRT`, `FRA`, `GBR`, `DEU`, `ESP`, `ITA`, `BEL`, `BRA`, `NLD`, `USA`, `CHE`, `IRL`, `AUT`, `CHN`, `SWE`) plus `"Other"` to prevent sparse high-cardinality explosion.
4. **Train/Test Splitting & In-Fold Scaling/Encoding:**
   - `80%` train / `20%` hold-out test split (`random_state=42`, stratified on `IsCanceled` for Task B).
   - `ColumnTransformer` applies `SimpleImputer(median)` + `StandardScaler()` to numeric features and `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` to categoricals, fitted **strictly on `X_train`**.

---

## 4. Leakage Audit (Section 16)

All three tasks assume a **booking-creation (pre-arrival) prediction point**. Attributes that reflect post-booking lifecycle updates, check-in events, or final outcomes are audited and removed per task:

| Source Variable | Task A (`ADR`) | Task B (`IsCanceled`) | Task C (Clustering) | Leakage Mechanism & Justification |
|---|---|---|---|---|
| `ReservationStatus` | **Dropped** | **Dropped** | **Dropped** | Direct 1-to-1 outcome proxy (`Check-Out` / `Canceled` / `No-Show`) set only after stay or cancellation. |
| `ReservationStatusDate` | **Dropped** | **Dropped** | **Dropped** | Final status timestamp; reveals whether status finalized before arrival (canceled) or post-checkout. |
| `AssignedRoomType` | **Dropped** | **Dropped** | **Dropped** | "Ultimately assigned" room at check-in; upgrades or differences vs. `ReservedRoomType` indirectly leak arrival and rate adjustments. |
| `BookingChanges` | **Dropped** | **Dropped** | **Dropped** | Accumulates over the booking lifecycle until check-in/cancellation rather than at booking creation. |
| `RequiredCarParkingSpaces` | **Dropped** | **Dropped** | **Dropped** | Allocated almost exclusively at arrival/check-in, creating strong indirect non-cancellation leakage. |
| `IsCanceled` | **Dropped** | **Target (`y`)** | **Dropped** | Post-booking outcome; unavailable when quoting `ADR` and strictly withheld from clustering and Optuna objectives. |
| `ADR` | **Target (`y`)** | **Kept** | **Kept** | Quoted daily rate is known at booking time and is a valid predictor of cancellation and customer segment. |
| `Agent` / `Company` | `HasAgent` / `HasCompany` | `HasAgent` / `HasCompany` | `HasAgent` / `HasCompany` | Nullable IDs converted to binary presence flags to avoid ID memorization. |

### Separation of Preprocessing, Dimensionality Reduction, Tuning, and Test Evaluation
- **Hold-out isolation:** `X_test, y_test` are split once (`test_size=0.2, random_state=42`) before any `ColumnTransformer`, `PCA`, `LDA`, or hyperparameter search runs.
- **In-fold pipelines:** In Task B, `PCA(n_components=0.95)` and `LinearDiscriminantAnalysis(n_components=1)` are placed inside `sklearn.pipeline.Pipeline`, so `cross_validate`, `GridSearchCV`, and `RandomizedSearchCV` refit them inside every CV fold without test leakage.
- **Legacy vs. Audited Preprocessing Observation:** Two legacy Random Forest regression scripts (`src/regression/baseline.py` and `src/regression/tuned.py`) use `src/preprocessing/preprocess.py`, which retains `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces`, and `ADR >= 5000` outliers. Our audit flagged this difference (`RandomForest_Tuned_LegacyPrep` achieved `Test RMSE = 15.6520`), and **final Task A model selection was restricted strictly to the leakage-audited `Preprocessing.py` models**.

---

## 5. Task A — Regression (`ADR`)

### 5.1 Experimental Setup & Hyperparameter Search Spaces
- **Validation:** 5-fold `KFold(shuffle=True, random_state=42)` on `X_train` (42,618 bookings after `ADR < 5000` filter; `10,655` test bookings).
- **Tuned Search Spaces & Best Configurations (`outputs/regression_best_params.json`):**
  - **Decision Tree (`DecisionTree_Tuned.py`, GridSearchCV refit on MSE):** `max_depth ∈ {10, 15, 20, None}`, `min_samples_split ∈ {2, 10, 20}`, `min_samples_leaf ∈ {1, 5, 10}` → **Best:** `{'max_depth': None, 'min_samples_leaf': 5, 'min_samples_split': 20}`.
  - **MLP Regressor (`NeuralNetRegTuned.py`, GridSearchCV refit on MSE):** `hidden_layer_sizes ∈ {(64,32), (128,64), (128,64,32)}`, `alpha ∈ {0.001, 0.01}`, `learning_rate_init ∈ {0.0005, 0.001}` → **Best:** `{'alpha': 0.01, 'hidden_layer_sizes': [128, 64, 32], 'learning_rate_init': 0.0005}`.
  - **Random Forest (`tuned.py`, LegacyPrep GridSearchCV on MAE):** `n_estimators ∈ {50, 100}`, `max_depth ∈ {10, 20, None}`, `min_samples_split ∈ {2, 5}` → **Best:** `{'max_depth': None, 'min_samples_split': 2, 'n_estimators': 100}`.

### 5.2 Regression Results (`outputs/regression_results.csv`)

| Model | Variant | Space | Preprocessing | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `LinearRegression_Baseline_Original` | Baseline | Original | `Preprocessing.py` | 19.6683 | 26.7334 | 0.5920 | 19.7410 | 27.3978 | 0.5808 |
| `LinearRegression_Baseline_PCA` | Baseline | PCA (36 comp, 99.1% var) | `Preprocessing.py` | 21.3944 | 29.3650 | 0.5078 | 21.4580 | 29.9036 | 0.5006 |
| `DecisionTree_Baseline_Original` | Baseline | Original | `Preprocessing.py` | 13.6636 | 24.5433 | 0.6560 | 13.2699 | 24.5561 | 0.6632 |
| `DecisionTree_Tuned_Original` | Tuned | Original | `Preprocessing.py` | 13.2135 | 21.3874 | 0.7389 | 12.8083 | 21.2606 | 0.7476 |
| `MLPRegressor_Baseline_Original` | Baseline | Original | `Preprocessing.py` | 13.6603 | 20.5099 | 0.7598 | 13.5303 | 20.6389 | **0.7621** |
| **`MLPRegressor_Tuned_Original`** | **Tuned** | **Original** | **`Preprocessing.py`** | **13.7188** | **20.4878** | **0.7604** | **13.6692** | **21.0000** | **0.7537** |
| `RandomForest_Baseline_LegacyPrep` | Baseline | Original | `preprocess.py` (Legacy) | 7.8154 | 26.6958 | 0.6974 | — | — | — |
| `RandomForest_Tuned_LegacyPrep` | Tuned | Original | `preprocess.py` (Legacy) | — | — | — | 7.1941 | 15.6520 | 0.8413 |

![Regression Model Comparison](outputs/regression/regression_comparison.png)
![Actual vs Predicted ADR](outputs/regression/regression_actual_vs_pred.png)

### 5.3 Regression Interpretation & Final Model Selection
- **Non-linearity matters:** `LinearRegression` reaches only `R² = 0.5808` because room rate pricing depends strongly on non-linear seasonal interactions (`ArrivalMonthNum × MarketSegment × ReservedRoomType × LeadTime`).
- **Tuning impact:** Regularizing `DecisionTreeRegressor` (`min_samples_leaf=5`, `min_samples_split=20`) reduces Test RMSE from `€24.56` to `€21.26` (`R²: 0.6632 → 0.7476`), eliminating deep-tree overfitting.
- **Selected Model (`outputs/regression_selected_model.json`):** **`MLPRegressor_Tuned_Original`** selected strictly by **lowest 5-fold CV RMSE (`€20.4878`, CV R² `0.7604`)** among leakage-audited `Preprocessing.py` models (final Test RMSE `€21.0000`, Test MAE `€13.6692`, Test R² `0.7537`).

---

## 6. Task B — Classification (`IsCanceled`)

### 6.1 Experimental Setup & Hyperparameter Search Spaces
- **Validation:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on `X_train` (`42,619` train, `10,655` test; `30.10%` positive cancellation rate).
- **Optimization Metric:** `f1` (balances precision and recall under moderate class imbalance).
- **Tuned Search Spaces & Best Configurations (`outputs/classification_best_params.json`):**
  - **Decision Tree (`RandomizedSearchCV`, `n_iter=20`, 5-fold):** `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `ccp_alpha`. Best Original: `criterion="entropy", max_depth=16, min_samples_split=2, min_samples_leaf=5, ccp_alpha=0.0`.
  - **Logistic Regression (`GridSearchCV`, 5-fold):** `C ∈ {0.01, 0.1, 1.0, 10.0}`, `class_weight ∈ {None, "balanced"}`. Best Original: `C=0.01, class_weight="balanced", penalty="l2", solver="lbfgs"`.
  - **Random Forest (`RandomizedSearchCV`, `n_iter=6`, 3-fold tune / 5-fold eval):** `n_estimators ∈ {50, 100, 150}`, `criterion`, `max_depth ∈ {10, 15, 20}`, `min_samples_split`, `min_samples_leaf`, `max_features`. Best Original: `n_estimators=100, criterion="entropy", max_depth=20, min_samples_split=2, min_samples_leaf=2, max_features="sqrt"`.

### 6.2 Full 18-Model Classification Comparison (`outputs/classification_results.csv`)

| Model | Space | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DecisionTree_Baseline_Original` | Original | 0.7491 | 0.5879 | 0.7069 | 0.7516 | 0.5839 | 0.6074 | 0.5954 | 0.7128 | 0.4754 | 0.571 |
| `DecisionTree_Baseline_PCA` | PCA (22) | 0.7150 | 0.5316 | 0.6654 | 0.7239 | 0.5406 | 0.5497 | 0.5451 | 0.6763 | 0.4348 | 1.765 |
| `DecisionTree_Baseline_LDA` | LDA (1) | 0.6821 | 0.4689 | 0.6210 | 0.6792 | 0.4670 | 0.4662 | 0.4666 | 0.6191 | 0.3795 | 0.467 |
| `DecisionTree_Tuned_Original` | Original | 0.7817 | 0.6079 | 0.8160 | 0.7840 | 0.6637 | 0.5722 | 0.6145 | 0.8230 | 0.6621 | 0.404 |
| `DecisionTree_Tuned_PCA` | PCA (22) | 0.7487 | 0.5584 | 0.7539 | 0.7472 | 0.5897 | 0.5260 | 0.5560 | 0.7571 | 0.5443 | 2.915 |
| `DecisionTree_Tuned_LDA` | LDA (1) | 0.7461 | 0.5817 | 0.7622 | 0.7513 | 0.5945 | 0.5463 | 0.5694 | 0.7575 | 0.5397 | 0.567 |
| `LogisticRegression_Baseline_Original` | Original | 0.7612 | 0.5136 | 0.7903 | 0.7616 | 0.6702 | 0.4094 | 0.5083 | 0.7864 | 0.6314 | 1.028 |
| `LogisticRegression_Baseline_PCA` | PCA (22) | 0.7512 | 0.4843 | 0.7745 | 0.7565 | 0.6624 | 0.3891 | 0.4903 | 0.7733 | 0.6045 | 0.182 |
| `LogisticRegression_Baseline_LDA` | LDA (1) | 0.7588 | 0.5095 | 0.7862 | 0.7590 | 0.6605 | 0.4100 | 0.5060 | 0.7833 | 0.6263 | 0.458 |
| `LogisticRegression_Tuned_Original` | Original | 0.7164 | 0.6055 | 0.7908 | 0.7200 | 0.5259 | **0.7081** | 0.6036 | 0.7885 | 0.6259 | 0.617 |
| `LogisticRegression_Tuned_PCA` | PCA (22) | 0.7036 | 0.5936 | 0.7755 | 0.7092 | 0.5124 | 0.7025 | 0.5926 | 0.7746 | 0.6052 | 0.193 |
| `LogisticRegression_Tuned_LDA` | LDA (1) | 0.7145 | 0.5983 | 0.7862 | 0.7196 | 0.5258 | 0.6969 | 0.5994 | 0.7833 | 0.6263 | 0.343 |
| **`RandomForest_Baseline_Original`** | **Original** | **0.8065** | **0.6439** | **0.8626** | **0.8093** | **0.7308** | **0.5800** | **0.6467** | **0.8643** | **0.7541** | **0.852** |
| `RandomForest_Baseline_PCA` | PCA (22) | 0.7904 | 0.6075 | 0.8368 | 0.7979 | 0.7225 | 0.5335 | 0.6138 | 0.8398 | 0.7112 | 1.684 |
| `RandomForest_Baseline_LDA` | LDA (1) | 0.6820 | 0.4694 | 0.7009 | 0.6773 | 0.4657 | 0.4680 | 0.4669 | 0.7014 | 0.4648 | 0.978 |
| `RandomForest_Tuned_Original` | Original | 0.8049 | 0.6327 | 0.8627 | 0.8074 | 0.7407 | 0.5566 | 0.6356 | 0.8620 | 0.7510 | 3.739 |
| `RandomForest_Tuned_PCA` | PCA (22) | 0.7931 | 0.6100 | 0.8404 | 0.7992 | 0.7313 | 0.5363 | 0.6188 | 0.8434 | 0.7191 | 21.963 |
| `RandomForest_Tuned_LDA` | LDA (1) | 0.7595 | 0.5328 | 0.7828 | 0.7568 | 0.6387 | 0.4459 | 0.5252 | 0.7808 | 0.6258 | 3.276 |

![Classification Comparison](outputs/classification/classification_comparison.png)
![ROC Curves](outputs/classification/roc_curves.png)

### 6.3 Classification Interpretation, Confusion Matrix & Final Model Selection
- **Tuning insights:**
  - **Logistic Regression:** Adding `class_weight="balanced"` during F1 tuning increased Test Recall from `0.4094` to `0.7081` and Test F1 from `0.5083` to `0.6036`.
  - **Decision Tree:** Pruning (`max_depth=16, min_samples_leaf=5, criterion="entropy"`) boosted Test ROC-AUC from `0.7128` to `0.8230` and Test F1 from `0.5954` to `0.6145`.
  - **Random Forest:** Baseline unpruned trees (`max_depth=None`) achieved slightly higher CV F1 (`0.6439` vs. `0.6327` when `max_depth` was capped at `20` in the tuned grid), while Tuned achieved slightly higher Test Precision (`0.7407` vs. `0.7308`).
- **Selected Model (`outputs/classification_selected_model.json`):** **`RandomForest_Baseline_Original`** selected strictly by **highest 5-fold CV F1-score (`0.6439`, CV ROC-AUC `0.8626`)**:
  - **Test Metrics:** Accuracy `0.8093`, Precision `0.7308`, Recall `0.5800`, F1 `0.6467`, ROC-AUC `0.8643`, PR-AUC `0.7541`.
  - **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[6763, 685], [1347, 1860]]`.

---

## 7. Dimensionality Reduction: PCA and LDA (Section 9)

- **PCA Variance Retention:**
  - **Classification:** `PCA(n_components=0.95)` reduced the `66`-dimensional one-hot/scaled feature matrix to **`22` principal components** explaining **`95.12%`** of total variance (`outputs/pca_explained_variance.png`).
  - **Regression:** `PCA(n_components=0.99)` reduced `66` features to **`36` components** explaining **`99.10%`** of total variance.
- **LDA Dimensionality:** For binary target `IsCanceled` (2 classes), `LinearDiscriminantAnalysis` projects onto at most $C - 1 = 1$ linear discriminant component.

![PCA Cumulative Explained Variance](outputs/pca_explained_variance.png)

### Feature-Space Takeaways
1. **Original Space vs. PCA:** In all three classification families and Linear Regression, **Original features outperformed PCA** (e.g., `RandomForest` Test F1: `0.6467` Original vs. `0.6138` PCA; `LinearRegression` Test R²: `0.5808` Original vs. `0.5006` PCA), because orthogonal PCA projections mix sparse categorical booking indicators (`DepositType`, `MarketSegment`, `Country`) and dilute axis-aligned splits for tree models. However, PCA still cut Logistic Regression training time roughly `5×` (`1.03s → 0.18s`) with only a modest drop in ROC-AUC (`0.7864 → 0.7733`).
2. **Original & PCA vs. LDA:** Linear models (`LogisticRegression_Baseline_LDA` Test ROC-AUC `0.7833`) matched Original linear performance (`0.7864`) using just **1 discriminant axis** because LDA already finds the optimal linear class-separating projection. Conversely, tree models degraded under 1D LDA (`RandomForest_Baseline_LDA` Test F1 `0.4669`) because trees cannot exploit multi-feature interactions once collapsed to 1D.

---

## 8. Task C — Unsupervised Clustering & Interpretation

### 8.1 Leakage-Free Feature Space & Experimental Protocol
- Strictly uses **18 pre-arrival/profile attributes**: `LeadTime`, `TotalNights`, `TotalGuests`, `ADR`, `TotalOfSpecialRequests`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `DaysInWaitingList`, `ArrivalMonthNum`, `HasAgent`, `HasCompany`, `MarketSegment`, `DistributionChannel`, `CustomerType`, `DepositType`, `Meal`, `ReservedRoomType`.
- `IsCanceled` and all post-booking columns are completely excluded from clustering and Optuna objectives.
- **Full vs. Stratified Sampling:** `KMeans` and `GMM` run on the full cleaned dataset (`53,273` / `53,274` rows). `Agglomerative` and `DBSCAN` use a documented stratified `10,000`-row sample stratified by `MarketSegment` (`random_state=42`) because $O(n^2)$ pairwise distance matrices exceed practical memory on 53k+ rows.
- **Empirical `k` Selection:** Instead of guessing `k`, `baseline_manual_kmeans.py` sweeps `k = 2..10`, `GMM.py` sweeps `k = 2..8`, `AggHier.py` sweeps `k = 2..8` (plus Ward dendrogram), `DBSCAN.py` sweeps `(eps, min_samples)`, and Optuna optimizes each algorithm systematically.

### 8.2 Clustering Results (`outputs/clustering_results.csv` & `outputs/clustering_best_params.json`)

| Algorithm | Variant | Sample Size | Clusters | Noise % | Silhouette (↑) | Davies–Bouldin (↓) | Best Parameters |
|---|---|---:|---:|---:|---:|---:|---|
| `KMeans` | Baseline (`k=2..10` sweep) | 53,273 | 2 | 0.00% | 0.5170 | 1.2684 | `n_clusters=2, n_init=10` |
| `KMeans` | Tuned (Optuna, 20 trials) | 53,273 | 2 | 0.00% | 0.5170 | 1.2684 | `n_clusters=2, n_init=10` |
| `GMM` | Baseline (`k=2..8` sweep) | 53,274 | 2 | 0.00% | 0.4381 | 1.8174 | `n_components=2, covariance_type="full"` |
| **`GMM`** | **Tuned (Optuna, 40 trials)** | **53,274** | **2** | **0.00%** | **0.5238** | **1.2111** | `n_components=2, covariance_type="tied", reg_covar=2.57e-5, n_init=3` |
| `Agglomerative` | Baseline (Ward `k=2..8`) | 10,000 | 2 | 0.00% | 0.4292 | 1.7079 | `n_clusters=2, linkage="ward", metric="euclidean"` |
| `Agglomerative` | Tuned (Optuna, 20 trials) | 10,000 | 2 | 0.00% | 0.8652 | 0.6430 | `n_clusters=2, linkage="average", metric="euclidean"` |
| `DBSCAN` | Baseline (Grid search) | 10,000 | 4 | 1.64% | 0.4440 | 0.8711 | `eps=3.5, min_samples=20` |
| `DBSCAN` | Tuned (Optuna, 25 trials) | 10,000 | 2 | 4.19% | 0.6106 | 0.6151 | `metric="manhattan", min_samples=20, eps=4.872` |

![Clustering Comparison](outputs/clustering/clustering_comparison.png)
![KMeans Optuna Trials](outputs/clustering/kmeans_elbow_silhouette.png)
![GMM Optuna Trials](outputs/clustering/gmm_k_selection.png)
![Ward Dendrogram](outputs/clustering/dendrogram_ward.png)
![2D PCA Clusters](outputs/clustering/clustering_pca_2d.png)

### 8.3 Cluster Interpretation Profiles (`outputs/clustering_profiles.csv`)

Across **K-Means (Tuned)**, **GMM (Tuned)**, and **DBSCAN (Tuned)**, the unsupervised algorithms consistently discover **two clear, actionable hotel customer segments**:

| Segment | Algorithm Shares | Lead Time | Nights | Guests | ADR | Repeat Guest Rate | Dominant Profile |
|---|---|---:|---:|---:|---:|---:|---|
| **Segment A: Corporate / Repeat Short-Stay Travelers** | K-Means `5.65%` (`3,010`), GMM `5.25%` (`2,797`), DBSCAN `1.33%` | `8.4–23.6d` | `1.6–2.0` | `1.05–1.24` | `€73.9–77.3` | `41%–100%` | `Corporate`, `Transient`, `No Deposit` — solo business travelers booking short-notice stays at negotiated corporate rates. |
| **Segment B: Online TA Leisure Guests** | K-Means `94.35%` (`50,263`), GMM `94.75%` (`50,477`), DBSCAN `94.48%` | `79.4–81.1d` | `3.15–3.21` | `2.04–2.07` | `€113.2–113.3` | `0%–1%` | `Online TA`, `Transient`, `No Deposit` — leisure couples/groups booking well in advance with higher ADR and more special requests (`0.71–0.73`). |
| **DBSCAN Noise (`-1`) & Agglomerative Outlier Split** | DBSCAN Noise `4.19%` (`419`), Agglomerative C0 `0.13%` (`13`) | `33.4–73.7d` | `2.2–3.9` | `1.38–1.89` | `€64.5–90.1` | `41%–92%` | High-previous-cancellation (`0.56–8.31`) or atypical Direct/Corporate edge records; explains why `average` linkage Agglomerative achieved `Sil = 0.8652` by isolating 13 extreme rows while **GMM (Tuned)** (`Sil = 0.5238`, `DBI = 1.2111`) is selected as the **best balanced full-dataset clustering model**. |

---

## 9. End-to-End Application, Saved Artifacts & Reproducibility

### 9.1 Application Architecture
- **Streamlit GUI (`app.py`):** 8-view dashboard (`1. Overview & EDA`, `2. Task A — Regression`, `3. Task B — Classification`, `4. Task C — Clustering`, `5. PCA & LDA Comparison`, `6. Live Inference (Predict)` with `★ BEST` markers and presets, `7. Leakage Audit & Integrity`, `8. Train & Manage Artifacts`).
- **CLI Runner (`main.py`):** Supports `--task all|eda|regression|classification|clustering|predict`.
- **Saved-Artifact Inference (`src/inference/predictor.py`):** Loads `.joblib` bundles (fitted `ColumnTransformer` + model + `top_countries` metadata) from `artifacts/` without retraining on startup. Out-of-sample cluster prediction is supported across all 4 clustering families (including `AgglomerativePredictor` via $k$-NN over the fitted sample and `DBSCANPredictor` via core-sample $\varepsilon$-radius matching).
- **Automated Verification (`tests/test_end_to_end.py`):** Verifies zero leakage columns in preprocessors, presence of required outputs, and end-to-end saved-artifact inference across Regression, Classification, and Clustering (`3/3` tests passing).

### 9.2 Exact Reproduction Commands
```bash
pip install -r requirements.txt
python main.py --task all                 # Regenerates all artifacts/, outputs/, and figures
python -m streamlit run app.py            # Launches the interactive GUI
python main.py --task predict             # Runs CLI inference from saved artifacts
python -m unittest discover -s tests -v   # Runs automated verification tests
```
*(Per submission guidelines, `artifacts/` and `*.joblib` are excluded from the repository/submission ZIP and regenerated locally via `python main.py --task all`.)*
