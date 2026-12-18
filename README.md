# CSE382 — City Hotel (H2) End-to-End Machine Learning System

An end-to-end machine learning application built on the **City Hotel (`H2.csv`)** booking demand dataset (79,330 raw records, 31 source variables) covering **Exploratory Data Analysis (EDA)**, **Task A: ADR Regression**, **Task B: IsCanceled Classification**, **Task C: Unsupervised Customer Segmentation (Clustering)**, **PCA & LDA dimensionality reduction**, **Hyperparameter Optimization**, **Leakage Auditing**, **Saved Inference Artifacts**, and an interactive **Streamlit GUI** (`app.py`) + **CLI** (`main.py`).

- **GitHub Repository:** https://github.com/Kareem4805Adel/CSE382-ML
- **Latest Code Commit SHA:** `9ee840911818cfe1d4ef9ee4697614394b29ddf6` *(update after final commit/push if submitting ZIP)*
- **Project Report:** [REPORT.md](REPORT.md), [CSE382_Final_Project_Report.pdf](CSE382_Final_Project_Report.pdf), and [CSE382_Final_Project_Report.docx](CSE382_Final_Project_Report.docx)

---

## 1. Environment Setup

Requires **Python 3.10+** (verified on Python 3.14).

```bash
# 1. Clone repository
git clone https://github.com/Kareem4805Adel/CSE382-ML.git
cd CSE382-ML

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

Make sure `H2.csv` is present at `src/data/H2.csv` (79,330 rows, 31 columns).

---

## 2. Exact Run Commands

### A. Generate All Trained Models, Artifacts, Tables, and Figures
Per project submission rules, serialized `.joblib` artifacts are excluded from the repository/ZIP and must be generated locally before launching inference:

```bash
python main.py --task all
```

Or run individual stages:
```bash
python main.py --task eda
python main.py --task regression
python main.py --task classification
python main.py --task clustering
```

### B. Launch the Interactive GUI (Streamlit Web Application)
```bash
python -m streamlit run app.py
```

The GUI provides 8 views:
1. **Overview & EDA:** Dataset dimensions, missing values, duplicates, skewness, categorical cardinality, and exploratory charts.
2. **Task A — Regression (`ADR`):** Model comparison (Baseline vs. Tuned, Original vs. PCA), selected model banner, residual & actual-vs-predicted plots, and best hyperparameters.
3. **Task B — Classification (`IsCanceled`):** 18-row comparison (Decision Tree, Logistic Regression, Random Forest × Baseline/Tuned × Original/PCA/LDA), confusion matrix inspector, ROC curves, and PCA explained variance.
4. **Task C — Clustering:** Baseline vs. Optuna-tuned K-Means, GMM, Agglomerative Hierarchical Clustering, and DBSCAN; elbow/silhouette/DBI curves, Ward dendrogram, 2D PCA cluster projections, and cluster profiles.
5. **PCA & LDA Comparison:** Dedicated Section 9 comparison of Original vs. PCA vs. LDA feature spaces for Regression and Classification.
6. **Live Inference (Predict):** Loads saved `.joblib` artifacts from `artifacts/` (never retrains at startup) to predict `ADR`, `IsCanceled` probability, and customer cluster segment for any booking.
7. **Leakage Audit & Integrity:** Full column-by-column justification and validation separation summary.
8. **Train & Manage Artifacts:** Trigger full or per-task retraining and inspect local `.joblib` files.

### C. Run CLI Inference (from Saved Artifacts)
```bash
python main.py --task predict --lead-time 45 --adr 120 --deposit-type "No Deposit"
```

### D. Run Verification Tests
```bash
python -m unittest discover -s tests -v
```

---

## 3. Repository Structure

```text
CSE382-ML/
├── README.md
├── requirements.txt
├── main.py                              # Unified CLI runner (all / eda / regression / classification / clustering / predict)
├── app.py                               # Streamlit GUI application
├── src/
│   ├── data/
│   │   ├── H2.csv                       # City Hotel dataset (79,330 rows, 31 source columns)
│   │   └── eda.py                       # EDA metrics, summaries, and figures
│   ├── preprocessing/
│   │   ├── Preprocessing.py             # Shared cleaning + leakage-audited Regression/Classification/Clustering preprocessors + PCA/LDA
│   │   └── preprocess.py                # Legacy preprocessing helper
│   ├── regression/
│   │   ├── regression_pipeline.py       # Unified Task A pipeline (Linear/Ridge, DecisionTree, RandomForest, MLP; Baseline/Tuned; Original/PCA)
│   │   └── ...                          # Individual regression experiment scripts
│   ├── classification/
│   │   ├── classification_pipeline.py   # Unified Task B pipeline wrapper + plots/confusion matrices
│   │   ├── Decision_Tree/               # dt_baseline.py, dt_tuned.py
│   │   ├── Logistic_Regression/         # baseline.py, tuned_logistic_regression.py
│   │   └── Random_Forest/               # rf_baseline.py, rf_tuned.py
│   ├── clustering/
│   │   ├── clustering_pipeline.py       # Unified Task C pipeline (KMeans, GMM, Agglomerative, DBSCAN; Baseline vs Optuna)
│   │   └── ...                          # Individual clustering scripts
│   └── inference/
│       └── predictor.py                 # Saved-artifact inference for Regression, Classification, and Clustering
├── artifacts/                           # Local saved .joblib pipelines & preprocessors (gitignored)
├── outputs/                             # Evaluation CSVs, best_params JSONs, and figures
└── tests/
    └── test_end_to_end.py               # Automated leakage, artifact, and inference tests
```

---

## 4. Preprocessing & Leakage Audit Summary

- **Prediction Point:** Booking creation (pre-arrival).
- **Shared Cleaning (`general_preprocessing`):** Strips string whitespace, removes 25,902 exact duplicates, drops invalid records (`total_guests <= 0` or `ADR < 0`), maps `Agent`/`Company` IDs to binary flags (`HasAgent`, `HasCompany`), caps `Country` to top 15 + `Other`, and derives `ArrivalMonthNum`, `TotalNights`, and `TotalGuests`.
- **Excluded Post-Booking / Leakage Columns:**
  - `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces`: excluded across **all three tasks** because they reflect post-booking lifecycle updates, check-in assignments, or final outcomes.
  - `IsCanceled`: target for Task B; excluded as leakage from Task A (Regression) and withheld from Task C (Clustering & Optuna objectives).
  - `ADR`: target for Task A (with `ADR < 5000` extreme-outlier filter); retained as a valid booking-time predictor for Task B and feature for Task C.
- **Validation Protocol:** 80/20 hold-out train/test split (`random_state=42`, stratified for classification) performed **before** fitting `ColumnTransformer`, `PCA`, `LDA`, or hyperparameter search. Model selection uses 5-fold cross-validation metrics strictly (`cv_rmse` for Regression, `cv_f1_mean` for Classification).
