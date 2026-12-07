from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SRC_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = SRC_DIR / "data" / "H2.csv"

def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:

    """Build a ColumnTransformer that scales numeric features and one-hot encodes categoricals."""

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
   
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    
    )
def general_preprocessing(csv_path: str) -> pd.DataFrame:
    
    """
    Shared data-quality cleaning ONLY (no task-specific leakage drops).
    Leaves all candidate columns intact so each task can apply its own
    leakage rules without affecting the other tasks.
    
    """
    df = pd.read_csv(DATA_PATH, na_values=["NULL", "       NULL", ""])

    # Strip padded whitespace from string columns
    obj_cols = df.select_dtypes(include="object").columns
    df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())

    # Remove exact duplicate records
    df = df.drop_duplicates().reset_index(drop=True)

    # Remove invalid bookings (0 guests or negative ADR)
    total_guests = df["Adults"].fillna(0) + df["Children"].fillna(0) + df["Babies"].fillna(0)
    df = df[(total_guests > 0) & (df["ADR"] >= 0)].copy()

    # Convert nullable ID columns to presence flags instead of numeric IDs
    df["HasAgent"] = df["Agent"].notna().astype(int)
    df["HasCompany"] = df["Company"].notna().astype(int)
    df = df.drop(columns=["Agent", "Company"])

    # Impute small missing counts and cap Country cardinality
    df["Children"] = df["Children"].fillna(0)
    df["Country"] = df["Country"].fillna("Unknown")
    top_countries = df["Country"].value_counts().nlargest(15).index
    df["Country"] = df["Country"].where(df["Country"].isin(top_countries), "Other")

    # Shared pre-arrival feature engineering
    month_map = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }
    df["ArrivalMonthNum"] = df["ArrivalDateMonth"].map(month_map)

    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df = df.drop(columns=["ArrivalDateMonth"])
    return df

def preprocess_regression(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):

    """
    Task A (Target: ADR) — Regression preprocessing with task-specific leakage removal.
    Leakage & timing decisions:
    - ReservationStatus, ReservationStatusDate, IsCanceled: Post-booking outcomes
      determined after ADR is set (direct/indirect outcome leakage).
    - AssignedRoomType: "Ultimately assigned" room (may reflect check-in upgrades/rate
      adjustments after booking); keep ReservedRoomType instead.
    - BookingChanges: Accumulates up to check-in/cancellation (lifecycle-dependent).
    - RequiredCarParkingSpaces: Typically allocated at arrival/check-in (post-booking).
    """

    reg_df = df[df["ADR"] < 5000].copy() 

    leakage_cols = [
        "ReservationStatus",
        "ReservationStatusDate",
        "IsCanceled",
        "AssignedRoomType",
        "BookingChanges",
        "RequiredCarParkingSpaces",
    ]

    drop_cols = ["ADR"] + [c for c in leakage_cols if c in reg_df.columns]
    X = reg_df.drop(columns=drop_cols)
    y = reg_df["ADR"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = _build_preprocessor(X_train)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor

def preprocess_classification(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):

    """
    Task B (Target: IsCanceled) — Classification preprocessing with task-specific leakage removal.
    Leakage & timing decisions:
    - ReservationStatus: Direct 1-to-1 proxy for IsCanceled (Canceled/No-Show vs Check-Out).
    - ReservationStatusDate: Date final status was set; reveals whether status finalized
      before arrival (canceled) or after arrival (checked out).
    - AssignedRoomType: "Ultimately assigned" room; reassignments occur at/near check-in,
      so differences from ReservedRoomType indirectly leak non-cancellation.
    - BookingChanges: Accumulates across the booking lifecycle until check-in or cancellation.
    - RequiredCarParkingSpaces: Allocated almost exclusively to guests who arrive/check in,
      acting as an indirect post-booking outcome proxy.
    - ADR is KEPT here (known at booking time, valid predictor for cancellation).
    """

    leakage_cols = [
        "ReservationStatus",
        "ReservationStatusDate",
        "AssignedRoomType",
        "BookingChanges",
        "RequiredCarParkingSpaces",
    ]

    drop_cols = ["IsCanceled"] + [c for c in leakage_cols if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["IsCanceled"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor = _build_preprocessor(X_train)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor

def preprocess_clustering(df: pd.DataFrame, selected_features: list[str] | None = None):

    """
    Task C (Unsupervised) — Clustering preprocessing audited for outcome/future leakage.
    Leakage & timing decisions:
    - Strictly excludes all final-outcome and lifecycle-end attributes:
      IsCanceled, ReservationStatus, ReservationStatusDate, AssignedRoomType,
      BookingChanges, RequiredCarParkingSpaces.
    - Uses only booking-time and customer-profile attributes so discovered segments
      reflect natural customer/booking patterns rather than outcomes.
    """

    default_features = [
        "LeadTime",
        "TotalNights",
        "TotalGuests",
        "ADR",
        "TotalOfSpecialRequests",
        "IsRepeatedGuest",
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
        "DaysInWaitingList",
        "ArrivalMonthNum",
        "HasAgent",
        "HasCompany",
        "MarketSegment",
        "DistributionChannel",
        "CustomerType",
        "DepositType",
        "Meal",
        "ReservedRoomType",
    ]

    forbidden_leakage = {
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
        "AssignedRoomType",
        "BookingChanges",
        "RequiredCarParkingSpaces",
    }

    features = selected_features if selected_features is not None else default_features
    features = [f for f in features if f not in forbidden_leakage and f in df.columns]
    X_cluster = df[features].copy()
    preprocessor = _build_preprocessor(X_cluster)
    X_cluster_proc = preprocessor.fit_transform(X_cluster)

    return X_cluster_proc, preprocessor, X_cluster


def apply_pca(X_train, X_test=None, n_components: float | int = 0.95, random_state: int = 42):

    """Fit PCA on X_train and transform X_train (and X_test if provided)."""

    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train)

    if X_test is not None:
        X_test_pca = pca.transform(X_test)
        return X_train_pca, X_test_pca, pca
    
    return X_train_pca, pca


def apply_lda(X_train, y_train, X_test=None, n_components: int | None = None):

    """
    Fit supervised LDA on (X_train, y_train) and transform X_train (and X_test if provided).
    Note: For binary classification (IsCanceled), n_components can be at most 1.
    """

    lda = LinearDiscriminantAnalysis(n_components=n_components)
    X_train_lda = lda.fit_transform(X_train, y_train)

    if X_test is not None:
        X_test_lda = lda.transform(X_test)
        return X_train_lda, X_test_lda, lda
    
    return X_train_lda, lda