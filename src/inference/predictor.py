"""Saved-artifact inference module for Regression (ADR), Classification (IsCanceled), and Clustering.

Loads pre-fitted preprocessors and trained models from artifacts/ without
ever retraining at startup, and applies the exact pre-arrival feature
engineering used during training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

DEFAULT_TOP_COUNTRIES = [
    "AUT", "BEL", "BRA", "CHE", "CHN", "DEU", "ESP", "FRA",
    "GBR", "IRL", "ITA", "NLD", "PRT", "SWE", "USA",
]


def _load_top_countries(artifact: dict, artifact_dir: Path) -> list[str]:
    if "top_countries" in artifact and artifact["top_countries"]:
        return list(artifact["top_countries"])
    meta_path = artifact_dir / "classification_metadata.joblib"
    if meta_path.exists():
        meta = joblib.load(meta_path)
        if "top_countries" in meta:
            return list(meta["top_countries"])
    eda_path = Path("outputs") / "eda_summary.json"
    if eda_path.exists():
        with open(eda_path) as f:
            data = json.load(f)
        if "top_15_countries" in data:
            return list(data["top_15_countries"])
    return DEFAULT_TOP_COUNTRIES


def prepare_booking_dataframe(booking: dict[str, Any], top_countries: list[str]) -> pd.DataFrame:
    """Apply exact general_preprocessing() feature engineering to a single booking dict."""
    row = dict(booking)

    # Month mapping (preserve ArrivalDateMonth for legacy preprocessors if needed)
    if "ArrivalMonthNum" not in row:
        month_val = row.get("ArrivalDateMonth", "July")
        if isinstance(month_val, (int, float)):
            row["ArrivalMonthNum"] = int(month_val)
        else:
            row["ArrivalMonthNum"] = MONTH_MAP.get(str(month_val).strip(), 7)
    row.setdefault("ArrivalDateMonth", "July")

    weekend = int(row.get("StaysInWeekendNights", 0))
    weekday = int(row.get("StaysInWeekNights", 2))
    adults = int(row.get("Adults", 2))
    children = float(row.get("Children", 0))
    babies = int(row.get("Babies", 0))

    row.setdefault("TotalNights", weekend + weekday)
    row.setdefault("TotalGuests", adults + children + babies)
    row.setdefault("AssignedRoomType", row.get("ReservedRoomType", "A"))
    row.setdefault("BookingChanges", 0)
    row.setdefault("RequiredCarParkingSpaces", 0)

    if "HasAgent" not in row:
        agent_val = row.get("Agent", None)
        row["HasAgent"] = 0 if agent_val in (None, "", "NULL", 0, False) else 1
    if "HasCompany" not in row:
        comp_val = row.get("Company", None)
        row["HasCompany"] = 0 if comp_val in (None, "", "NULL", 0, False) else 1

    country = str(row.get("Country", "PRT")).strip() or "Unknown"
    row["Country"] = country if country in top_countries else "Other"

    return pd.DataFrame([row])


def _align_to_preprocessor(df_row: pd.DataFrame, preprocessor) -> pd.DataFrame:
    expected_cols = list(preprocessor.feature_names_in_)
    aligned = df_row.copy()
    for col in expected_cols:
        if col not in aligned.columns:
            aligned[col] = np.nan
    return aligned[expected_cols]


def list_artifacts(artifact_dir: str = "artifacts") -> dict[str, list[str]]:
    """Return available .joblib artifact filenames grouped by task."""
    art_path = Path(artifact_dir)
    if not art_path.exists():
        return {"regression": [], "classification": [], "clustering": []}

    files = sorted(p.name for p in art_path.glob("*.joblib"))
    reg = [f for f in files if f.startswith("reg_")]
    clf = [f for f in files if f.startswith(("dt_", "lr_", "rf_")) and not f.startswith("reg_")]
    clu = [f for f in files if f.startswith("cluster_")]
    return {"regression": reg, "classification": clf, "clustering": clu}


def get_selected_artifact_name(task: str, output_dir: str = "outputs", artifact_dir: str = "artifacts") -> str | None:
    """Resolve the selected model artifact filename for a task."""
    out_path = Path(output_dir)
    sel_file = out_path / f"{task}_selected_model.json"
    if sel_file.exists():
        with open(sel_file) as f:
            info = json.load(f)
        cand = info.get("artifact_file")
        if cand and (Path(artifact_dir) / cand).exists():
            return cand

    avail = list_artifacts(artifact_dir).get(task, [])
    if task == "clustering":
        if "cluster_kmeans_tuned_artifact.joblib" in avail:
            return "cluster_kmeans_tuned_artifact.joblib"
    return avail[0] if avail else None


def predict_regression(
    booking: dict[str, Any],
    artifact_name: str | None = None,
    artifact_dir: str = "artifacts",
    output_dir: str = "outputs",
) -> dict[str, Any]:
    """Predict ADR (Average Daily Rate) using a saved regression artifact."""
    art_path = Path(artifact_dir)
    fname = artifact_name or get_selected_artifact_name("regression", output_dir, artifact_dir)
    if not fname:
        raise FileNotFoundError("No regression artifacts found in artifacts/. Run regression training first.")

    bundle = joblib.load(art_path / fname)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    top_countries = _load_top_countries(bundle, art_path)

    df_row = prepare_booking_dataframe(booking, top_countries)
    X_in = _align_to_preprocessor(df_row, preprocessor)
    X_proc = preprocessor.transform(X_in)
    pred_adr = float(model.predict(X_proc)[0])

    return {
        "predicted_adr": round(max(0.0, pred_adr), 2),
        "raw_prediction": round(pred_adr, 4),
        "artifact_used": fname,
    }


def predict_classification(
    booking: dict[str, Any],
    artifact_name: str | None = None,
    artifact_dir: str = "artifacts",
    output_dir: str = "outputs",
) -> dict[str, Any]:
    """Predict IsCanceled and cancellation probability using a saved classification artifact."""
    art_path = Path(artifact_dir)
    fname = artifact_name or get_selected_artifact_name("classification", output_dir, artifact_dir)
    if not fname:
        raise FileNotFoundError("No classification artifacts found in artifacts/. Run classification training first.")

    bundle = joblib.load(art_path / fname)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    top_countries = _load_top_countries(bundle, art_path)

    df_row = prepare_booking_dataframe(booking, top_countries)
    X_in = _align_to_preprocessor(df_row, preprocessor)
    X_proc = preprocessor.transform(X_in)

    pred_class = int(model.predict(X_proc)[0])
    cancel_prob = None
    if hasattr(model, "predict_proba"):
        cancel_prob = float(model.predict_proba(X_proc)[0, 1])

    return {
        "predicted_is_canceled": pred_class,
        "prediction_label": "Canceled" if pred_class == 1 else "Not Canceled",
        "cancellation_probability": round(cancel_prob, 4) if cancel_prob is not None else None,
        "artifact_used": fname,
    }


def predict_cluster(
    booking: dict[str, Any],
    artifact_name: str | None = None,
    artifact_dir: str = "artifacts",
    output_dir: str = "outputs",
) -> dict[str, Any]:
    """Assign a new booking to a customer/booking cluster (KMeans or GMM artifact)."""
    art_path = Path(artifact_dir)
    fname = artifact_name or get_selected_artifact_name("clustering", output_dir, artifact_dir)
    if not fname:
        raise FileNotFoundError("No clustering artifacts found in artifacts/. Run clustering first.")

    bundle = joblib.load(art_path / fname)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    top_countries = _load_top_countries(bundle, art_path)

    df_row = prepare_booking_dataframe(booking, top_countries)
    X_in = _align_to_preprocessor(df_row, preprocessor)
    X_proc = preprocessor.transform(X_in)

    cluster_id = int(model.predict(X_proc)[0])
    probs = None
    if hasattr(model, "predict_proba"):
        probs = [round(float(p), 4) for p in model.predict_proba(X_proc)[0]]

    return {
        "cluster_id": cluster_id,
        "cluster_label": "Noise (-1)" if cluster_id == -1 else f"Cluster {cluster_id}",
        "cluster_probabilities": probs,
        "artifact_used": fname,
    }
