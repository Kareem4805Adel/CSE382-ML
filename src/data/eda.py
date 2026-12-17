"""Exploratory Data Analysis (EDA) module for City Hotel (H2.csv).

Computes dataset quality metrics (dimensions, missing values, duplicates,
invalid records, skewness, category cardinalities) and generates exploratory
figures in outputs/eda/ without touching any test labels for modeling.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing.Preprocessing import DATA_PATH, general_preprocessing


def run_eda(output_dir: str = "outputs") -> dict:
    """Run full EDA on H2.csv, save tables/JSON/plots, and return summary dict."""
    out_path = Path(output_dir)
    eda_fig_dir = out_path / "eda"
    eda_fig_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(DATA_PATH, na_values=["NULL", "       NULL", ""])
    clean_df = general_preprocessing()

    # Raw data quality audit
    raw_nulls = raw_df.isna().sum()
    missing_dict = {col: int(cnt) for col, cnt in raw_nulls.items() if cnt > 0}

    obj_cols = raw_df.select_dtypes(include="object").columns
    raw_stripped = raw_df.copy()
    raw_stripped[obj_cols] = raw_stripped[obj_cols].apply(lambda s: s.str.strip())
    exact_duplicates = int(raw_stripped.duplicated().sum())

    total_guests_raw = (
        raw_df["Adults"].fillna(0) + raw_df["Children"].fillna(0) + raw_df["Babies"].fillna(0)
    )
    zero_guest_rows = int((total_guests_raw <= 0).sum())
    negative_adr_rows = int((raw_df["ADR"] < 0).sum())
    extreme_adr_rows = int((raw_df["ADR"] >= 5000).sum())

    # Numeric summary on cleaned data
    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()
    num_stats = clean_df[numeric_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    num_stats["skewness"] = clean_df[numeric_cols].skew()
    num_stats = num_stats.round(4)
    num_stats.to_csv(out_path / "eda_numeric_summary.csv")

    # Categorical summary on raw/cleaned data
    cat_cols = [
        "Meal", "Country", "MarketSegment", "DistributionChannel",
        "ReservedRoomType", "AssignedRoomType", "DepositType",
        "CustomerType", "ReservationStatus",
    ]
    cat_rows = []
    for col in cat_cols:
        if col in clean_df.columns:
            vc = clean_df[col].value_counts()
            cat_rows.append({
                "column": col,
                "unique_values_cleaned": int(clean_df[col].nunique()),
                "unique_values_raw": int(raw_stripped[col].nunique(dropna=True)) if col in raw_stripped.columns else None,
                "top_category": str(vc.index[0]),
                "top_count": int(vc.iloc[0]),
                "top_pct": round(float(vc.iloc[0] / len(clean_df) * 100), 2),
            })
    cat_summary_df = pd.DataFrame(cat_rows)
    cat_summary_df.to_csv(out_path / "eda_categorical_summary.csv", index=False)

    # Top 15 countries list (reused by inference to mirror general_preprocessing)
    raw_no_dup = raw_stripped.drop_duplicates()
    raw_valid = raw_no_dup[
        ((raw_no_dup["Adults"].fillna(0) + raw_no_dup["Children"].fillna(0) + raw_no_dup["Babies"].fillna(0)) > 0)
        & (raw_no_dup["ADR"] >= 0)
    ]
    top_countries = (
        raw_valid["Country"].fillna("Unknown").value_counts().nlargest(15).index.tolist()
    )

    summary = {
        "raw_rows": int(raw_df.shape[0]),
        "raw_columns": int(raw_df.shape[1]),
        "exact_duplicates_removed": exact_duplicates,
        "zero_guest_rows_removed": zero_guest_rows,
        "negative_adr_rows_removed": negative_adr_rows,
        "extreme_adr_ge_5000_in_clean": extreme_adr_rows,
        "cleaned_rows": int(clean_df.shape[0]),
        "cleaned_columns": int(clean_df.shape[1]),
        "missing_values_raw": missing_dict,
        "cancel_rate_raw": round(float(raw_df["IsCanceled"].mean()), 4),
        "cancel_rate_cleaned": round(float(clean_df["IsCanceled"].mean()), 4),
        "adr_mean_cleaned": round(float(clean_df["ADR"].mean()), 2),
        "adr_median_cleaned": round(float(clean_df["ADR"].median()), 2),
        "adr_max_cleaned": round(float(clean_df["ADR"].max()), 2),
        "top_15_countries": top_countries,
    }

    with open(out_path / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Generate EDA Figures
    _plot_adr_distribution(clean_df, eda_fig_dir / "adr_distribution.png")
    _plot_cancellation_balance(clean_df, eda_fig_dir / "cancellation_balance.png")
    _plot_market_segment(clean_df, eda_fig_dir / "market_segment_cancel.png")
    _plot_monthly_demand_adr(clean_df, eda_fig_dir / "monthly_demand_adr.png")
    _plot_leadtime_deposit(clean_df, eda_fig_dir / "leadtime_and_deposit.png")
    _plot_correlation_heatmap(clean_df, eda_fig_dir / "correlation_heatmap.png")

    return summary


def _plot_adr_distribution(df: pd.DataFrame, path: Path) -> None:
    adr_filtered = df[df["ADR"] < 500]["ADR"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(adr_filtered, bins=50, color="#2b6cb0", edgecolor="white", alpha=0.85)
    axes[0].set_title("ADR Distribution (ADR < 500 EUR)")
    axes[0].set_xlabel("Average Daily Rate (ADR)")
    axes[0].set_ylabel("Bookings")
    axes[0].grid(True, alpha=0.25)

    axes[1].boxplot(df[df["ADR"] < 5000]["ADR"], vert=False)
    axes[1].set_title("ADR Boxplot (ADR < 5000 EUR, Outlier Audit)")
    axes[1].set_xlabel("Average Daily Rate (ADR)")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_cancellation_balance(df: pd.DataFrame, path: Path) -> None:
    counts = df["IsCanceled"].value_counts().sort_index()
    labels = ["Not Canceled (0)", "Canceled (1)"]
    colors = ["#2f855a", "#c53030"]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=colors, width=0.5)
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + len(df) * 0.01,
            f"{int(h):,} ({h / len(df) * 100:.1f}%)",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Target Balance: IsCanceled (Cleaned H2 Dataset)")
    ax.set_ylabel("Number of Bookings")
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_market_segment(df: pd.DataFrame, path: Path) -> None:
    seg_stats = (
        df.groupby("MarketSegment")["IsCanceled"]
        .agg(["count", "mean"])
        .sort_values("count", ascending=True)
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].barh(seg_stats.index, seg_stats["count"], color="#3182ce")
    axes[0].set_title("Bookings by Market Segment")
    axes[0].set_xlabel("Booking Count")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(seg_stats.index, seg_stats["mean"] * 100, color="#dd6b20")
    axes[1].set_title("Cancellation Rate by Market Segment (%)")
    axes[1].set_xlabel("Cancellation Rate (%)")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_monthly_demand_adr(df: pd.DataFrame, path: Path) -> None:
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = df[df["ADR"] < 5000].groupby("ArrivalMonthNum").agg(
        bookings=("ADR", "count"),
        mean_adr=("ADR", "mean"),
    )
    fig, ax1 = plt.subplots(figsize=(10, 4.2))
    x = monthly.index.tolist()
    ax1.bar(x, monthly["bookings"], color="#90cdf4", label="Booking Count")
    ax1.set_ylabel("Number of Bookings", color="#2b6cb0")
    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(month_names)
    ax1.set_title("Seasonal Demand & Average Daily Rate by Arrival Month")

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["mean_adr"], color="#c53030", marker="o", linewidth=2, label="Mean ADR (EUR)")
    ax2.set_ylabel("Mean ADR (EUR)", color="#c53030")
    ax1.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_leadtime_deposit(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, name, color in [(0, "Not Canceled", "#2f855a"), (1, "Canceled", "#c53030")]:
        subset = df[df["IsCanceled"] == label]["LeadTime"]
        axes[0].hist(subset, bins=40, alpha=0.55, label=name, color=color, density=True)
    axes[0].set_title("LeadTime Distribution by Cancellation")
    axes[0].set_xlabel("Lead Time (Days)")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    dep_cancel = df.groupby("DepositType")["IsCanceled"].mean() * 100
    axes[1].bar(dep_cancel.index, dep_cancel.values, color=["#3182ce", "#e53e3e", "#38a169"])
    axes[1].set_title("Cancellation Rate by Deposit Type (%)")
    axes[1].set_ylabel("Cancellation Rate (%)")
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def _plot_correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    cols = [
        "IsCanceled", "ADR", "LeadTime", "TotalNights", "TotalGuests",
        "PreviousCancellations", "TotalOfSpecialRequests", "IsRepeatedGuest",
        "DaysInWaitingList", "HasAgent", "HasCompany",
    ]
    cols = [c for c in cols if c in df.columns]
    corr = df[df["ADR"] < 5000][cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(cols, fontsize=8.5)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Numeric Feature Correlation Matrix (Cleaned H2)")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    summary = run_eda()
    print(json.dumps(summary, indent=2))
