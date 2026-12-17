"""Main CLI entry point for the CSE382 City Hotel (H2) End-to-End ML System.

Examples:
    python main.py                         # Runs classification pipeline (default)
    python main.py --task all              # Runs EDA, Regression, Classification, and Clustering
    python main.py --task eda              # Runs Exploratory Data Analysis
    python main.py --task regression       # Runs Task A (ADR Regression)
    python main.py --task classification   # Runs Task B (IsCanceled Classification)
    python main.py --task clustering       # Runs Task C (Unsupervised Clustering)
    python main.py --task predict --lead-time 45 --adr 120 --deposit-type "No Deposit"
"""

from __future__ import annotations

import argparse
import json

from src.classification.classification_pipeline import run_classification_pipeline
from src.clustering.clustering_pipeline import run_clustering_pipeline
from src.data.eda import run_eda
from src.inference.predictor import predict_classification, predict_cluster, predict_regression
from src.regression.regression_pipeline import run_regression_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CSE382 City Hotel (H2) End-to-End Machine Learning CLI"
    )
    parser.add_argument(
        "--task",
        choices=["all", "eda", "regression", "classification", "clustering", "predict"],
        default="classification",
        help="Pipeline task to execute (default: classification).",
    )
    # Optional sample prediction overrides for `--task predict`
    parser.add_argument("--lead-time", type=int, default=45)
    parser.add_argument("--arrival-year", type=int, default=2017)
    parser.add_argument("--arrival-month", type=str, default="July")
    parser.add_argument("--weekend-nights", type=int, default=1)
    parser.add_argument("--weekday-nights", type=int, default=3)
    parser.add_argument("--adults", type=int, default=2)
    parser.add_argument("--children", type=int, default=0)
    parser.add_argument("--babies", type=int, default=0)
    parser.add_argument("--meal", type=str, default="BB")
    parser.add_argument("--country", type=str, default="PRT")
    parser.add_argument("--market-segment", type=str, default="Online TA")
    parser.add_argument("--distribution-channel", type=str, default="TA/TO")
    parser.add_argument("--reserved-room", type=str, default="A")
    parser.add_argument("--deposit-type", type=str, default="No Deposit")
    parser.add_argument("--customer-type", type=str, default="Transient")
    parser.add_argument("--adr", type=float, default=110.0)
    parser.add_argument("--special-requests", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.task in ("eda", "all"):
        print("=== Running EDA ===")
        summary = run_eda()
        print(json.dumps(summary, indent=2))

    if args.task in ("regression", "all"):
        print("\n=== Running Task A: Regression (ADR) ===")
        reg_df, _, reg_sel = run_regression_pipeline()
        print(reg_df[["model", "cv_rmse", "cv_r2", "test_rmse", "test_mae", "test_r2"]].to_string(index=False))
        print("\nSelected Regression Model:", reg_sel)

    if args.task in ("classification", "all"):
        print("\n=== Running Task B: Classification (IsCanceled) ===")
        clf_df, _, clf_sel = run_classification_pipeline()
        cols = ["model", "cv_f1_mean", "cv_roc_auc_mean", "test_f1", "test_roc_auc", "train_time_sec"]
        print(clf_df[cols].to_string(index=False))
        print("\nSelected Classification Model:", clf_sel)

    if args.task in ("clustering", "all"):
        print("\n=== Running Task C: Unsupervised Clustering ===")
        clu_df, _, _ = run_clustering_pipeline()
        print(
            clu_df[["algorithm", "variant", "n_clusters", "noise_pct", "silhouette", "davies_bouldin"]].to_string(
                index=False
            )
        )

    if args.task == "predict":
        booking = {
            "LeadTime": args.lead_time,
            "ArrivalDateYear": args.arrival_year,
            "ArrivalDateMonth": args.arrival_month,
            "ArrivalDateWeekNumber": 28,
            "ArrivalDateDayOfMonth": 15,
            "StaysInWeekendNights": args.weekend_nights,
            "StaysInWeekNights": args.weekday_nights,
            "Adults": args.adults,
            "Children": args.children,
            "Babies": args.babies,
            "Meal": args.meal,
            "Country": args.country,
            "MarketSegment": args.market_segment,
            "DistributionChannel": args.distribution_channel,
            "IsRepeatedGuest": 0,
            "PreviousCancellations": 0,
            "PreviousBookingsNotCanceled": 0,
            "ReservedRoomType": args.reserved_room,
            "DepositType": args.deposit_type,
            "DaysInWaitingList": 0,
            "CustomerType": args.customer_type,
            "ADR": args.adr,
            "TotalOfSpecialRequests": args.special_requests,
            "HasAgent": 1,
            "HasCompany": 0,
        }
        reg_out = predict_regression(booking)
        clf_out = predict_classification(booking)
        clu_out = predict_cluster(booking)
        print(json.dumps({"regression": reg_out, "classification": clf_out, "clustering": clu_out}, indent=2))


if __name__ == "__main__":
    main()
