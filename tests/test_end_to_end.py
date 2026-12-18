"""End-to-end verification tests for preprocessing leakage rules, pipelines, and saved-artifact inference."""

from pathlib import Path
import json
import unittest

from src.preprocessing.Preprocessing import (
    general_preprocessing,
    preprocess_classification,
    preprocess_clustering,
    preprocess_regression,
)
from src.inference.predictor import (
    list_artifacts,
    predict_classification,
    predict_cluster,
    predict_regression,
)


class TestCSE382Pipeline(unittest.TestCase):
    def test_leakage_columns_excluded(self):
        df = general_preprocessing()
        self.assertGreater(len(df), 50000)

        # Task A Regression
        _, _, _, _, prep_reg = preprocess_regression(df)
        reg_cols = set(prep_reg.feature_names_in_)
        for col in [
            "ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
            "AssignedRoomType", "BookingChanges", "RequiredCarParkingSpaces",
        ]:
            self.assertNotIn(col, reg_cols)

        # Task B Classification
        _, _, _, _, prep_clf = preprocess_classification(df)
        clf_cols = set(prep_clf.feature_names_in_)
        self.assertIn("ADR", clf_cols)
        for col in [
            "IsCanceled", "ReservationStatus", "ReservationStatusDate",
            "AssignedRoomType", "BookingChanges", "RequiredCarParkingSpaces",
        ]:
            self.assertNotIn(col, clf_cols)

        # Task C Clustering
        _, prep_clu, raw_clu = preprocess_clustering(df)
        clu_cols = set(prep_clu.feature_names_in_)
        for col in [
            "IsCanceled", "ReservationStatus", "ReservationStatusDate",
            "AssignedRoomType", "BookingChanges", "RequiredCarParkingSpaces",
        ]:
            self.assertNotIn(col, clu_cols)
            self.assertNotIn(col, raw_clu.columns)

    def test_saved_artifacts_and_inference(self):
        avail = list_artifacts()
        self.assertTrue(len(avail["regression"]) > 0, "Regression artifacts missing")
        self.assertTrue(len(avail["classification"]) > 0, "Classification artifacts missing")
        self.assertTrue(len(avail["clustering"]) > 0, "Clustering artifacts missing")

        sample_booking = {
            "LeadTime": 45,
            "ArrivalDateYear": 2017,
            "ArrivalDateMonth": "July",
            "ArrivalDateWeekNumber": 28,
            "ArrivalDateDayOfMonth": 14,
            "StaysInWeekendNights": 2,
            "StaysInWeekNights": 1,
            "Adults": 2,
            "Children": 0,
            "Babies": 0,
            "Meal": "BB",
            "Country": "GBR",
            "MarketSegment": "Online TA",
            "DistributionChannel": "TA/TO",
            "ReservedRoomType": "A",
            "DepositType": "No Deposit",
            "CustomerType": "Transient",
            "IsRepeatedGuest": 0,
            "PreviousCancellations": 0,
            "PreviousBookingsNotCanceled": 0,
            "DaysInWaitingList": 0,
            "HasAgent": 1,
            "HasCompany": 0,
            "TotalOfSpecialRequests": 1,
            "ADR": 135.0,
        }

        reg_out = predict_regression(sample_booking)
        self.assertGreaterEqual(reg_out["predicted_adr"], 0.0)
        for rf_art in [
            "reg_rf_baseline_original_artifact.joblib",
            "reg_rf_tuned_original_artifact.joblib",
        ]:
            rf_reg_out = predict_regression(sample_booking, artifact_name=rf_art)
            self.assertGreaterEqual(rf_reg_out["predicted_adr"], 0.0)

        clf_out = predict_classification(sample_booking)
        self.assertIn(clf_out["predicted_is_canceled"], (0, 1))
        self.assertIsNotNone(clf_out["cancellation_probability"])

        for clu_artifact in [
            "cluster_kmeans_tuned_artifact.joblib",
            "cluster_gmm_tuned_artifact.joblib",
            "cluster_agglomerative_tuned_artifact.joblib",
            "cluster_dbscan_tuned_artifact.joblib",
        ]:
            clu_out = predict_cluster(sample_booking, artifact_name=clu_artifact)
            self.assertGreaterEqual(clu_out["cluster_id"], -1)

    def test_outputs_present(self):
        for fname in [
            "eda_summary.json",
            "regression_results.csv",
            "regression_selected_model.json",
            "classification_results.csv",
            "classification_selected_model.json",
            "clustering_results.csv",
            "clustering_profiles.csv",
        ]:
            self.assertTrue((Path("outputs") / fname).exists(), f"Missing output: {fname}")


if __name__ == "__main__":
    unittest.main()
