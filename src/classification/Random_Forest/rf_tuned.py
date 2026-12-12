import os
import time
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

RANDOM_STATE = 42


def _tune_and_evaluate(name: str, base_pipe: Pipeline, X_train_proc, X_test_proc, y_train, y_test):
    param_distributions = {
        "clf__n_estimators": [50, 100, 150],
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [10, 15, 20],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 5],
        "clf__max_features": ["sqrt", "log2"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tune_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    optimization_metric = "f1"

    search = RandomizedSearchCV(
        estimator=base_pipe,
        param_distributions=param_distributions,
        n_iter=6,
        scoring=optimization_metric,
        cv=tune_cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )

    tune_start = time.perf_counter()
    search.fit(X_train_proc, y_train)
    tuning_time = time.perf_counter() - tune_start

    best_pipe = search.best_estimator_

    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    cv_results = cross_validate(best_pipe, X_train_proc, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    fit_start = time.perf_counter()
    best_pipe.fit(X_train_proc, y_train)
    train_time = time.perf_counter() - fit_start

    y_pred = best_pipe.predict(X_test_proc)
    y_proba = best_pipe.predict_proba(X_test_proc)[:, 1]

    metrics = {
        "model": f"RandomForest_Tuned_{name}",
        "feature_space": name,
        "optimization_metric": optimization_metric,
        "best_params": search.best_params_,
        "tuning_time_sec": round(tuning_time, 3),
        "train_time_sec": round(train_time, 3),
        "cv_accuracy_mean": round(float(np.mean(cv_results["test_accuracy"])), 4),
        "cv_precision_mean": round(float(np.mean(cv_results["test_precision"])), 4),
        "cv_recall_mean": round(float(np.mean(cv_results["test_recall"])), 4),
        "cv_f1_mean": round(float(np.mean(cv_results["test_f1"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(cv_results["test_roc_auc"])), 4),
        "cv_pr_auc_mean": round(float(np.mean(cv_results["test_average_precision"])), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return best_pipe, metrics


def run_rf_tuned(
    X_train_proc,
    X_test_proc,
    y_train,
    y_test,
    preprocessor=None,
    artifact_dir: str = "artifacts",
):
    variants = {
        "Original": Pipeline([
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ]),
        "PCA": Pipeline([
            ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ]),
        "LDA": Pipeline([
            ("lda", LinearDiscriminantAnalysis(n_components=1)),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ]),
    }

    results = {}
    fitted_pipes = {}

    for space_name, base_pipe in variants.items():
        best_pipe, metrics = _tune_and_evaluate(
            space_name, base_pipe, X_train_proc, X_test_proc, y_train, y_test
        )

        if space_name == "PCA":
            pca_step = best_pipe.named_steps["pca"]
            metrics["n_components"] = int(pca_step.n_components_)
            metrics["explained_variance"] = round(float(np.sum(pca_step.explained_variance_ratio_)), 4)

        results[space_name] = metrics
        fitted_pipes[space_name] = best_pipe

    os.makedirs(artifact_dir, exist_ok=True)
    for name, p in fitted_pipes.items():
        joblib.dump(
            {"preprocessor": preprocessor, "model": p},
            os.path.join(artifact_dir, f"rf_tuned_{name.lower()}_artifact.joblib"),
        )

    return fitted_pipes, results