import os
import time
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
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


def _evaluate_pipeline(name: str, pipe: Pipeline, X_train_proc, X_test_proc, y_train, y_test):
   
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]


    cv_results = cross_validate(pipe, X_train_proc, y_train, cv=cv, scoring=scoring, n_jobs=-1)

  
    start_time = time.perf_counter()
    pipe.fit(X_train_proc, y_train)
    train_time = time.perf_counter() - start_time

    
    y_pred = pipe.predict(X_test_proc)
    y_proba = pipe.predict_proba(X_test_proc)[:, 1]

    metrics = {
        "model": f"LogisticRegression_Baseline_{name}",
        "feature_space": name,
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
    return pipe, metrics


def run_lr_baseline(
    X_train_proc,
    X_test_proc,
    y_train,
    y_test,
    preprocessor=None,
    artifact_dir: str = "artifacts",
):
   
    variants = {
        "Original": Pipeline([
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "PCA": Pipeline([
            ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "LDA": Pipeline([
            ("lda", LinearDiscriminantAnalysis(n_components=1)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
    }

    results = {}
    fitted_pipes = {}

    for space_name, pipe in variants.items():
        fitted_pipe, metrics = _evaluate_pipeline(
            space_name, pipe, X_train_proc, X_test_proc, y_train, y_test
        )
        if space_name == "PCA":
            pca_step = fitted_pipe.named_steps["pca"]
            metrics["n_components"] = int(pca_step.n_components_)
            metrics["explained_variance"] = round(float(np.sum(pca_step.explained_variance_ratio_)), 4)

        results[space_name] = metrics
        fitted_pipes[space_name] = fitted_pipe

   
    os.makedirs(artifact_dir, exist_ok=True)
    for name, p in fitted_pipes.items():
        joblib.dump(
            {"preprocessor": preprocessor, "model": p},
            os.path.join(artifact_dir, f"lr_baseline_{name.lower()}_artifact.joblib"),
        )

    return fitted_pipes, results