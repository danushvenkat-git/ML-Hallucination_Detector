"""
classifier.py
-------------
Feature extraction, model training, cross-validation, and evaluation pipeline
for the ML Hallucination Detector project.

Strict Leakage Guard:
    Only numerical internal-signal features derived from token probabilities
    and predictive entropies are used as inputs. Questions, generated answers,
    reference answers, categories, and metadata are NEVER passed to models.

Note on provisional labels:
    `dataset/training_data.csv` currently uses provisional weak labels
    (`weakly_supervised_suggestion`), not manually verified ground truth.
"""

import os
import pickle
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dataset_manager import get_labeled_data, load_dataset
from src.evaluation import (
    analyze_class_imbalance,
    evaluate_classifier,
    plot_confusion_matrices,
    plot_feature_importance,
    save_evaluation_report,
)

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 5

FEATURE_NAMES: List[str] = [
    "average_probability",
    "average_entropy",
    "mean_token_probability",
    "std_token_probability",
    "min_token_probability",
    "max_token_probability",
    "mean_entropy",
    "std_entropy",
    "min_entropy",
    "max_entropy",
]

DEFAULT_DATASET_PATH = os.path.join(PROJECT_ROOT, "dataset", "training_data.csv")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def extract_feature_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts strictly numerical signal features and integer labels from a
    validated dataset DataFrame.
    """
    rows: List[List[float]] = []
    for _, row in df.iterrows():
        probs = np.asarray(row["token_probabilities"], dtype=float)
        ents = np.asarray(row["entropy_values"], dtype=float)
        if probs.size == 0 or ents.size == 0:
            raise ValueError("[Error] Encountered empty token_probabilities or entropy_values.")

        rows.append([
            float(row["average_probability"]),
            float(row["average_entropy"]),
            float(np.mean(probs)),
            float(np.std(probs)),
            float(np.min(probs)),
            float(np.max(probs)),
            float(np.mean(ents)),
            float(np.std(ents)),
            float(np.min(ents)),
            float(np.max(ents)),
        ])

    X = np.asarray(rows, dtype=float)
    y = df["label"].to_numpy(dtype=int)
    return X, y


def build_models(random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    """Instantiates the Logistic Regression (scaled) and Random Forest models."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=random_state, max_iter=1000)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
        ),
    }


def run_training_pipeline(
    dataset_path: str = DEFAULT_DATASET_PATH,
    results_dir: str = RESULTS_DIR,
) -> Dict[str, Any]:
    """Runs the complete feature extraction, training, CV, evaluation, and saving flow."""
    os.makedirs(results_dir, exist_ok=True)

    raw_df = load_dataset(dataset_path, validate=True, allow_unlabeled=False)
    labeled_df = get_labeled_data(raw_df)

    label_source = (
        str(labeled_df["label_source"].iloc[0])
        if "label_source" in labeled_df.columns
        else "unknown"
    )

    X, y = extract_feature_matrix(labeled_df)
    imbalance_info = analyze_class_imbalance(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = build_models(random_state=RANDOM_STATE)

    evaluation_results: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}

    for model_name, model in models.items():
        cv_scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
            n_jobs=1,
        )

        model.fit(X_train, y_train)
        trained_models[model_name] = model

        test_metrics = evaluate_classifier(model, X_test, y_test, model_name=model_name)
        test_metrics["cv_accuracy_mean"] = float(np.mean(cv_scores["test_accuracy"]))
        test_metrics["cv_accuracy_std"] = float(np.std(cv_scores["test_accuracy"]))
        test_metrics["cv_f1_mean"] = float(np.mean(cv_scores["test_f1"]))
        test_metrics["cv_f1_std"] = float(np.std(cv_scores["test_f1"]))
        test_metrics["cv_roc_auc_mean"] = float(np.mean(cv_scores["test_roc_auc"]))
        test_metrics["cv_roc_auc_std"] = float(np.std(cv_scores["test_roc_auc"]))
        evaluation_results.append(test_metrics)

        slug = model_name.lower().replace(" ", "_")
        model_path = os.path.join(results_dir, f"{slug}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

    cm_plot_path = os.path.join(results_dir, "confusion_matrices.png")
    fi_plot_path = os.path.join(results_dir, "feature_importance.png")
    json_report_path = os.path.join(results_dir, "evaluation_results.json")
    text_report_path = os.path.join(results_dir, "evaluation_summary.txt")

    plot_confusion_matrices(evaluation_results, cm_plot_path)
    plot_feature_importance(trained_models, FEATURE_NAMES, fi_plot_path)

    report = {
        "dataset_path": dataset_path,
        "label_source": label_source,
        "feature_names": FEATURE_NAMES,
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "class_imbalance": imbalance_info,
        "models": evaluation_results,
    }
    save_evaluation_report(report, json_report_path, text_report_path)

    print("\n" + "=" * 65)
    print("  ML Hallucination Detector — Training & Evaluation Complete")
    print("=" * 65)
    print(imbalance_info["impact_note"])
    print(f"\nSplit: {len(y_train)} train / {len(y_test)} test (stratified, seed={RANDOM_STATE})")
    for res in evaluation_results:
        roc_str = f"{res['roc_auc']:.4f}" if res["roc_auc"] is not None else "N/A"
        print(
            f"\n[{res['model_name']}]\n"
            f"  Test Accuracy : {res['accuracy']:.4f} | Precision: {res['precision']:.4f} | "
            f"Recall: {res['recall']:.4f} | F1: {res['f1_score']:.4f} | ROC-AUC: {roc_str}\n"
            f"  Confusion Matrix [[TN, FP], [FN, TP]]: {res['confusion_matrix']}\n"
            f"  {CV_FOLDS}-Fold CV (Train) -> Acc: {res['cv_accuracy_mean']:.4f}±{res['cv_accuracy_std']:.4f}, "
            f"F1: {res['cv_f1_mean']:.4f}±{res['cv_f1_std']:.4f}, "
            f"ROC-AUC: {res['cv_roc_auc_mean']:.4f}±{res['cv_roc_auc_std']:.4f}"
        )

    return report


if __name__ == "__main__":
    run_training_pipeline()
