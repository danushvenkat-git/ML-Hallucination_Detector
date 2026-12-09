"""
evaluation.py
-------------
Evaluation, class-imbalance analysis, and visualization module for the
ML Hallucination Detector project.

Note on provisional labels:
    Evaluation metrics produced on `dataset/training_data.csv` reflect
    provisional weak labels (`weakly_supervised_suggestion`), not manually
    verified ground truth.
"""

import json
import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def analyze_class_imbalance(y) -> Dict[str, Any]:
    """Computes class counts, imbalance ratio, and a concise impact note."""
    values, counts = np.unique(y, return_counts=True)
    count_map = {int(v): int(c) for v, c in zip(values, counts)}
    total = int(sum(counts))
    n_factual = count_map.get(0, 0)
    n_hallucinated = count_map.get(1, 0)

    minority = min(n_factual, n_hallucinated) if min(n_factual, n_hallucinated) > 0 else 1
    majority = max(n_factual, n_hallucinated)
    ratio = round(majority / minority, 2)
    majority_baseline_acc = round(majority / total, 4) if total > 0 else 0.0

    impact_note = (
        f"Class distribution is imbalanced (0/Factual={n_factual} [{n_factual/total:.1%}], "
        f"1/Hallucinated={n_hallucinated} [{n_hallucinated/total:.1%}], ratio {ratio}:1). "
        f"A trivial majority-class baseline would already achieve {majority_baseline_acc:.1%} accuracy, "
        "so accuracy alone is misleading; F1-score, precision, recall, confusion matrix, and ROC-AUC "
        "must be inspected—especially false positives where factual answers (class 0) are flagged as hallucinations."
    )

    return {
        "total_samples": total,
        "class_counts": count_map,
        "imbalance_ratio": ratio,
        "majority_baseline_accuracy": majority_baseline_acc,
        "impact_note": impact_note,
    }


def evaluate_classifier(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
) -> Dict[str, Any]:
    """Computes classification metrics and confusion matrix on a held-out test set."""
    y_pred = model.predict(X_test)

    y_prob: Optional[np.ndarray] = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]

    roc_auc: Optional[float] = None
    if y_prob is not None and len(np.unique(y_test)) == 2:
        roc_auc = float(roc_auc_score(y_test, y_prob))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrices(results_list: List[Dict[str, Any]], output_path: str) -> None:
    """Generates and saves side-by-side confusion matrix heatmaps."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    n_models = len(results_list)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 4.5))
    if n_models == 1:
        axes = [axes]

    labels = ["Factual (0)", "Hallucinated (1)"]
    for ax, res in zip(axes, results_list):
        cm = np.array(res["confusion_matrix"])
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(res["model_name"], fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Confusion Matrices (Provisional Weak Labels)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    models_dict: Dict[str, Any],
    feature_names: List[str],
    output_path: str,
) -> None:
    """Generates and saves feature importance / coefficient magnitude plots."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    panels = []
    for name, model in models_dict.items():
        estimator = model.named_steps["clf"] if hasattr(model, "named_steps") else model
        if hasattr(estimator, "feature_importances_"):
            panels.append((f"{name} (Gini Importance)", estimator.feature_importances_))
        elif hasattr(estimator, "coef_"):
            panels.append((f"{name} (|Scaled Coef|)", np.abs(estimator.coef_[0])))

    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.8))
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, importances) in zip(axes, panels):
        order = np.argsort(importances)
        sorted_names = [feature_names[i] for i in order]
        sorted_vals = importances[order]
        ax.barh(sorted_names, sorted_vals, color="#2b6cb0")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Importance / Magnitude", fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Feature Importance Across Numerical Signal Features", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_evaluation_report(
    report_dict: Dict[str, Any],
    json_path: str,
    text_path: str,
) -> None:
    """Saves structured JSON metrics and a human-readable summary report."""
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    lines = [
        "ML Hallucination Detector — Evaluation Summary",
        "=" * 55,
        f"Dataset: {report_dict.get('dataset_path')}",
        f"Label source: {report_dict.get('label_source')}",
        f"Train/Test split: {report_dict.get('train_size')} train / {report_dict.get('test_size')} test (stratified, seed={report_dict.get('random_state')})",
        "",
        "Class Imbalance Analysis:",
        report_dict["class_imbalance"]["impact_note"],
        "",
    ]

    for res in report_dict["models"]:
        lines.extend([
            f"Model: {res['model_name']}",
            f"  Test Accuracy : {res['accuracy']:.4f}",
            f"  Test Precision: {res['precision']:.4f}",
            f"  Test Recall   : {res['recall']:.4f}",
            f"  Test F1-score : {res['f1_score']:.4f}",
            f"  Test ROC-AUC  : {res['roc_auc']:.4f}" if res["roc_auc"] is not None else "  Test ROC-AUC  : N/A",
            f"  Confusion Matrix [[TN, FP], [FN, TP]]: {res['confusion_matrix']}",
            f"  5-Fold CV F1 (mean ± std)      : {res['cv_f1_mean']:.4f} ± {res['cv_f1_std']:.4f}",
            f"  5-Fold CV ROC-AUC (mean ± std) : {res['cv_roc_auc_mean']:.4f} ± {res['cv_roc_auc_std']:.4f}",
            "",
        ])

    with open(text_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
