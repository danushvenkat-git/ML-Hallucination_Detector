"""
main.py
-------
End-to-end ML Hallucination Detector prototype.

Pipeline:
  1. Loads saved Logistic Regression and Random Forest models from `results/`.
  2. Loads Qwen/Qwen2.5-0.5B-Instruct via `src/model_loader.py`.
  3. Accepts user questions from the terminal.
  4. Generates an answer and extracts internal signals via `src/signal_extraction.py`.
  5. Computes the exact 10 numerical signal features used in `src/classifier.py`.
  6. Outputs both classifier predictions and hallucination risk scores.

Disclaimer:
    Predictions are experimental risk estimates based on internal token
    probabilities and predictive entropy (trained on provisional weak labels),
    NOT proof that a generated answer is factually true or false.
"""

import os
import pickle
import sys
from typing import Any, Dict, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.classifier import FEATURE_NAMES, RESULTS_DIR
from src.model_loader import load_model
from src.signal_extraction import extract_signals

MODEL_FILES = {
    "Logistic Regression": os.path.join(RESULTS_DIR, "logistic_regression.pkl"),
    "Random Forest": os.path.join(RESULTS_DIR, "random_forest.pkl"),
}

LABEL_TEXT = {
    0: "Factual (0)",
    1: "Hallucinated (1)",
}


def load_saved_classifiers() -> Dict[str, Any]:
    """Loads pre-trained classifiers from `results/` without retraining."""
    loaded: Dict[str, Any] = {}
    for name, path in MODEL_FILES.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Saved classifier not found at '{path}'. "
                "Run `python src/classifier.py` first to generate trained models."
            )
        try:
            with open(path, "rb") as f:
                loaded[name] = pickle.load(f)
        except Exception as exc:
            raise RuntimeError(f"Failed to load classifier '{name}' from '{path}': {exc}") from exc
    return loaded


def signals_to_feature_vector(signals: Dict[str, Any]) -> np.ndarray:
    """
    Converts `extract_signals()` output into the exact 10-feature vector
    expected by the trained classifiers (matching `FEATURE_NAMES` order).
    """
    probs = np.asarray(signals["token_probabilities"], dtype=float)
    ents = np.asarray(signals["entropy_values"], dtype=float)
    if probs.size == 0 or ents.size == 0:
        raise ValueError("Extracted token probabilities or entropy values are empty.")

    feature_map = {
        "average_probability": float(signals["average_probability"]),
        "average_entropy": float(signals["average_entropy"]),
        "mean_token_probability": float(np.mean(probs)),
        "std_token_probability": float(np.std(probs)),
        "min_token_probability": float(np.min(probs)),
        "max_token_probability": float(np.max(probs)),
        "mean_entropy": float(np.mean(ents)),
        "std_entropy": float(np.std(ents)),
        "min_entropy": float(np.min(ents)),
        "max_entropy": float(np.max(ents)),
    }

    return np.asarray([[feature_map[name] for name in FEATURE_NAMES]], dtype=float)


def predict_with_models(
    classifiers: Dict[str, Any],
    X: np.ndarray,
) -> Dict[str, Tuple[int, float | None]]:
    """Runs inference with each loaded classifier and returns (label, risk_score)."""
    outputs: Dict[str, Tuple[int, float | None]] = {}
    for name, clf in classifiers.items():
        pred = int(clf.predict(X)[0])
        risk_score = float(clf.predict_proba(X)[0, 1]) if hasattr(clf, "predict_proba") else None
        outputs[name] = (pred, risk_score)
    return outputs


def display_result(
    question: str,
    signals: Dict[str, Any],
    predictions: Dict[str, Tuple[int, float | None]],
) -> None:
    """Prints the formatted hallucination detection report for a single question."""
    print("\n" + "=" * 70)
    print("  HALLUCINATION DETECTION REPORT")
    print("=" * 70)
    print(f"User Question             : {question}")
    print(f"Generated Answer          : {signals['answer']}")
    print(f"Average Token Probability : {signals['average_probability']:.4f}")
    print(f"Average Predictive Entropy: {signals['average_entropy']:.4f} nats")
    print("-" * 70)

    for model_name, (pred, risk_score) in predictions.items():
        label_str = LABEL_TEXT.get(pred, str(pred))
        risk_str = f"{risk_score:.2%}" if risk_score is not None else "N/A"
        print(f"{model_name:<22}: {label_str:<18} | Hallucination Risk Score: {risk_str}")

    print("-" * 70)
    print(
        "Disclaimer: This output is an experimental risk estimate based on internal "
        "token\nprobabilities and entropy (trained on provisional weak labels). "
        "It is NOT proof\nthat the generated answer is factually true or false."
    )
    print("=" * 70)


def main() -> int:
    print("=" * 70)
    print("  ML Hallucination Detector — End-to-End Prototype")
    print("=" * 70)

    try:
        classifiers = load_saved_classifiers()
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[Error] {exc}")
        return 1

    try:
        model, tokenizer = load_model()
    except RuntimeError as exc:
        print(f"[Error] Could not load LLM: {exc}")
        return 1

    print("\nReady. Enter a question below (type 'quit' or 'exit' to stop).")

    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            print("[Warning] Please enter a non-empty question (or 'quit' to exit).")
            continue

        if question.lower() in {"quit", "exit", "q"}:
            print("Exiting.")
            break

        try:
            signals = extract_signals(model, tokenizer, question)
            X = signals_to_feature_vector(signals)
            predictions = predict_with_models(classifiers, X)
            display_result(question, signals, predictions)
        except Exception as exc:
            print(f"[Error] Failed to process question: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
