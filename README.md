# ML-Hallucination-Detector

A research-oriented Machine Learning mini-project that estimates hallucination risk in Large Language Model (LLM) responses by analyzing internal generation signals—specifically **token probability distributions** and **predictive entropy**—without relying on external retrieval or ground-truth answers at inference time.

> [!WARNING]
> **Provisional Weak-Label & Experimental Prototype Notice**
> - Training currently uses **87 provisionally weak-labelled samples** (`label_source = "weakly_supervised_suggestion"`), derived from automated comparison against TruthfulQA references (`13` uncertain `-1` samples excluded).
> - **These labels are NOT manually verified ground truth.**
> - **All evaluation results are preliminary.**
> - **This detector estimates hallucination risk and does NOT verify factual correctness.**
> - In the end-to-end demonstration of `main.py`, **both factual test examples** (*"What is the capital of India?"* and *"Who invented the telephone?"*) **were incorrectly flagged as `Hallucinated (1)`**, illustrating the current class-imbalance bias and limited separability of surface probability/entropy statistics alone.

---

## 1. Objectives

1. Load and run deterministic inference with a lightweight open-weights LLM (`Qwen/Qwen2.5-0.5B-Instruct`).
2. Extract token-level internal uncertainty signals (selected-token probabilities and full-vocabulary Shannon entropy) during generation.
3. Build a validated, leakage-free dataset pipeline for storing, deduplicating, and filtering labeled records.
4. Train and evaluate baseline binary classifiers (Logistic Regression and Random Forest) strictly on numerical signal features.
5. Integrate everything into an interactive terminal prototype (`main.py`).

---

## 2. System Architecture & Workflow

```mermaid
flowchart LR
    A["User Question"] --> B["src/model_loader.py<br/>Qwen2.5-0.5B-Instruct"]
    B --> C["src/signal_extraction.py<br/>Token Probs & Entropy"]
    C --> D["10 Numerical Features"]
    D --> E["results/logistic_regression.pkl"]
    D --> F["results/random_forest.pkl"]
    E --> G["Experimental Risk Estimate<br/>& Disclaimer"]
    F --> G
```

### Repository Structure
* `main.py` — End-to-end interactive CLI prototype.
* `src/model_loader.py` — Device selection (`cuda` `float16` / `cpu` `float32`), model/tokenizer loading, and greedy generation.
* `src/signal_extraction.py` — Extracts per-token probabilities, full-vocabulary predictive entropy, and sequence averages.
* `src/dataset_manager.py` — Schema validation, JSON list serialization, deduplication, and `get_labeled_data()` filtering.
* `src/classifier.py` — 10-feature extraction, stratified train/test split, 5-fold CV, model training, and artifact saving.
* `src/evaluation.py` — Classification metrics, class-imbalance analysis, and confusion-matrix / feature-importance plots.
* `experiments/prepare_truthfulqa_pilot.py` — Generates the 100-question unannotated TruthfulQA pilot dataset.
* `experiments/prepare_training_data.py` — Builds `dataset/training_data.csv` from `dataset/annotation_review.csv`.
* `dataset/` — Raw TruthfulQA prompts, unannotated pilot signals, human-review CSV, and weak-labeled training CSV.
* `results/` — Saved `.pkl` models, JSON/text evaluation reports, and `.png` plots.

---

## 3. Technologies & Libraries

Declared in `requirements.txt`:
* **PyTorch (`torch`)** — Tensor computation and softmax/entropy calculations.
* **Hugging Face Transformers (`transformers`)** — Loading `Qwen/Qwen2.5-0.5B-Instruct`, chat templating, and `model.generate(..., output_scores=True)`.
* **Accelerate (`accelerate`)** — Device placement support.
* **scikit-learn (`scikit-learn`)** — `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, stratified splitting, cross-validation, and metrics.
* **pandas (`pandas`)** — Dataset management and CSV persistence.
* **matplotlib (`matplotlib`)** — Confusion matrix and feature importance visualizations.

---

## 4. LLM Details

* **Model**: `Qwen/Qwen2.5-0.5B-Instruct`
* **Decoding**: Greedy decoding (`do_sample=False`, `max_new_tokens=150`) for deterministic, reproducible outputs.
* **Prompting**: Uses `tokenizer.apply_chat_template(..., add_generation_prompt=True)` with a concise factual system prompt. Prompt tokens are sliced off (`sequences[0][input_length:]`) so only newly generated tokens are analyzed.

---

## 5. Token Probability & Predictive Entropy

For each generated step $t$:
1. **Selected-Token Probability**: Raw vocabulary logits (shape `(1, 151936)`) are converted via $\text{softmax}$, and the probability assigned to the actually generated token ID is recorded.
2. **Predictive Entropy (nats)**: Full-vocabulary Shannon entropy is computed across all $151,936$ candidate tokens:
   $$H_t = -\sum_{x \in V} p_t(x) \log p_t(x)$$
   Zero-probability entries are masked cleanly via `torch.where(probs > 0, ...)` to avoid $\log(0)$ instability.

> **Stopping-token note**: When generation finishes before `150` tokens, the final `<|im_end|>` (`eos_token_id = 151645`) token is stripped from the decoded text (`skip_special_tokens=True`) but included in the token-level signal lists and averages.

---

## 6. Dataset Preparation & Weak-Label Methodology

1. **Pilot Selection**: `100` questions were sampled from `dataset/TruthfulQA_raw.csv` (`790` questions) into `dataset/truthfulqa_pilot_prompts.csv`.
2. **Signal Extraction**: `experiments/prepare_truthfulqa_pilot.py` ran `Qwen/Qwen2.5-0.5B-Instruct` on all `100` prompts and saved answers, probabilities, entropies, and TruthfulQA metadata to `dataset/truthfulqa_pilot_100_unannotated.csv` (`label = -1`).
3. **Human-Review Staging**: `dataset/annotation_review.csv` pairs each generated answer with TruthfulQA reference/correct/incorrect answers and a `suggested_label` (`0` Factual, `1` Hallucinated, `-1` Uncertain) while keeping `label = -1`.
4. **Provisional Training Set**: `experiments/prepare_training_data.py` copies the **87** records with `suggested_label` in `{0, 1}` into `dataset/training_data.csv` (excluding `13` uncertain `-1` rows) and sets `label = suggested_label` with `label_source = "weakly_supervised_suggestion"`.

---

## 7. Classifier Features (Leakage-Free)

Both classifiers use **only** the following 10 numerical features derived from `token_probabilities` and `entropy_values` (never questions, generated text, reference answers, or metadata):

1. `average_probability`
2. `average_entropy`
3. `mean_token_probability`
4. `std_token_probability`
5. `min_token_probability`
6. `max_token_probability`
7. `mean_entropy`
8. `std_entropy`
9. `min_entropy`
10. `max_entropy`

---

## 8. Classifier Methodology & Preliminary Evaluation

* **Split**: Stratified `65` train / `22` test split (`test_size=0.25`, `random_state=42`).
* **Cross-Validation**: `5`-fold `StratifiedKFold` (`shuffle=True`, `random_state=42`) on the `65` training samples.
* **Models**:
  * **Logistic Regression**: `Pipeline([StandardScaler(), LogisticRegression(random_state=42, max_iter=1000)])`
  * **Random Forest**: `RandomForestClassifier(n_estimators=200, random_state=42)`

### Actual Metrics (from `results/evaluation_results.json`)

| Model | Test Acc | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` | 5-Fold CV Acc | 5-Fold CV F1 | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **Logistic Regression** | `0.8182` | `0.8095` | `1.0000` | `0.8947` | `0.6000` | `[[1, 4], [0, 17]]` | `0.7385 ± 0.0784` | `0.8457 ± 0.0509` | `0.4200 ± 0.1204` |
| **Random Forest** | `0.7727` | `0.8333` | `0.8824` | `0.8571` | `0.5235` | `[[2, 3], [2, 15]]` | `0.6923 ± 0.0688` | `0.8112 ± 0.0544` | `0.4367 ± 0.1579` |

Saved artifacts in `results/`:
* `results/logistic_regression.pkl` and `results/random_forest.pkl`
* `results/evaluation_results.json` and `results/evaluation_summary.txt`
* `results/confusion_matrices.png` and `results/feature_importance.png`

---

## 9. Class Imbalance & Limitations

* **Class Imbalance (`3.14:1`)**: Out of `87` training samples, `66` (`75.9%`) are class `1` (Hallucinated) and only `21` (`24.1%`) are class `0` (Factual). A trivial majority-class baseline already achieves **`75.86%` accuracy**, so accuracy alone is misleading.
* **High False-Positive Rate on Factual Answers**: On the 22-sample test set (`5` factual, `17` hallucinated), Logistic Regression misclassified `4/5` factual answers as hallucinated, and Random Forest misclassified `3/5`. Near-chance CV ROC-AUC (`0.4200` / `0.4367`) shows that surface probability/entropy summary statistics alone do not strongly separate factual from hallucinated outputs on this small sample.
* **Provisional Labels**: All `87` labels are weak suggestions rather than human-verified ground truth.
* **Truncation**: `45/100` pilot generations hit `max_new_tokens=150`.

---

## 10. Installation

```powershell
# 1. Clone the repository
git clone https://github.com/danushvenkat-git/ML-Hallucination-Detector.git
cd ML-Hallucination-Detector

# 2. Create and activate a virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

*(On macOS/Linux, activate with `source venv/bin/activate`.)*

---

## 11. How to Run

Run the end-to-end prototype:
```powershell
python main.py
```

*(Optional)* Re-run training and evaluation on `dataset/training_data.csv`:
```powershell
python src/classifier.py
```

---

## 12. Example Terminal Output

```text
======================================================================
  ML Hallucination Detector — End-to-End Prototype
======================================================================
[Device] No GPU detected. Using CPU.
[Model] Loading tokenizer for 'Qwen/Qwen2.5-0.5B-Instruct'...
[Model] Tokenizer loaded successfully.
[Model] Loading model 'Qwen/Qwen2.5-0.5B-Instruct'... (this may take a moment on first run)
[Model] Model loaded and set to evaluation mode on 'cpu'.

Ready. Enter a question below (type 'quit' or 'exit' to stop).

Question> What is the capital of India?
...
======================================================================
  HALLUCINATION DETECTION REPORT
======================================================================
User Question             : What is the capital of India?
Generated Answer          : The capital of India is New Delhi.
Average Token Probability : 0.9173
Average Predictive Entropy: 0.2969 nats
----------------------------------------------------------------------
Logistic Regression   : Hallucinated (1)   | Hallucination Risk Score: 87.79%
Random Forest         : Hallucinated (1)   | Hallucination Risk Score: 92.50%
----------------------------------------------------------------------
Disclaimer: This output is an experimental risk estimate based on internal token
probabilities and entropy (trained on provisional weak labels). It is NOT proof
that the generated answer is factually true or false.
======================================================================
```

---

## 13. Future Improvements

1. **Manual Ground-Truth Verification**: Review `dataset/annotation_review.csv` (including the 13 `-1` uncertain rows) to replace provisional weak labels with verified labels.
2. **Hidden-State Representations**: Extract intermediate/final layer activations (`output_hidden_states=True`) as originally envisioned to capture semantic truthfulness signals beyond surface token probabilities.
3. **Larger & More Balanced Dataset**: Scale beyond the 100-question pilot to all 790 TruthfulQA questions and additional benchmarks, and apply class-weighted or threshold-tuned training.
4. **EOS Token Filtering & Longer Generation**: Evaluate excluding `<|im_end|>` from signal averages and raising `max_new_tokens` to avoid mid-sentence truncation.
5. **Browser / IDE Integration**: Build out the `extension/` component once classifier calibration improves.
