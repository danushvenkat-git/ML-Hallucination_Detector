"""
prepare_training_data.py
------------------------
Builds `dataset/training_data.csv` from `dataset/annotation_review.csv` and
`dataset/truthfulqa_pilot_100_unannotated.csv` without modifying either source file.

Rules:
  - Copies only records with suggested_label in {0, 1}.
  - Excludes records with suggested_label == -1.
  - Sets `label` equal to `suggested_label` (provisional weak labels).
  - Preserves sample_id, extracted signals, and all original metadata.
  - Adds `label_source = "weakly_supervised_suggestion"`.
"""

import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dataset_manager import load_dataset, save_dataset

REVIEW_CSV = os.path.join(PROJECT_ROOT, "dataset", "annotation_review.csv")
UNANNOTATED_CSV = os.path.join(PROJECT_ROOT, "dataset", "truthfulqa_pilot_100_unannotated.csv")
TRAINING_CSV = os.path.join(PROJECT_ROOT, "dataset", "training_data.csv")


def build_training_dataset() -> pd.DataFrame:
    review_df = pd.read_csv(REVIEW_CSV, encoding="utf-8")
    pilot_df = load_dataset(UNANNOTATED_CSV, validate=True, allow_unlabeled=True)

    # Filter to suggested_label in {0, 1}
    filtered_review = review_df[review_df["suggested_label"].isin([0, 1])].copy()
    excluded_count = len(review_df) - len(filtered_review)

    # Merge full signals and original metadata from pilot_df via sample_id
    merged_df = pilot_df.merge(
        filtered_review[["sample_id", "suggested_label", "suggestion_reason"]],
        on="sample_id",
        how="inner",
    )

    # Set provisional weak label and document its source
    merged_df["label"] = merged_df["suggested_label"].astype(int)
    merged_df["label_source"] = "weakly_supervised_suggestion"
    merged_df = merged_df.drop(columns=["suggested_label", "suggestion_reason"])

    saved_count = save_dataset(merged_df, TRAINING_CSV, allow_unlabeled=False)

    print(f"\n[Training Data] Total review records : {len(review_df)}")
    print(f"[Training Data] Excluded (-1)        : {excluded_count}")
    print(f"[Training Data] Saved labeled rows   : {saved_count}")
    print(f"[Training Data] Class distribution   : {merged_df['label'].value_counts().sort_index().to_dict()}")
    print("[Note] Labels are provisional weak labels ('weakly_supervised_suggestion'), not manually verified ground truth.")

    return merged_df


if __name__ == "__main__":
    build_training_dataset()
