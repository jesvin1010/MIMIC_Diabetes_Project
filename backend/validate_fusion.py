
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.fusion_service import get_fusion_service


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MM_ROOT = PROJECT_ROOT / "artifacts" / "multimodal"

ALIGNED_PATH = (
    MM_ROOT / "data" / "aligned_embeddings"
    / "aligned_embeddings.npz"
)

PREDICTIONS_PATH = (
    MM_ROOT / "results" / "predictions_all_patients.csv"
)

TOLERANCE = 1e-4


# --------------------------------------------------
# CHECK FILES
# --------------------------------------------------

print("\n========== FUSION SERVICE VALIDATION ==========\n")

for path in [ALIGNED_PATH, PREDICTIONS_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

print("Aligned embeddings:", ALIGNED_PATH.exists())
print("Saved predictions:", PREDICTIONS_PATH.exists())


# --------------------------------------------------
# LOAD RESEARCH DATA
# --------------------------------------------------

aligned = np.load(ALIGNED_PATH, allow_pickle=True)

subject_ids = aligned["subject_id"].astype(str)
structured = aligned["structured"].astype(np.float32)
text = aligned["text"].astype(np.float32)
labels = aligned["y"].astype(int)

predictions = pd.read_csv(
    PREDICTIONS_PATH,
    dtype={"subject_id": str}
)

required_columns = {
    "subject_id",
    "y",
    "prob_attention_fusion"
}

if not required_columns.issubset(predictions.columns):
    raise ValueError(
        f"Missing prediction columns: "
        f"{required_columns - set(predictions.columns)}"
    )

if len(set(subject_ids)) != len(subject_ids):
    raise ValueError("Duplicate IDs in aligned embeddings.")

if predictions["subject_id"].duplicated().any():
    raise ValueError("Duplicate IDs in saved predictions.")

print("\nLoaded patients:", len(subject_ids))
print("Structured shape:", structured.shape)
print("Text shape:", text.shape)


# --------------------------------------------------
# ALIGN SAVED PREDICTIONS BY PATIENT ID
# --------------------------------------------------

predictions = predictions.set_index("subject_id")

missing_ids = set(subject_ids) - set(predictions.index)

if missing_ids:
    raise ValueError(
        f"{len(missing_ids)} aligned patients are missing "
        "from the saved predictions."
    )

predictions = predictions.loc[subject_ids]

saved_labels = predictions["y"].to_numpy(dtype=int)
saved_probabilities = predictions[
    "prob_attention_fusion"
].to_numpy(dtype=float)

if not np.array_equal(labels, saved_labels):
    raise ValueError("Labels do not match between research files.")


# --------------------------------------------------
# LOAD FLASK FUSION SERVICE
# --------------------------------------------------

print("\nLoading Flask fusion service...")

service = get_fusion_service()

print("Fusion service loaded.")
print("Decision threshold:", service.threshold)


# --------------------------------------------------
# RUN INFERENCE
# --------------------------------------------------

new_probabilities = []
new_predictions = []
structured_attention = []
text_attention = []

print("\nRunning inference...")

for i in range(len(subject_ids)):

    result = service.predict(
        structured[i],
        text[i]
    )

    new_probabilities.append(result["probability"])
    new_predictions.append(result["predicted_class"])

    structured_attention.append(
        result["attention"]["structured"]
    )

    text_attention.append(
        result["attention"]["text"]
    )

    if (i + 1) % 1000 == 0:
        print(f"Processed {i + 1}/{len(subject_ids)} patients")


new_probabilities = np.asarray(new_probabilities)
new_predictions = np.asarray(new_predictions)

# Original research classification
saved_predictions = (
    saved_probabilities >= service.threshold
).astype(int)


# --------------------------------------------------
# COMPARE RESULTS
# --------------------------------------------------

probability_differences = np.abs(
    new_probabilities - saved_probabilities
)

max_difference = float(probability_differences.max())
mean_difference = float(probability_differences.mean())

classification_agreement = float(
    np.mean(new_predictions == saved_predictions)
)

attention_sum_error = float(
    np.max(
        np.abs(
            np.asarray(structured_attention)
            + np.asarray(text_attention) - 1
        )
    )
)


# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\n========== VALIDATION RESULTS ==========\n")

print("Patients tested:", len(subject_ids))

print(
    "Maximum probability difference:",
    f"{max_difference:.10f}"
)

print(
    "Mean probability difference:",
    f"{mean_difference:.10f}"
)

print(
    "Classification agreement:",
    f"{classification_agreement * 100:.4f}%"
)

print(
    "Maximum attention sum error:",
    f"{attention_sum_error:.10f}"
)

print("\n========== CHECKS ==========\n")

checks = {
    "Probability reproduction": max_difference < TOLERANCE,
    "Classification agreement": np.array_equal(
        new_predictions,
        saved_predictions
    ),
    "Attention weights sum to one": attention_sum_error < 1e-5,
    "All probabilities are finite": np.isfinite(
        new_probabilities
    ).all()
}

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

print("\nOverall:", "PASS" if all(checks.values()) else "CHECK FAILED")

print("\nValidation completed.")
