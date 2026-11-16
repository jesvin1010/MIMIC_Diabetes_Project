
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.multimodal_service import (
    get_multimodal_service
)

from app.services.fusion_service import (
    get_fusion_service
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "data"
)

STRUCTURED_CSV = (
    DATA_DIR
    / "structured_data"
    / "mimic_diabetes_balanced.csv"
)

TEXT_CSV = (
    DATA_DIR
    / "unstructured_data"
    / "mimic_diabetes_discharge_cleaned.csv"
)

ALIGNED_FILE = (
    DATA_DIR
    / "aligned_embeddings"
    / "aligned_embeddings.npz"
)

N_SAMPLES = 5


# ============================================================
# LOAD ALIGNED RESEARCH EMBEDDINGS
# ============================================================

print("\n========== MULTIMODAL VALIDATION ==========\n")

with np.load(ALIGNED_FILE, allow_pickle=True) as saved:

    print("Available aligned arrays:", saved.files)

    subject_ids = saved["subject_id"].astype(str)

    structured_key = next(
        key for key in saved.files
        if saved[key].ndim == 2
        and saved[key].shape[1] == 32
    )

    text_key = next(
        key for key in saved.files
        if saved[key].ndim == 2
        and saved[key].shape[1] == 768
    )

    saved_structured = saved[structured_key]
    saved_text = saved[text_key]

print("Structured embeddings:", saved_structured.shape)
print("Text embeddings:", saved_text.shape)
print("Research patients:", len(subject_ids))


# ============================================================
# SELECT FIVE DISTRIBUTED PATIENTS
# ============================================================

sample_indices = np.linspace(
    0,
    len(subject_ids) - 1,
    N_SAMPLES,
    dtype=int
)

sample_ids = subject_ids[sample_indices]

print("\nSelected patients:")

for patient_id in sample_ids:
    print(patient_id)


# ============================================================
# LOAD MATCHING RAW STRUCTURED DATA
# ============================================================

print("\nLoading selected structured records...")

sample_id_set = set(sample_ids)

structured_records = {}

reader = pd.read_csv(
    STRUCTURED_CSV,
    dtype={"subject_id": str},
    chunksize=1000
)

for frame in reader:

    matched = frame[
        frame["subject_id"].isin(sample_id_set)
    ]

    for _, row in matched.iterrows():

        patient_id = str(row["subject_id"])

        structured_records[patient_id] = (
        row.drop(labels=["subject_id", "diagnosed"]).to_dict()
        )

    if len(structured_records) == N_SAMPLES:
        break


if len(structured_records) != N_SAMPLES:

    raise ValueError(
        "Could not find all selected structured records."
    )


# ============================================================
# LOAD MATCHING CLINICAL NOTES
# ============================================================

print("\nLoading selected clinical notes...")

clinical_notes = {}

reader = pd.read_csv(
    TEXT_CSV,
    usecols=["subject_id", "text"],
    dtype={"subject_id": str},
    chunksize=250
)

for frame in reader:

    matched = frame[
        frame["subject_id"].isin(sample_id_set)
    ]

    for _, row in matched.iterrows():

        patient_id = str(row["subject_id"])

        clinical_notes[patient_id] = str(row["text"])

    if len(clinical_notes) == N_SAMPLES:
        break


if len(clinical_notes) != N_SAMPLES:

    raise ValueError(
        "Could not find all selected clinical notes."
    )


# ============================================================
# INITIALISE SERVICES
# ============================================================

multimodal_service = get_multimodal_service()
fusion_service = get_fusion_service()


# ============================================================
# VALIDATE COMPLETE PIPELINE
# ============================================================

results = []

for position, patient_id in enumerate(sample_ids):

    print(
        f"\nTesting patient {position + 1}/{N_SAMPLES}: "
        f"{patient_id}"
    )

    # --------------------------------------------------------
    # GENERATE COMPLETE MULTIMODAL PREDICTION
    # --------------------------------------------------------

    output = multimodal_service.predict(
        structured_data=structured_records[patient_id],
        clinical_note=clinical_notes[patient_id]
    )

    # --------------------------------------------------------
    # GET ORIGINAL SAVED EMBEDDINGS
    # --------------------------------------------------------

    expected_structured = saved_structured[
        sample_indices[position]
    ].astype(np.float32)

    expected_text = saved_text[
        sample_indices[position]
    ].astype(np.float32)

    # --------------------------------------------------------
    # REGENERATE EMBEDDINGS FOR COMPARISON
    # --------------------------------------------------------

    structured_result = (
        multimodal_service.structured_service.generate_embedding(
            structured_records[patient_id]
        )
    )

    text_result = (
        __import__(
            "app.services.text_service",
            fromlist=["generate_text_embedding"]
        ).generate_text_embedding(
            clinical_notes[patient_id]
        )
    )

    actual_structured = np.asarray(
        structured_result["embedding"],
        dtype=np.float32
    )

    actual_text = np.asarray(
        text_result["embedding"],
        dtype=np.float32
    )

    # --------------------------------------------------------
    # EMBEDDING DIFFERENCES
    # --------------------------------------------------------

    structured_diff = float(
        np.max(
            np.abs(actual_structured - expected_structured)
        )
    )

    text_diff = float(
        np.max(
            np.abs(actual_text - expected_text)
        )
    )

    # --------------------------------------------------------
    # EXPECTED PREDICTION FROM SAVED EMBEDDINGS
    # --------------------------------------------------------

    expected_prediction = fusion_service.predict(
        expected_structured,
        expected_text
    )

    actual_probability = output[
        "prediction"
    ]["probability"]

    expected_probability = expected_prediction[
        "probability"
    ]

    probability_diff = abs(
        actual_probability - expected_probability
    )

    classification_match = (
        output["prediction"]["predicted_class"]
        == expected_prediction["predicted_class"]
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print(
        "Structured embedding max difference:",
        f"{structured_diff:.8f}"
    )

    print(
        "Text embedding max difference:",
        f"{text_diff:.8f}"
    )

    print(
        "Integrated probability:",
        f"{actual_probability:.8f}"
    )

    print(
        "Research embedding probability:",
        f"{expected_probability:.8f}"
    )

    print(
        "Probability difference:",
        f"{probability_diff:.8f}"
    )

    print(
        "Classification agreement:",
        classification_match
    )

    print(
        "Attention:",
        output["attention"]
    )

    results.append({
        "patient_id": patient_id,
        "structured_max_diff": structured_diff,
        "text_max_diff": text_diff,
        "probability_diff": probability_diff,
        "classification_match": classification_match
    })


# ============================================================
# FINAL SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

print("\n========== FINAL VALIDATION SUMMARY ==========\n")

print("Patients tested:", len(results_df))

print(
    "Maximum structured difference:",
    f"{results_df['structured_max_diff'].max():.8f}"
)

print(
    "Maximum text difference:",
    f"{results_df['text_max_diff'].max():.8f}"
)

print(
    "Maximum probability difference:",
    f"{results_df['probability_diff'].max():.8f}"
)

print(
    "Classification agreement:",
    int(results_df["classification_match"].sum()),
    "/",
    len(results_df)
)

print("\nDetailed results:")
print(results_df.to_string(index=False))

print("\n========== VALIDATION COMPLETE ==========")
