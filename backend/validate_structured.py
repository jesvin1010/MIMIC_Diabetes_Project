
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.structured_service import (
    get_structured_service,
    RAW_FEATURES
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

CSV_PATH = (
    DATA_DIR
    / "structured_data"
    / "mimic_diabetes_balanced.csv"
)

EMBEDDINGS_PATH = (
    DATA_DIR
    / "structured_embeddings"
    / "structured_embeddings.npz"
)

PREPROCESSED_PATH = (
    DATA_DIR
    / "structured_embeddings"
    / "structured_preprocessed_81.npz"
)

BATCH_SIZE = 1024
TOLERANCE = 1e-4


# ============================================================
# HELPER
# ============================================================

def normalize_ids(ids):
    return np.asarray(
        [str(value) for value in ids],
        dtype=str
    )


# ============================================================
# VALIDATION
# ============================================================

def main():

    print("\n========== STRUCTURED SERVICE VALIDATION ==========\n")

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    for path in [
        CSV_PATH,
        EMBEDDINGS_PATH,
        PREPROCESSED_PATH
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("All required files found.")

    # --------------------------------------------------------
    # LOAD RESEARCH EMBEDDINGS
    # --------------------------------------------------------

    saved = np.load(
        EMBEDDINGS_PATH,
        allow_pickle=True
    )

    saved_ids = normalize_ids(
        saved["subject_id"]
    )

    saved_embeddings = np.asarray(
        saved["embedding"],
        dtype=np.float32
    )

    saved_labels = np.asarray(
        saved["diagnosed"]
    )

    # --------------------------------------------------------
    # LOAD ORIGINAL PREPROCESSED FEATURES
    # --------------------------------------------------------

    preprocessed = np.load(
        PREPROCESSED_PATH,
        allow_pickle=True
    )

    original_x = np.asarray(
        preprocessed["x"],
        dtype=np.float32
    )

    original_ids = normalize_ids(
        preprocessed["subject_id"]
    )

    print("\nSaved artifact dimensions:")
    print("Patients:", len(saved_ids))
    print("Embeddings:", saved_embeddings.shape)
    print("Preprocessed features:", original_x.shape)

    # --------------------------------------------------------
    # CHECK UNIQUE IDS
    # --------------------------------------------------------

    if len(np.unique(saved_ids)) != len(saved_ids):
        raise ValueError(
            "Duplicate IDs found in saved embeddings."
        )

    if len(np.unique(original_ids)) != len(original_ids):
        raise ValueError(
            "Duplicate IDs found in preprocessed features."
        )

    # --------------------------------------------------------
    # LOAD ORIGINAL STRUCTURED CSV
    # --------------------------------------------------------

    print("\nLoading structured CSV...")

    df = pd.read_csv(CSV_PATH)

    if "subject_id" not in df.columns:
        raise ValueError(
            "subject_id column missing from CSV."
        )

    missing_features = [
        feature
        for feature in RAW_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing raw features: {missing_features}"
        )

    csv_ids = normalize_ids(
        df["subject_id"].to_numpy()
    )

    if len(np.unique(csv_ids)) != len(csv_ids):
        raise ValueError(
            "Duplicate patient IDs found in structured CSV."
        )

    # --------------------------------------------------------
    # ALIGN CSV TO SAVED EMBEDDING ORDER
    # --------------------------------------------------------

    csv_id_to_index = {
        patient_id: index
        for index, patient_id in enumerate(csv_ids)
    }

    if set(saved_ids) != set(csv_ids):
        raise ValueError(
            "Patient IDs do not match between CSV and embeddings."
        )

    csv_indices = np.asarray(
        [csv_id_to_index[patient_id] for patient_id in saved_ids],
        dtype=np.int64
    )

    df = df.iloc[csv_indices].reset_index(drop=True)

    print("CSV patient alignment: PASS")

    # --------------------------------------------------------
    # ALIGN PREPROCESSED FEATURES
    # --------------------------------------------------------

    preprocessed_id_to_index = {
        patient_id: index
        for index, patient_id in enumerate(original_ids)
    }

    if set(saved_ids) != set(original_ids):
        raise ValueError(
            "Patient IDs do not match between saved artifacts."
        )

    preprocessed_indices = np.asarray(
        [
            preprocessed_id_to_index[patient_id]
            for patient_id in saved_ids
        ],
        dtype=np.int64
    )

    original_x = original_x[preprocessed_indices]

    print("Preprocessed patient alignment: PASS")

    # --------------------------------------------------------
    # CHECK LABEL ALIGNMENT
    # --------------------------------------------------------

    if "diagnosed" not in df.columns:
        raise ValueError(
            "diagnosed column missing from CSV."
        )

    csv_labels = df["diagnosed"].to_numpy()

    if not np.array_equal(
        csv_labels,
        saved_labels
    ):
        raise ValueError(
            "Labels do not match saved embeddings."
        )

    print("Label alignment: PASS")

    # --------------------------------------------------------
    # LOAD STRUCTURED SERVICE
    # --------------------------------------------------------

    print("\nLoading structured service...")

    service = get_structured_service()

    print("Structured service loaded.")

    # --------------------------------------------------------
    # PREPROCESS ORIGINAL RAW FEATURES
    # diagnosed IS NOT INCLUDED AS AN INPUT
    # --------------------------------------------------------

    print("\nRunning preprocessing...")

    raw_df = df[RAW_FEATURES].copy()

    processed = service.preprocessor.transform(
        raw_df
    )

    processed = np.asarray(
        processed,
        dtype=np.float32
    )

    if processed.shape != (len(df), 81):
        raise ValueError(
            f"Unexpected processed shape: {processed.shape}"
        )

    if not np.isfinite(processed).all():
        raise ValueError(
            "Preprocessed features contain non-finite values."
        )

    # Compare preprocessing against saved research features
    preprocessing_diff = np.abs(
        processed - original_x
    )

    max_preprocessing_diff = float(
        preprocessing_diff.max()
    )

    mean_preprocessing_diff = float(
        preprocessing_diff.mean()
    )

    print(
        "Maximum preprocessing difference:",
        f"{max_preprocessing_diff:.10f}"
    )

    print(
        "Mean preprocessing difference:",
        f"{mean_preprocessing_diff:.10f}"
    )

    # --------------------------------------------------------
    # GENERATE EMBEDDINGS IN BATCHES
    # --------------------------------------------------------

    print("\nGenerating structured embeddings...")

    generated_embeddings = []

    for start in range(
        0,
        len(processed),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(processed)
        )

        batch = processed[start:end]

        batch_embeddings = service.encoder.predict(
            batch,
            verbose=0
        )

        batch_embeddings = np.asarray(
            batch_embeddings,
            dtype=np.float32
        )

        generated_embeddings.append(
            batch_embeddings
        )

        if end % 2000 == 0 or end == len(processed):
            print(
                f"Processed {end}/{len(processed)} patients"
            )

    generated_embeddings = np.concatenate(
        generated_embeddings,
        axis=0
    )

    # --------------------------------------------------------
    # COMPARE EMBEDDINGS
    # --------------------------------------------------------

    if generated_embeddings.shape != saved_embeddings.shape:
        raise ValueError(
            "Generated embedding shape does not match saved embeddings."
        )

    embedding_diff = np.abs(
        generated_embeddings - saved_embeddings
    )

    max_embedding_diff = float(
        embedding_diff.max()
    )

    mean_embedding_diff = float(
        embedding_diff.mean()
    )

    print("\n========== VALIDATION RESULTS ==========")

    print("Patients tested:", len(saved_ids))

    print(
        "Generated embedding shape:",
        generated_embeddings.shape
    )

    print(
        "Maximum preprocessing difference:",
        f"{max_preprocessing_diff:.10f}"
    )

    print(
        "Mean preprocessing difference:",
        f"{mean_preprocessing_diff:.10f}"
    )

    print(
        "Maximum embedding difference:",
        f"{max_embedding_diff:.10f}"
    )

    print(
        "Mean embedding difference:",
        f"{mean_embedding_diff:.10f}"
    )

    # --------------------------------------------------------
    # VALIDATION CHECKS
    # --------------------------------------------------------

    print("\n========== CHECKS ==========\n")

    checks = {
        "Patient ID alignment":
            True,

        "Label alignment":
            True,

        "Preprocessing reproduction":
            max_preprocessing_diff < TOLERANCE,

        "Embedding reproduction":
            max_embedding_diff < TOLERANCE,

        "All embeddings finite":
            bool(np.isfinite(generated_embeddings).all())
    }

    all_passed = True

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

        if not passed:
            all_passed = False

    print("\nOverall:", "PASS" if all_passed else "FAIL")

    print("\nValidation completed.\n")

    if not all_passed:
        raise AssertionError(
            "Structured service validation failed."
        )


if __name__ == "__main__":
    main()
