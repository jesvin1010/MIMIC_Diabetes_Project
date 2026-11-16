
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from app.services.text_service import generate_text_embedding


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEXT_CSV = (
    PROJECT_ROOT
    / "artifacts/multimodal/data/unstructured_data"
    / "mimic_diabetes_discharge_cleaned.csv"
)

EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "artifacts/multimodal/data/text_embeddings"
    / "text_embeddings.npz"
)

N_SAMPLES = 25
CSV_CHUNK_SIZE = 250


# --------------------------------------------------
# LOAD RESEARCH EMBEDDINGS
# --------------------------------------------------

print("\n========== EXTENDED TEXT VALIDATION ==========\n")

with np.load(EMBEDDINGS_FILE, allow_pickle=False) as saved:

    saved_ids = saved["subject_id"].astype(str)
    saved_embeddings = saved["embedding"]
    saved_chunks = saved["n_chunks"]
    saved_tokens = saved["n_tokens"]
    saved_hashes = saved["text_hash"]

n_patients = len(saved_ids)

sample_indices = np.linspace(
    0,
    n_patients - 1,
    N_SAMPLES,
    dtype=int
)

sample_ids = saved_ids[sample_indices]

print("Research cohort:", n_patients)
print("Patients selected:", len(sample_ids))


# --------------------------------------------------
# LOAD ONLY SELECTED PATIENT NOTES
# --------------------------------------------------

print("\nSearching for selected clinical notes...")

notes = {}

reader = pd.read_csv(
    TEXT_CSV,
    usecols=["subject_id", "text"],
    dtype={"subject_id": str},
    chunksize=CSV_CHUNK_SIZE
)

sample_id_set = set(sample_ids)

for frame in reader:

    matched = frame[
        frame["subject_id"].isin(sample_id_set)
    ]

    for _, row in matched.iterrows():

        patient_id = str(row["subject_id"])

        notes[patient_id] = str(row["text"])

    if len(notes) == N_SAMPLES:
        break


if len(notes) != N_SAMPLES:

    missing = sample_id_set - set(notes)

    raise ValueError(
        f"Missing clinical notes for: {missing}"
    )


# --------------------------------------------------
# RUN VALIDATION
# --------------------------------------------------

results = []

for position, patient_id in enumerate(sample_ids):

    print(
        f"\nPatient {position + 1}/{N_SAMPLES}: "
        f"{patient_id}"
    )

    text = notes[patient_id]

    actual_hash = hashlib.sha1(
        text.encode("utf-8", "ignore")
    ).hexdigest()[:16]

    expected_hash = str(
        saved_hashes[sample_indices[position]]
    )

    if actual_hash != expected_hash:
        raise ValueError(
            f"Text hash mismatch: {patient_id}"
        )

    output = generate_text_embedding(text)

    actual = np.asarray(
        output["embedding"],
        dtype=np.float32
    )

    expected = saved_embeddings[
        sample_indices[position]
    ].astype(np.float32)

    max_diff = float(
        np.max(np.abs(actual - expected))
    )

    mean_diff = float(
        np.mean(np.abs(actual - expected))
    )

    cosine = float(
        np.dot(actual, expected)
        / (
            np.linalg.norm(actual)
            * np.linalg.norm(expected)
            + 1e-12
        )
    )

    chunks_match = (
        output["n_chunks"]
        == int(saved_chunks[sample_indices[position]])
    )

    tokens_match = (
        output["n_tokens"]
        == int(saved_tokens[sample_indices[position]])
    )

    results.append({
        "patient_id": patient_id,
        "chunks_match": chunks_match,
        "tokens_match": tokens_match,
        "max_difference": max_diff,
        "mean_difference": mean_diff,
        "cosine_similarity": cosine
    })

    print(
        f"Chunks match: {chunks_match} | "
        f"Tokens match: {tokens_match}"
    )

    print(
        f"Max difference: {max_diff:.8f} | "
        f"Mean difference: {mean_diff:.8f}"
    )

    print(f"Cosine similarity: {cosine:.9f}")


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

df = pd.DataFrame(results)

print("\n========== FINAL SUMMARY ==========\n")

print("Patients tested:", len(df))

print(
    "Chunk count matches:",
    int(df["chunks_match"].sum()),
    "/",
    len(df)
)

print(
    "Token count matches:",
    int(df["tokens_match"].sum()),
    "/",
    len(df)
)

print(
    "Maximum embedding difference:",
    f"{df['max_difference'].max():.8f}"
)

print(
    "Mean embedding difference:",
    f"{df['mean_difference'].mean():.8f}"
)

print(
    "Minimum cosine similarity:",
    f"{df['cosine_similarity'].min():.9f}"
)

print(
    "All outputs finite:",
    bool(
        np.isfinite(
            df[
                [
                    "max_difference",
                    "mean_difference",
                    "cosine_similarity"
                ]
            ].to_numpy()
        ).all()
    )
)

print("\n========== VALIDATION COMPLETE ==========")
