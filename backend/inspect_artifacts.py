
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "artifacts" / "multimodal" / "data"

files = {
    "balanced_csv": DATA / "structured_data" / "mimic_diabetes_balanced.csv",
    "manifest": DATA / "aligned_embeddings" / "cohort_manifest.csv",
    "structured_embeddings": DATA / "structured_embeddings" / "structured_embeddings.npz",
    "text_embeddings": DATA / "text_embeddings" / "text_embeddings.npz",
    "aligned_embeddings": DATA / "aligned_embeddings" / "aligned_embeddings.npz",
}

print("\n========== CSV INSPECTION ==========\n")

csv_path = files["balanced_csv"]
csv_ids = set()

if csv_path.exists():
    df_ids = pd.read_csv(csv_path, usecols=["subject_id"])
    csv_ids = set(df_ids["subject_id"].dropna().astype(str))
    print("Total CSV rows:", len(df_ids))
    print("Unique CSV patients:", len(csv_ids))
else:
    print("CSV not found.")

print("\n========== MANIFEST INSPECTION ==========\n")

manifest_path = files["manifest"]
manifest_ids = set()

if manifest_path.exists():
    manifest = pd.read_csv(manifest_path)

    print("Manifest columns:", list(manifest.columns))
    print("Manifest rows:", len(manifest))

    if "subject_id" in manifest.columns:
        manifest_ids = set(
            manifest["subject_id"].dropna().astype(str)
        )
        print("Unique manifest patients:", len(manifest_ids))

        print("\nCSV patients missing from manifest:",
              len(csv_ids - manifest_ids))

        print("Manifest patients missing from CSV:",
              len(manifest_ids - csv_ids))

        print("\nCSV-only patient examples:",
              list(csv_ids - manifest_ids)[:10])

        print("Manifest-only patient examples:",
              list(manifest_ids - csv_ids)[:10])

    if "diagnosed" in manifest.columns:
        print("\nManifest label distribution:")
        print(manifest["diagnosed"].value_counts(dropna=False))

else:
    print("Manifest not found.")

print("\n========== EMBEDDING FILE INSPECTION ==========\n")

for name in [
    "structured_embeddings",
    "text_embeddings",
    "aligned_embeddings"
]:
    path = files[name]

    print("\n------------------------------")
    print("FILE:", name)
    print("------------------------------")

    if not path.exists():
        print("File not found:", path)
        continue

    try:
        # These are locally generated project artifacts.
        with np.load(path, allow_pickle=True) as data:
            for key in data.files:
                array = data[key]

                print("\nKey:", key)
                print("Shape:", array.shape)
                print("Dtype:", array.dtype)

                if array.dtype == object:
                    print("Object array detected.")
                    print("Sample:", array.reshape(-1)[:5])
                elif array.size <= 10:
                    print("Values:", array)

    except Exception as error:
        print("Could not inspect this file:", repr(error))

print("\n========== INSPECTION COMPLETED ==========\n")
