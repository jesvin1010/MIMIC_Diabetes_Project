
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "data"
    / "structured_embeddings"
)

FILES = [
    "structured_embeddings.npz",
    "structured_encoder_weights.npz",
    "structured_preprocessed_81.npz",
]

print("\n========== STRUCTURED ARTIFACT INSPECTION ==========\n")

for filename in FILES:

    path = DATA_DIR / filename

    print(f"\n--- {filename} ---")

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    try:
        with np.load(path, allow_pickle=True) as data:

            for key in data.files:

                array = data[key]

                print(
                    f"{key}: "
                    f"shape={array.shape}, "
                    f"dtype={array.dtype}"
                )

                if array.dtype == object:
                    print("  Contains object-type data.")

    except Exception as error:
        print(f"ERROR: {error}")

# ------------------------------------------------------
# METADATA
# ------------------------------------------------------

meta_path = DATA_DIR / "structured_meta.json"

print("\n--- structured_meta.json ---")

if meta_path.exists():

    with open(meta_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    print(json.dumps(metadata, indent=4))

else:
    print("Metadata file not found.")

print("\n========== INSPECTION COMPLETE ==========\n")
