
from pathlib import Path
import json
import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "models"
    / "pubmedbert"
)

DATA_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "data"
    / "text_embeddings"
)


print("\n========== PUBMEDBERT ARTIFACT INSPECTION ==========\n")


# ============================================================
# 1. INSPECT MODEL DIRECTORY
# ============================================================

print("--- PUBMEDBERT MODEL FILES ---")

if MODEL_DIR.exists():

    for path in sorted(MODEL_DIR.iterdir()):

        if path.is_file():

            print(
                f"{path.name} | "
                f"{path.stat().st_size / (1024 * 1024):.2f} MB"
            )

else:
    print("MODEL DIRECTORY NOT FOUND")


# ============================================================
# 2. INSPECT TOKENIZER AND MODEL CONFIGURATION
# ============================================================

for filename in [
    "config.json",
    "tokenizer_config.json"
]:

    path = MODEL_DIR / filename

    print(f"\n--- {filename} ---")

    if path.exists():

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            config = json.load(file)

        print(json.dumps(config, indent=4))

    else:
        print("FILE NOT FOUND")


# ============================================================
# 3. INSPECT TEXT EMBEDDINGS
# ============================================================

print("\n--- TEXT EMBEDDINGS ---")

embedding_path = DATA_DIR / "text_embeddings.npz"

if embedding_path.exists():

    with np.load(
        embedding_path,
        allow_pickle=True
    ) as data:

        for key in data.files:

            array = data[key]

            print(
                f"{key}: "
                f"shape={array.shape}, "
                f"dtype={array.dtype}"
            )

else:
    print("text_embeddings.npz NOT FOUND")


# ============================================================
# 4. INSPECT TEXT METADATA
# ============================================================

print("\n--- text_meta.json ---")

meta_path = DATA_DIR / "text_meta.json"

if meta_path.exists():

    with open(
        meta_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    print(json.dumps(metadata, indent=4))

else:
    print("text_meta.json NOT FOUND")


# ============================================================
# 5. INSPECT SHARD FILES
# ============================================================

print("\n--- TEXT EMBEDDING SHARDS ---")

shard_dir = DATA_DIR / "shards"

if shard_dir.exists():

    shard_files = sorted(
        shard_dir.glob("shard_*.npz")
    )

    print("Number of shards:", len(shard_files))

    for path in shard_files[:3]:

        print(
            f"{path.name} | "
            f"{path.stat().st_size / (1024 * 1024):.2f} MB"
        )

    if len(shard_files) > 3:
        print("Additional shards:", len(shard_files) - 3)

else:
    print("SHARD DIRECTORY NOT FOUND")


print("\n========== INSPECTION COMPLETE ==========\n")
