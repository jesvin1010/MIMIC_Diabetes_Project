
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FUSION_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "models"
    / "attention_fusion"
)

print("\n========== FUSION ARTIFACT INSPECTION ==========\n")

# Inspect standardisation parameters
standardiser_path = FUSION_DIR / "standardisers.npz"

if standardiser_path.exists():
    with np.load(standardiser_path, allow_pickle=False) as data:
        print("STANDARDISERS:")
        for key in data.files:
            arr = data[key]
            print(key, "->", arr.shape, arr.dtype)
else:
    print("standardisers.npz not found.")

# Inspect saved model checkpoints
for filename in ["attention_fusion.pt", "model_state.pt"]:
    path = FUSION_DIR / filename

    print("\n==========", filename, "==========")

    if not path.exists():
        print("File not found.")
        continue

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if isinstance(checkpoint, dict):
            print("Checkpoint keys:", list(checkpoint.keys()))

            for key, value in checkpoint.items():
                if isinstance(value, torch.Tensor):
                    print(key, "->", tuple(value.shape), value.dtype)
                elif isinstance(value, dict):
                    print(key, "-> nested dictionary")
                    for subkey, subvalue in value.items():
                        if isinstance(subvalue, torch.Tensor):
                            print(
                                "  ", subkey,
                                "->", tuple(subvalue.shape)
                            )
                else:
                    print(key, "->", type(value).__name__)
        else:
            print("Checkpoint type:", type(checkpoint).__name__)

    except Exception as error:
        print("Inspection error:", repr(error))

print("\nInspection completed.")
