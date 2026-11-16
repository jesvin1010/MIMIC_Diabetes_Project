
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREPROCESSOR_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "models"
    / "structured"
    / "structured_preprocessor.pkl"
)

preprocessor = joblib.load(PREPROCESSOR_PATH)

print("\n========== PREPROCESSOR INSPECTION ==========\n")

print("Input features:")
print(list(preprocessor.feature_names_in_))

print("\n========== TRANSFORMERS ==========\n")

for name, transformer, columns in preprocessor.transformers_:

    print("\nTransformer:", name)
    print("Columns:", list(columns) if not isinstance(columns, str) else columns)

    if hasattr(transformer, "named_steps"):

        for step_name, step in transformer.named_steps.items():

            print("\n  Pipeline step:", step_name)
            print("  Object:", step)

    if hasattr(transformer, "categories_"):

        print("\n  Categories:")

        for column, categories in zip(columns, transformer.categories_):
            print(" ", column, ":", list(categories))

print("\n========== OUTPUT FEATURE NAMES ==========\n")

print(list(preprocessor.get_feature_names_out()))

print("\n========== OUTPUT DIMENSION ==========\n")

print(len(preprocessor.get_feature_names_out()))

print("\nInspection completed.")
