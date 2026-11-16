
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

STRUCTURED_CSV = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "data"
    / "structured_data"
    / "mimic_diabetes_balanced.csv"
)


NUMERICAL_FEATURES = [
    "anchor_age",
    "anchor_year",
    "BMI",
    "glucose",
    "hba1c",
    "BMI_measured",
    "glucose_measured",
    "hba1c_measured",
    "systolic_bp",
    "diastolic_bp",
    "weight_lbs",
    "BP_measured",
    "weight_measured",
    "BMI_missing",
    "glucose_missing",
    "hba1c_missing",
    "BP_missing",
    "weight_missing"
]


CATEGORICAL_FEATURES = [
    "gender",
    "admission_type",
    "admission_location",
    "insurance",
    "marital_status",
    "race"
]


DEMO_CLINICAL_NOTE = (
    "Synthetic demonstration note for software testing only. "
    "The patient reports increased thirst and frequent urination. "
    "This fabricated note is not a real clinical record."
)


class DemoRecordService:

    def __init__(self):

        self.structured_data = None

    def get_demo_record(self):

        if self.structured_data is None:

            if not STRUCTURED_CSV.exists():
                raise FileNotFoundError(
                    "Structured research dataset was not found."
                )

            data = pd.read_csv(STRUCTURED_CSV)

            structured_data = {}

            for feature in NUMERICAL_FEATURES:

                value = data[feature].median()

                structured_data[feature] = (
                    float(value)
                    if pd.notna(value)
                    else None
                )

            for feature in CATEGORICAL_FEATURES:

                modes = data[feature].mode(dropna=True)

                structured_data[feature] = (
                    str(modes.iloc[0])
                    if not modes.empty
                    else None
                )

            if len(structured_data) != 24:
                raise ValueError(
                    "Demo structured input must contain 24 features."
                )

            if "diagnosed" in structured_data:
                raise ValueError(
                    "Diagnosis labels cannot be model inputs."
                )

            if "subject_id" in structured_data:
                raise ValueError(
                    "Research patient identifiers cannot be model inputs."
                )

            self.structured_data = structured_data

        return {
            "record_id": "synthetic_demo_001",
            "record_name": "Synthetic Demonstration Record",
            "record_type": "synthetic",
            "structured_data": self.structured_data.copy(),
            "clinical_note": DEMO_CLINICAL_NOTE
        }


_demo_record_service = None


def get_demo_record_service():

    global _demo_record_service

    if _demo_record_service is None:
        _demo_record_service = DemoRecordService()

    return _demo_record_service
