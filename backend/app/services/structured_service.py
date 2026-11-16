
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

STRUCTURED_MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "models"
    / "structured"
)

ENCODER_PATH = (
    STRUCTURED_MODEL_DIR
    / "structured_encoder.keras"
)

PREPROCESSOR_PATH = (
    STRUCTURED_MODEL_DIR
    / "structured_preprocessor.pkl"
)


# ============================================================
# ORIGINAL MODEL INPUT FEATURES
# Keep this order exactly as used during training.
# ============================================================

RAW_FEATURES = [
    "gender",
    "anchor_age",
    "anchor_year",
    "admission_type",
    "admission_location",
    "insurance",
    "marital_status",
    "race",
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


# ============================================================
# STRUCTURED INFERENCE SERVICE
# ============================================================

class StructuredService:

    def __init__(self):

        # ----------------------------------------------------
        # CHECK MODEL FILES
        # ----------------------------------------------------

        if not ENCODER_PATH.exists():
            raise FileNotFoundError(
                f"Structured encoder not found: {ENCODER_PATH}"
            )

        if not PREPROCESSOR_PATH.exists():
            raise FileNotFoundError(
                f"Structured preprocessor not found: {PREPROCESSOR_PATH}"
            )

        # ----------------------------------------------------
        # LOAD DEPENDENCIES
        # ----------------------------------------------------

        import joblib
        import tensorflow as tf

        # ----------------------------------------------------
        # LOAD SAVED PREPROCESSOR
        # ----------------------------------------------------

        self.preprocessor = joblib.load(
            PREPROCESSOR_PATH
        )

        # ----------------------------------------------------
        # LOAD SAVED KERAS ENCODER
        # ----------------------------------------------------

        self.encoder = tf.keras.models.load_model(
            ENCODER_PATH,
            compile=False
        )

        self.encoder.trainable = False

        print(
            "Structured preprocessor loaded successfully."
        )

        print(
            "Structured encoder loaded successfully."
        )

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    def validate_input(self, input_data):

        if not isinstance(input_data, dict):
            raise TypeError(
                "Input must be a dictionary of structured features."
            )

        missing_features = [
            feature
            for feature in RAW_FEATURES
            if feature not in input_data
        ]

        if missing_features:
            raise ValueError(
                f"Missing input features: {missing_features}"
            )

        extra_features = [
            feature
            for feature in input_data
            if feature not in RAW_FEATURES
        ]

        if extra_features:
            raise ValueError(
                f"Unexpected input features: {extra_features}"
            )

        cleaned_data = {}

        for feature in RAW_FEATURES:

            value = input_data[feature]

            if feature in NUMERICAL_FEATURES:

                if value is None or pd.isna(value):
                    cleaned_data[feature] = np.nan

                else:
                    try:
                        cleaned_data[feature] = float(value)

                    except (TypeError, ValueError):
                        raise ValueError(
                            f"Feature '{feature}' must be numeric or missing."
                        )

            else:
                cleaned_data[feature] = (
                    np.nan if value is None else value
                )

        return cleaned_data

    # ========================================================
    # GENERATE STRUCTURED EMBEDDING
    # ========================================================

    def generate_embedding(self, input_data):

        # ----------------------------------------------------
        # VALIDATE INPUT
        # ----------------------------------------------------

        cleaned_data = self.validate_input(
            input_data
        )

        # ----------------------------------------------------
        # CREATE DATAFRAME IN ORIGINAL FEATURE ORDER
        # ----------------------------------------------------

        input_df = pd.DataFrame(
            [cleaned_data],
            columns=RAW_FEATURES
        )

        # ----------------------------------------------------
        # APPLY SAVED PREPROCESSOR
        # Output should contain 81 features.
        # ----------------------------------------------------

        processed_data = self.preprocessor.transform(
            input_df
        )

        processed_data = np.asarray(
            processed_data,
            dtype=np.float32
        )

        if processed_data.shape != (1, 81):
            raise ValueError(
                "Unexpected preprocessed shape: "
                f"{processed_data.shape}. Expected (1, 81)."
            )

        if not np.isfinite(processed_data).all():
            raise ValueError(
                "Preprocessed input contains non-finite values."
            )

        # ----------------------------------------------------
        # GENERATE 32-DIMENSIONAL EMBEDDING
        # ----------------------------------------------------

        embedding = self.encoder.predict(
            processed_data,
            verbose=0
        )

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        )

        # ----------------------------------------------------
        # VALIDATE EMBEDDING
        # ----------------------------------------------------

        if embedding.shape != (1, 32):
            raise ValueError(
                "Unexpected structured embedding shape: "
                f"{embedding.shape}. Expected (1, 32)."
            )

        if not np.isfinite(embedding).all():
            raise ValueError(
                "Structured embedding contains non-finite values."
            )

        # ----------------------------------------------------
        # RETURN RESULT
        # ----------------------------------------------------

        return {
            "embedding": embedding[0].tolist(),
            "embedding_dim": 32,
            "preprocessed_dim": 81
        }


# ============================================================
# CACHED SERVICE INSTANCE
# ============================================================

_structured_service = None


def get_structured_service():

    global _structured_service

    if _structured_service is None:
        _structured_service = StructuredService()

    return _structured_service
