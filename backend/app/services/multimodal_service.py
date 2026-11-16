
import numpy as np

from app.services.structured_service import (
    get_structured_service
)

from app.services.text_service import (
    generate_text_embedding
)

from app.services.fusion_service import (
    get_fusion_service
)


class MultimodalService:

    def __init__(self):

        self.structured_service = None
        self.fusion_service = None

    # ========================================================
    # GENERATE MULTIMODAL PREDICTION
    # ========================================================

    def predict(self, structured_data, clinical_note):

        # ----------------------------------------------------
        # VALIDATE CLINICAL NOTE
        # ----------------------------------------------------

        if (
            not isinstance(clinical_note, str)
            or not clinical_note.strip()
        ):
            raise ValueError(
                "A non-empty clinical note is required "
                "for multimodal prediction."
            )

        # ----------------------------------------------------
        # STRUCTURED EMBEDDING
        # ----------------------------------------------------

        if self.structured_service is None:

            self.structured_service = (
                get_structured_service()
            )

        structured_result = (
            self.structured_service.generate_embedding(
                structured_data
            )
        )

        structured_embedding = np.asarray(
            structured_result["embedding"],
            dtype=np.float32
        )

        # ----------------------------------------------------
        # TEXT EMBEDDING
        # ----------------------------------------------------

        text_result = generate_text_embedding(
            clinical_note
        )

        text_embedding = np.asarray(
            text_result["embedding"],
            dtype=np.float32
        )

        # ----------------------------------------------------
        # VALIDATE EMBEDDINGS
        # ----------------------------------------------------

        if structured_embedding.shape != (32,):
            raise ValueError(
                "Invalid structured embedding dimension."
            )

        if text_embedding.shape != (768,):
            raise ValueError(
                "Invalid text embedding dimension."
            )

        if not np.isfinite(structured_embedding).all():
            raise ValueError(
                "Structured embedding contains invalid values."
            )

        if not np.isfinite(text_embedding).all():
            raise ValueError(
                "Text embedding contains invalid values."
            )

        # ----------------------------------------------------
        # ATTENTION FUSION PREDICTION
        # ----------------------------------------------------

        if self.fusion_service is None:

            self.fusion_service = (
                get_fusion_service()
            )

        fusion_result = self.fusion_service.predict(
            structured_embedding,
            text_embedding
        )

        # ----------------------------------------------------
        # FINAL RESULT
        # ----------------------------------------------------

        return {
            "prediction": {
                "predicted_class": fusion_result[
                    "predicted_class"
                ],

                "predicted_label": (
                    "Type 2 Diabetes"
                    if fusion_result["predicted_class"] == 1
                    else "Non-Diabetic"
                ),

                "probability": fusion_result[
                    "probability"
                ],

                "threshold": fusion_result[
                    "threshold"
                ]
            },

            "attention": fusion_result["attention"],

            "model": {
                "name": fusion_result["model_name"],
                "structured_embedding_dim": (
                    structured_result["embedding_dim"]
                ),
                "text_embedding_dim": (
                    text_result["embedding_dim"]
                ),
                "text_chunks": text_result["n_chunks"],
                "text_tokens": text_result["n_tokens"]
            }
        }


# ============================================================
# CACHED MULTIMODAL SERVICE
# ============================================================

_multimodal_service = None


def get_multimodal_service():

    global _multimodal_service

    if _multimodal_service is None:
        _multimodal_service = MultimodalService()

    return _multimodal_service
