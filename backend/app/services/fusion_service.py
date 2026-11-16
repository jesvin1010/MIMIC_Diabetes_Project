
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

FUSION_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "models"
    / "attention_fusion"
)


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def projection(d_in, d, drop):
    return nn.Sequential(
        nn.Linear(d_in, d),
        nn.LayerNorm(d),
        nn.GELU(),
        nn.Dropout(drop)
    )


def head(d_in, d_hidden, drop):
    return nn.Sequential(
        nn.Linear(d_in, d_hidden),
        nn.ReLU(),
        nn.Dropout(drop),
        nn.Linear(d_hidden, 1)
    )


class AttentionFusion(nn.Module):

    def __init__(
        self,
        d_s,
        d_t,
        hp,
        active=("structured", "text")
    ):
        super().__init__()

        d = hp["hidden"]

        self.proj_s = projection(
            d_s,
            d,
            hp["dropout"]
        )

        self.proj_t = projection(
            d_t,
            d,
            hp["dropout"]
        )

        self.att_w = nn.Linear(
            d,
            hp["attention_hidden"]
        )

        self.att_v = nn.Linear(
            hp["attention_hidden"],
            1,
            bias=False
        )

        self.modality_bias = nn.Parameter(
            torch.zeros(2)
        )

        self.head = head(
            d,
            d // 2,
            hp["dropout"]
        )

        self.register_buffer(
            "active_mask",
            torch.tensor([
                "structured" in active,
                "text" in active
            ])
        )

    def attend(self, s, t, active=None):

        h = torch.stack(
            [
                self.proj_s(s),
                self.proj_t(t)
            ],
            dim=1
        )

        scores = (
            self.att_v(
                torch.tanh(self.att_w(h))
            ).squeeze(-1)
            + self.modality_bias
        )

        mask = (
            self.active_mask
            if active is None
            else torch.as_tensor(
                active,
                device=h.device
            )
        )

        alpha = torch.softmax(
            scores.masked_fill(
                ~mask,
                float("-inf")
            ),
            dim=1
        )

        fused = (
            alpha.unsqueeze(-1) * h
        ).sum(dim=1)

        logits = self.head(fused).squeeze(-1)

        return logits, alpha

    def forward(self, s, t, active=None):
        return self.attend(s, t, active)[0]


# ============================================================
# FUSION INFERENCE SERVICE
# ============================================================

class FusionService:

    def __init__(self):

        self.device = torch.device("cpu")

        config_path = FUSION_DIR / "model_config.json"
        state_path = FUSION_DIR / "model_state.pt"
        standardiser_path = FUSION_DIR / "standardisers.npz"

        # ----------------------------------------------------
        # LOAD MODEL CONFIGURATION
        # ----------------------------------------------------

        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        if self.config["class"] != "AttentionFusion":
            raise ValueError(
                "Unexpected fusion model architecture."
            )

        self.threshold = float(
            self.config["threshold"]
        )

        # ----------------------------------------------------
        # LOAD STANDARDISATION PARAMETERS
        # ----------------------------------------------------

        self.standardisers = np.load(
            standardiser_path,
            allow_pickle=False
        )

        self.structured_mean = self.standardisers[
            "structured_mean"
        ]

        self.structured_scale = self.standardisers[
            "structured_scale"
        ]

        self.text_mean = self.standardisers[
            "text_mean"
        ]

        self.text_scale = self.standardisers[
            "text_scale"
        ]

        # Validate standardisation parameters
        if (
            not np.isfinite(self.structured_scale).all()
            or np.any(self.structured_scale == 0)
        ):
            raise ValueError(
                "Invalid structured standardisation scale."
            )

        if (
            not np.isfinite(self.text_scale).all()
            or np.any(self.text_scale == 0)
        ):
            raise ValueError(
                "Invalid text standardisation scale."
            )

        # ----------------------------------------------------
        # INITIALISE MODEL
        # ----------------------------------------------------

        self.model = AttentionFusion(
            self.config["d_structured"],
            self.config["d_text"],
            self.config["hp"]
        ).to(self.device)

        # ----------------------------------------------------
        # LOAD SAVED WEIGHTS
        # ----------------------------------------------------

        state_dict = torch.load(
            state_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict)

        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        print("Attention fusion model loaded successfully.")

    # ========================================================
    # PREDICTION
    # ========================================================

    @torch.inference_mode()
    def predict(
        self,
        structured_embedding,
        text_embedding
    ):

        # ----------------------------------------------------
        # CONVERT INPUTS TO FLOAT32
        # ----------------------------------------------------

        structured_embedding = np.asarray(
            structured_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        text_embedding = np.asarray(
            text_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        # ----------------------------------------------------
        # VALIDATE DIMENSIONS
        # ----------------------------------------------------

        if structured_embedding.shape[1] != 32:
            raise ValueError(
                "Structured embedding must contain 32 features."
            )

        if text_embedding.shape[1] != 768:
            raise ValueError(
                "Text embedding must contain 768 features."
            )

        # ----------------------------------------------------
        # VALIDATE INPUT VALUES
        # ----------------------------------------------------

        if not np.isfinite(structured_embedding).all():
            raise ValueError(
                "Structured embedding contains invalid values."
            )

        if not np.isfinite(text_embedding).all():
            raise ValueError(
                "Text embedding contains invalid values."
            )

        # ----------------------------------------------------
        # STANDARDISE INPUT EMBEDDINGS
        # IMPORTANT: CAST RESULTS TO FLOAT32
        # ----------------------------------------------------

        zs = (
            (
                structured_embedding
                - self.structured_mean
            )
            / self.structured_scale
        ).astype(np.float32)

        zt = (
            (
                text_embedding
                - self.text_mean
            )
            / self.text_scale
        ).astype(np.float32)

        # ----------------------------------------------------
        # CONVERT TO PYTORCH TENSORS
        # ----------------------------------------------------

        s_tensor = torch.from_numpy(
            zs
        ).to(
            device=self.device,
            dtype=torch.float32
        )

        t_tensor = torch.from_numpy(
            zt
        ).to(
            device=self.device,
            dtype=torch.float32
        )

        # ----------------------------------------------------
        # MODEL INFERENCE
        # ----------------------------------------------------

        logits, attention = self.model.attend(
            s_tensor,
            t_tensor
        )

        probability = torch.sigmoid(
            logits
        ).item()

        predicted_class = int(
            probability >= self.threshold
        )

        # ----------------------------------------------------
        # RETURN RESULTS
        # ----------------------------------------------------

        return {
            "predicted_class": predicted_class,
            "probability": float(probability),
            "threshold": self.threshold,

            "attention": {
                "structured": float(
                    attention[0, 0].item()
                ),

                "text": float(
                    attention[0, 1].item()
                )
            },

            "model_name": "attention_fusion"
        }


# ============================================================
# CACHED SERVICE INSTANCE
# ============================================================

_fusion_service = None


def get_fusion_service():

    global _fusion_service

    if _fusion_service is None:
        _fusion_service = FusionService()

    return _fusion_service
