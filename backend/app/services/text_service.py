
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "models"
    / "pubmedbert"
)

MAX_LENGTH = 512
OVERLAP = 64
CONTENT_LENGTH = MAX_LENGTH - 2
STRIDE = CONTENT_LENGTH - OVERLAP

EMBEDDING_DIM = 768
BATCH_SIZE = 16


class TextInferenceService:

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.torch = None
        self.device = None

    # --------------------------------------------------
    # LOAD MODEL LAZILY
    # --------------------------------------------------

    def _load_model(self):

        if self.model is not None:
            return

        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        if not MODEL_DIR.exists():
            raise FileNotFoundError(
                f"PubMedBERT model directory not found: {MODEL_DIR}"
            )

        self.torch = torch
        self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )

        self.model.to(self.device)
        self.model.eval()

        if self.model.config.hidden_size != EMBEDDING_DIM:
            raise ValueError(
                "Unexpected PubMedBERT embedding dimension."
            )

        if self.tokenizer.cls_token_id is None:
            raise ValueError("Tokenizer CLS token is missing.")

        if self.tokenizer.sep_token_id is None:
            raise ValueError("Tokenizer SEP token is missing.")

    # --------------------------------------------------
    # CHUNK TOKEN IDS
    # --------------------------------------------------

    def _chunk_token_ids(self, token_ids):

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id

        chunks = []
        start = 0
        n = len(token_ids)

        while True:

            end = min(
                start + CONTENT_LENGTH,
                n
            )

            chunks.append(
                [cls_id] + token_ids[start:end] + [sep_id]
            )

            if end >= n:
                break

            start += STRIDE

        return chunks

    # --------------------------------------------------
    # GENERATE PATIENT TEXT EMBEDDING
    # --------------------------------------------------

    def generate_embedding(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "A non-empty clinical note is required."
            )

        self._load_model()

        torch = self.torch

        # Match the original research worker's tokenization.
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False
        )["input_ids"]

        token_count = len(encoded)

        chunks = self._chunk_token_ids(encoded)

        # Stable sorting by chunk length.
        order = np.argsort(
            [len(chunk) for chunk in chunks],
            kind="stable"
        )

        embedding_sum = np.zeros(
            EMBEDDING_DIM,
            dtype=np.float64
        )

        probability_sum = 0.0

        # --------------------------------------------------
        # BATCHED INFERENCE
        # --------------------------------------------------

        with torch.inference_mode():

            for start in range(0, len(order), BATCH_SIZE):

                batch_indices = order[
                    start:start + BATCH_SIZE
                ]

                batch = [
                    chunks[i]
                    for i in batch_indices
                ]

                max_len = max(
                    len(chunk)
                    for chunk in batch
                )

                input_ids = torch.full(
                    (len(batch), max_len),
                    self.tokenizer.pad_token_id,
                    dtype=torch.long
                )

                attention_mask = torch.zeros(
                    (len(batch), max_len),
                    dtype=torch.long
                )

                for row, chunk in enumerate(batch):

                    input_ids[
                        row, :len(chunk)
                    ] = torch.tensor(
                        chunk,
                        dtype=torch.long
                    )

                    attention_mask[
                        row, :len(chunk)
                    ] = 1

                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)

                # Extract the same pooler_output used in research.
                pooled = self.model.bert(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).pooler_output

                if pooled is None:
                    raise RuntimeError(
                        "PubMedBERT did not return pooler_output."
                    )

                # Match the original classification-head calculation.
                logits = self.model.classifier(
                    self.model.dropout(pooled)
                )

                probabilities = torch.softmax(
                    logits.float(),
                    dim=-1
                )[:, 1].cpu().numpy()

                pooled_numpy = (
                    pooled.float().cpu().numpy()
                )

                # Accumulate each chunk for this patient.
                embedding_sum += pooled_numpy.sum(
                    axis=0,
                    dtype=np.float64
                )

                probability_sum += float(
                    probabilities.sum()
                )

        # --------------------------------------------------
        # PATIENT-LEVEL MEAN
        # --------------------------------------------------

        n_chunks = len(chunks)

        patient_embedding = (
            embedding_sum / n_chunks
        ).astype(np.float32)

        mean_probability = (
            probability_sum / n_chunks
        )

        if not np.isfinite(patient_embedding).all():
            raise RuntimeError(
                "Generated text embedding contains invalid values."
            )

        return {
            "embedding": patient_embedding.tolist(),
            "embedding_dim": EMBEDDING_DIM,
            "n_chunks": n_chunks,
            "n_tokens": token_count,
            "text_probability": float(mean_probability),
            "model_name": "PubMedBERT"
        }


# ------------------------------------------------------
# SHARED SERVICE INSTANCE
# ------------------------------------------------------

text_service = TextInferenceService()


def generate_text_embedding(text):
    return text_service.generate_embedding(text)
