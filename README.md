# MIMIC Diabetes Project

A multimodal Type 2 Diabetes prediction system combining structured clinical information and clinical text using an attention-based fusion model.

## Project Components

- Flask backend and REST API
- Patient, doctor and admin authentication
- Structured clinical data processing
- PubMedBERT-based clinical text representation
- Attention-based multimodal fusion
- Prediction history and database integration
- Explainability and model validation research

## Project Structure

- backend/ - Flask application, APIs, services and database migrations
- frontend/ - HTML templates
- research/ - Research notebooks
- artifacts/multimodal/reports/ - Research reports
- artifacts/multimodal/workers/ - Background worker code

## Setup

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   pip install -r backend/requirements.txt

4. Create a MySQL database.
5. Copy .env.example to .env and configure your database credentials and secret key.
6. Ensure the authorized model artifacts are placed in their expected locations under artifacts/multimodal/.
7. Start the Flask application:

   cd backend
   python run.py

## Environment Variables

See .env.example for the required configuration variables.

## Important

MIMIC clinical datasets, trained model weights, embeddings and patient-level outputs are excluded from this repository.

Access to MIMIC data must follow the applicable PhysioNet access and data-use requirements. Anyone running the complete prediction system must obtain authorized access to the required datasets and model artifacts separately.

## Disclaimer

This project is for academic and research purposes and is not intended to replace professional medical diagnosis.
