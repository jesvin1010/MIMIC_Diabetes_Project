
from pathlib import Path

import pandas as pd

from config.config import Config

# Use a temporary database instead of the project's MySQL database.
Config.SQLALCHEMY_DATABASE_URI = "sqlite://"

from app import create_app
from app.extensions import db
from app.models import User


PROJECT_ROOT = Path(__file__).resolve().parents[1]

STRUCTURED_CSV = (
    PROJECT_ROOT
    / "artifacts"
    / "multimodal"
    / "data"
    / "structured_data"
    / "mimic_diabetes_balanced.csv"
)


# ============================================================
# CREATE TEST APPLICATION
# ============================================================

app = create_app()
app.config["TESTING"] = True

client = app.test_client()


# ============================================================
# CREATE SYNTHETIC STRUCTURED INPUT
# ============================================================

print("\n========== PREDICTION API TEST ==========\n")

data = pd.read_csv(STRUCTURED_CSV)

numerical_features = [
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

categorical_features = [
    "gender",
    "admission_type",
    "admission_location",
    "insurance",
    "marital_status",
    "race"
]

structured_data = {}

for feature in numerical_features:
    value = data[feature].median()
    structured_data[feature] = (
        float(value) if pd.notna(value) else None
    )

for feature in categorical_features:
    modes = data[feature].mode(dropna=True)
    structured_data[feature] = (
        str(modes.iloc[0]) if not modes.empty else None
    )

assert len(structured_data) == 24
assert "diagnosed" not in structured_data
assert "subject_id" not in structured_data

clinical_note = (
    "Synthetic demonstration note for software testing only. "
    "The patient reports increased thirst and frequent urination. "
    "This fabricated note is not a real clinical record."
)


# ============================================================
# CREATE TEMPORARY DEMO PATIENT
# ============================================================

with app.app_context():

    db.create_all()

    demo_patient = User(
        email="demo_patient@example.test",
        full_name="Synthetic Demo Patient",
        role="patient",
        account_status="active"
    )

    demo_patient.set_password("TemporaryTestPassword123!")

    db.session.add(demo_patient)
    db.session.commit()

    demo_patient_id = demo_patient.id

    print("Temporary demo patient created.")
    print("Patient ID:", demo_patient_id)


# ============================================================
# AUTHENTICATE TEST CLIENT
# ============================================================

with client.session_transaction() as session:
    session["_user_id"] = str(demo_patient_id)
    session["_fresh"] = True


# ============================================================
# TEST PREDICTION CREATION
# ============================================================

print("\nTesting prediction endpoint...")

response = client.post(
    "/api/predictions/run",
    json={
        "structured_data": structured_data,
        "clinical_note": clinical_note
    }
)

print("HTTP status:", response.status_code)

prediction_response = response.get_json()

print("Response:", prediction_response)

assert response.status_code == 200, (
    "Prediction endpoint failed."
)

assert prediction_response["success"] is True

prediction_id = prediction_response["prediction_id"]

print("\nPrediction creation: PASSED")


# ============================================================
# TEST PREDICTION HISTORY
# ============================================================

print("\nTesting prediction history endpoint...")

history_response = client.get(
    "/api/predictions/history"
)

print("HTTP status:", history_response.status_code)

history_data = history_response.get_json()

print("History count:", history_data["count"])

assert history_response.status_code == 200

assert history_data["success"] is True

assert history_data["count"] == 1

assert (
    history_data["history"][0]["prediction_id"]
    == prediction_id
)

print("Prediction history: PASSED")


# ============================================================
# VERIFY DATABASE STORAGE
# ============================================================

with app.app_context():

    from app.models import PredictionRecord, AuditLog

    saved_prediction = db.session.get(
        PredictionRecord,
        prediction_id
    )

    assert saved_prediction is not None

    assert saved_prediction.patient_id == demo_patient_id

    audit_record = AuditLog.query.filter_by(
        user_id=demo_patient_id,
        action="prediction_created"
    ).first()

    assert audit_record is not None

    print("\nDatabase storage: PASSED")
    print("Prediction ID:", saved_prediction.id)
    print("Audit log: FOUND")


# ============================================================
# CLEAN UP TEMPORARY DATABASE
# ============================================================

with app.app_context():
    db.session.remove()
    db.drop_all()

print("\nTemporary database cleaned up.")

print("\n========== ALL API TESTS PASSED ==========")
