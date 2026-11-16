
from flask import Blueprint, request, jsonify
from flask_login import login_required, current_user

from app.extensions import db
from app.models import PredictionRecord, AuditLog
from app.utils.decorators import role_required
from app.services.multimodal_service import get_multimodal_service


prediction_bp = Blueprint(
    "prediction",
    __name__,
    url_prefix="/api/predictions"
)


@prediction_bp.route("/run", methods=["POST"])
@login_required
@role_required("patient")
def run_prediction():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "success": False,
            "message": "A valid JSON request body is required."
        }), 400

    structured_data = data.get("structured_data")
    clinical_note = data.get("clinical_note")

    if not isinstance(structured_data, dict):
        return jsonify({
            "success": False,
            "message": "Structured clinical data is required."
        }), 400

    if "diagnosed" in structured_data:
        return jsonify({
            "success": False,
            "message": "Diagnosis labels cannot be supplied as model inputs."
        }), 400

    if not isinstance(clinical_note, str) or not clinical_note.strip():
        return jsonify({
            "success": False,
            "message": "A non-empty clinical note is required."
        }), 400

    try:

        # Run the validated multimodal inference pipeline
        service = get_multimodal_service()

        result = service.predict(
            structured_data=structured_data,
            clinical_note=clinical_note
        )

        prediction_data = result["prediction"]

        # Save prediction
        record = PredictionRecord(
            patient_id=current_user.id,
            model_name=result["model"]["name"],
            model_version="saved_research_artifact",
            predicted_class=int(
                prediction_data["predicted_class"]
            ),
            probability=float(
                prediction_data["probability"]
            ),
            threshold_used=float(
                prediction_data["threshold"]
            ),
            input_data={
                "structured_data": structured_data,
                "clinical_note": clinical_note
            },
            explanation_data={
                "attention": result["attention"],
                "model": result["model"]
            }
        )

        db.session.add(record)
        db.session.flush()

        # Record the prediction activity
        audit = AuditLog(
            user_id=current_user.id,
            action="prediction_created",
            resource_type="prediction",
            resource_id=str(record.id)
        )

        db.session.add(audit)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Prediction generated successfully.",
            "prediction_id": record.id,
            "prediction": prediction_data,
            "attention": result["attention"],
            "model": result["model"]
        }), 200

    except ValueError as error:

        db.session.rollback()

        return jsonify({
            "success": False,
            "message": str(error)
        }), 400

    except Exception:

        db.session.rollback()

        return jsonify({
            "success": False,
            "message": "Unable to generate prediction. Please try again."
        }), 500
