
from flask import Blueprint, jsonify, request
from flask_login import login_required, current_user

from app.models import PredictionRecord
from app.utils.decorators import role_required


prediction_history_bp = Blueprint(
    "prediction_history",
    __name__,
    url_prefix="/api/predictions"
)


@prediction_history_bp.route("/history", methods=["GET"])
@login_required
@role_required("patient")
def prediction_history():

    try:
        # Limit the number of returned records
        limit = request.args.get("limit", default=20, type=int)

        if limit is None:
            limit = 20

        limit = max(1, min(limit, 100))

        # Retrieve only the logged-in patient's predictions
        records = (
            PredictionRecord.query
            .filter_by(patient_id=current_user.id)
            .order_by(PredictionRecord.created_at.desc())
            .limit(limit)
            .all()
        )

        history = []

        for record in records:

            history.append({
                "prediction_id": record.id,
                "model_name": record.model_name,
                "model_version": record.model_version,
                "predicted_class": record.predicted_class,
                "predicted_label": (
                    "Type 2 Diabetes"
                    if record.predicted_class == 1
                    else "Non-Diabetic"
                ),
                "probability": record.probability,
                "threshold": record.threshold_used,
                "created_at": (
                    record.created_at.isoformat()
                    if record.created_at
                    else None
                ),
                "explanation": record.explanation_data
            })

        return jsonify({
            "success": True,
            "count": len(history),
            "history": history
        }), 200

    except Exception:

        return jsonify({
            "success": False,
            "message": "Unable to retrieve prediction history."
        }), 500
