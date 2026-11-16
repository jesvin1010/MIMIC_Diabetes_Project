
from flask import Blueprint, render_template, jsonify
from flask_login import current_user, login_required

from app.utils.decorators import role_required
from app.services.demo_record_service import get_demo_record_service


patient_bp = Blueprint(
    "patient",
    __name__,
    url_prefix="/patient"
)


# Patient Profile
@patient_bp.route("/profile")
@login_required
@role_required("patient")
def profile():

    return render_template(
        "patient/profile.html",
        user=current_user,
        profile=current_user.patient_profile
    )


# Patient Prediction History
@patient_bp.route("/history")
@login_required
@role_required("patient")
def history():

    return render_template(
        "patient/history.html"
    )


# New Patient Assessment
@patient_bp.route("/assessment")
@login_required
@role_required("patient")
def assessment():

    return render_template(
        "patient/assessment.html"
    )


# Retrieve Synthetic Demonstration Record
@patient_bp.route("/demo-record", methods=["GET"])
@login_required
@role_required("patient")
def demo_record():

    try:

        service = get_demo_record_service()
        record = service.get_demo_record()

        return jsonify({
            "success": True,
            "record": record
        }), 200

    except Exception:

        return jsonify({
            "success": False,
            "message": "Unable to load the demonstration record."
        }), 500
