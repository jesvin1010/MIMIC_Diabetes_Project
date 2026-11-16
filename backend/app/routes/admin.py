
from flask import Blueprint, render_template, redirect, url_for, flash
from flask_login import current_user
from sqlalchemy import select

from app.extensions import db
from app.models import User, DoctorProfile, AuditLog
from app.utils.decorators import role_required


admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/dashboard")
@role_required("admin")
def dashboard():

    total_users = db.session.scalar(
        select(db.func.count(User.id))
    )

    total_patients = db.session.scalar(
        select(db.func.count(User.id)).where(
            User.role == "patient"
        )
    )

    total_doctors = db.session.scalar(
        select(db.func.count(User.id)).where(
            User.role == "doctor"
        )
    )

    pending_doctors = db.session.scalar(
        select(db.func.count(DoctorProfile.id)).where(
            DoctorProfile.verification_status == "pending"
        )
    )

    return render_template(
        "admin/dashboard.html",
        total_users=total_users,
        total_patients=total_patients,
        total_doctors=total_doctors,
        pending_doctors=pending_doctors
    )


@admin_bp.route("/doctors/pending")
@role_required("admin")
def pending_doctors():

    doctors = db.session.scalars(
        select(DoctorProfile)
        .where(DoctorProfile.verification_status == "pending")
        .order_by(DoctorProfile.created_at.desc())
    ).all()

    return render_template(
        "admin/pending_doctors.html",
        doctors=doctors
    )


@admin_bp.route("/doctors/<int:doctor_id>/approve", methods=["POST"])
@role_required("admin")
def approve_doctor(doctor_id):

    doctor = db.session.get(DoctorProfile, doctor_id)

    if not doctor:
        flash("Doctor application not found.", "danger")
        return redirect(url_for("admin.pending_doctors"))

    if doctor.verification_status != "pending":
        flash("This application has already been reviewed.", "warning")
        return redirect(url_for("admin.pending_doctors"))

    doctor.verification_status = "verified"

    db.session.add(
        AuditLog(
            user_id=current_user.id,
            action="Approved doctor application",
            resource_type="DoctorProfile",
            resource_id=str(doctor.id)
        )
    )

    db.session.commit()

    flash("Doctor approved successfully.", "success")

    return redirect(url_for("admin.pending_doctors"))


@admin_bp.route("/doctors/<int:doctor_id>/reject", methods=["POST"])
@role_required("admin")
def reject_doctor(doctor_id):

    doctor = db.session.get(DoctorProfile, doctor_id)

    if not doctor:
        flash("Doctor application not found.", "danger")
        return redirect(url_for("admin.pending_doctors"))

    if doctor.verification_status != "pending":
        flash("This application has already been reviewed.", "warning")
        return redirect(url_for("admin.pending_doctors"))

    doctor.verification_status = "rejected"

    db.session.add(
        AuditLog(
            user_id=current_user.id,
            action="Rejected doctor application",
            resource_type="DoctorProfile",
            resource_id=str(doctor.id)
        )
    )

    db.session.commit()

    flash("Doctor application rejected.", "success")

    return redirect(url_for("admin.pending_doctors"))
