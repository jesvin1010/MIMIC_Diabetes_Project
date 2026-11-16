from app.utils.decorators import role_required
from datetime import date

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify
)

from flask_login import (
    login_user,
    logout_user,
    login_required,
    current_user
)

from sqlalchemy import select

from app.extensions import db
from app.models import User, PatientProfile, DoctorProfile


auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


# -------------------------
# USER REGISTRATION
# -------------------------

@auth_bp.route("/register", methods=["GET", "POST"])
def register():

    

    if request.method == "POST":

        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        role = request.form.get("role", "").strip().lower()

        if not full_name or not email or not password:
            flash("Please fill in all required fields.", "danger")
            return redirect(url_for("auth.register"))

        if role not in ["patient", "doctor"]:
            flash("Invalid account type.", "danger")
            return redirect(url_for("auth.register"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.", "danger")
            return redirect(url_for("auth.register"))

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return redirect(url_for("auth.register"))

        existing_user = db.session.scalar(
            select(User).where(User.email == email)
        )

        if existing_user:
            flash("An account with this email already exists.", "danger")
            return redirect(url_for("auth.register"))

        user = User(
            full_name=full_name,
            email=email,
            role=role
        )

        user.set_password(password)

        if role == "patient":

            dob_value = request.form.get("date_of_birth", "").strip()
            dob = None

            if dob_value:
                try:
                    dob = date.fromisoformat(dob_value)
                except ValueError:
                    flash("Invalid date of birth.", "danger")
                    return redirect(url_for("auth.register"))

            user.patient_profile = PatientProfile(
                date_of_birth=dob,
                gender=request.form.get("gender") or None,
                phone=request.form.get("phone") or None
            )

        elif role == "doctor":

            user.doctor_profile = DoctorProfile(
                specialization=request.form.get("specialization") or None,
                license_number=request.form.get("license_number") or None,
                hospital=request.form.get("hospital") or None,
                verification_status="pending"
            )

        try:
            db.session.add(user)
            db.session.commit()

            flash("Registration successful. Please log in.", "success")
            return redirect(url_for("auth.login"))

        except Exception:
            db.session.rollback()
            flash("Registration failed. Please try again.", "danger")
            return redirect(url_for("auth.register"))

    return render_template("auth/register.html")


# -------------------------
# USER LOGIN
# -------------------------

@auth_bp.route("/login", methods=["GET", "POST"])
def login():

    

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = db.session.scalar(
            select(User).where(User.email == email)
        )

        if not user or not user.check_password(password):
            flash("Invalid email or password.", "danger")
            return redirect(url_for("auth.login"))

        if user.account_status != "active":
            flash("Your account is inactive. Contact the administrator.", "danger")
            return redirect(url_for("auth.login"))

        login_user(user)

        flash("Login successful.", "success")

        return redirect(url_for("auth.dashboard"))

    return render_template("auth/login.html")



# -------------------------
# ROLE-BASED DASHBOARDS
# -------------------------

@auth_bp.route("/dashboard")
@login_required
def dashboard():

    if current_user.role == "patient":
        return redirect(url_for("auth.patient_dashboard"))

    if current_user.role == "doctor":
        return redirect(url_for("auth.doctor_dashboard"))

    if current_user.role == "admin":
        return redirect(url_for("admin.dashboard"))

    return jsonify({"error": "Invalid account role"}), 403


@auth_bp.route("/patient/dashboard")
@role_required("patient")
def patient_dashboard():

    return render_template("patient/dashboard.html")


@auth_bp.route("/doctor/dashboard")
@role_required("doctor")
def doctor_dashboard():

    doctor_profile = current_user.doctor_profile

    if not doctor_profile:
        return jsonify({
            "error": "Doctor profile not found."
        }), 404

    return render_template(
        "doctor/dashboard.html",
        verification_status=doctor_profile.verification_status
    )


@auth_bp.route("/admin/dashboard")
@role_required("admin")
def admin_dashboard():

    return jsonify({
        "dashboard": "Admin Dashboard",
        "user": current_user.full_name,
        "role": current_user.role
    })



# -------------------------
# USER LOGOUT
# -------------------------

@auth_bp.route("/logout")
@login_required
def logout():

    logout_user()

    flash("You have been logged out.", "success")

    return redirect(url_for("auth.login"))
