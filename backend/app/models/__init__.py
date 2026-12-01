
from datetime import datetime, timezone

from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

from app.extensions import db


def current_time():
    return datetime.now(timezone.utc)


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(150), nullable=False)

    role = db.Column(db.String(20), nullable=False)
    account_status = db.Column(db.String(20), nullable=False, default="active")

    created_at = db.Column(db.DateTime(timezone=True), default=current_time)
    last_login = db.Column(db.DateTime(timezone=True), nullable=True)

    patient_profile = db.relationship(
        "PatientProfile",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan"
    )

    doctor_profile = db.relationship(
        "DoctorProfile",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan"
    )

    uploaded_documents = db.relationship(
        "UploadedDocument",
        back_populates="patient",
        cascade="all, delete-orphan"
    )

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    @property
    def is_active(self):
        return self.account_status == "active"


class PatientProfile(db.Model):
    __tablename__ = "patient_profiles"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False
    )

    date_of_birth = db.Column(db.Date, nullable=True)
    gender = db.Column(db.String(30), nullable=True)
    phone = db.Column(db.String(20), nullable=True)

    created_at = db.Column(db.DateTime(timezone=True), default=current_time)

    user = db.relationship("User", back_populates="patient_profile")


class DoctorProfile(db.Model):
    __tablename__ = "doctor_profiles"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False
    )

    specialization = db.Column(db.String(150), nullable=True)
    license_number = db.Column(db.String(100), unique=True, nullable=True)
    hospital = db.Column(db.String(200), nullable=True)

    verification_status = db.Column(
        db.String(20),
        nullable=False,
        default="pending"
    )

    created_at = db.Column(db.DateTime(timezone=True), default=current_time)

    user = db.relationship("User", back_populates="doctor_profile")


class DoctorPatientAccess(db.Model):
    __tablename__ = "doctor_patient_access"

    id = db.Column(db.Integer, primary_key=True)

    doctor_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )

    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )

    access_status = db.Column(
        db.String(20),
        nullable=False,
        default="pending"
    )

    granted_at = db.Column(db.DateTime(timezone=True), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), default=current_time)

    doctor = db.relationship("User", foreign_keys=[doctor_id])
    patient = db.relationship("User", foreign_keys=[patient_id])

    __table_args__ = (
        db.UniqueConstraint(
            "doctor_id",
            "patient_id",
            name="unique_doctor_patient"
        ),
    )



class UploadedDocument(db.Model):
    __tablename__ = "uploaded_documents"

    id = db.Column(db.Integer, primary_key=True)

    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    original_filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), unique=True, nullable=False)

    file_extension = db.Column(db.String(10), nullable=False)
    file_size_bytes = db.Column(db.BigInteger, nullable=False)
    mime_type = db.Column(db.String(150), nullable=True)

    # Original document upload status
    document_status = db.Column(
        db.String(20),
        nullable=False,
        default="uploaded"
    )

    # Text extraction tracking
    extraction_status = db.Column(
        db.String(20),
        nullable=False,
        default="pending"
    )

    extracted_text_filename = db.Column(
        db.String(255),
        nullable=True
    )

    extraction_error = db.Column(
        db.String(255),
        nullable=True
    )

    extracted_at = db.Column(
        db.DateTime(timezone=True),
        nullable=True
    )

    uploaded_at = db.Column(
        db.DateTime(timezone=True),
        default=current_time,
        nullable=False
    )

    patient = db.relationship(
        "User",
        back_populates="uploaded_documents"
    )


class PredictionRecord(db.Model):
    __tablename__ = "prediction_records"

    id = db.Column(db.Integer, primary_key=True)

    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    model_name = db.Column(db.String(150), nullable=False)
    model_version = db.Column(db.String(100), nullable=True)

    predicted_class = db.Column(db.Integer, nullable=False)
    probability = db.Column(db.Float, nullable=False)
    threshold_used = db.Column(db.Float, nullable=True)

    input_data = db.Column(db.JSON, nullable=True)
    explanation_data = db.Column(db.JSON, nullable=True)

    created_at = db.Column(db.DateTime(timezone=True), default=current_time)

    patient = db.relationship("User", foreign_keys=[patient_id])


class AuditLog(db.Model):
    __tablename__ = "audit_logs"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True
    )

    action = db.Column(db.String(150), nullable=False)
    resource_type = db.Column(db.String(100), nullable=True)
    resource_id = db.Column(db.String(100), nullable=True)

    created_at = db.Column(db.DateTime(timezone=True), default=current_time)

    user = db.relationship("User", foreign_keys=[user_id])
