
from pathlib import Path

from flask import Flask, jsonify

from config.config import Config
from app.extensions import db, login_manager, migrate


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def create_app():
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "frontend" / "templates"),
        static_folder=str(PROJECT_ROOT / "frontend" / "static")
    )

    app.config.from_object(Config)

    # Initialize extensions
    db.init_app(app)
    login_manager.init_app(app)
    migrate.init_app(app, db)

    # Import models
    from app.models import (
        User,
        PatientProfile,
        DoctorProfile,
        DoctorPatientAccess,
        PredictionRecord,
        AuditLog
    )

    # Register authentication routes
    from app.routes.auth import auth_bp
    app.register_blueprint(auth_bp)

    # Register admin routes
    from app.routes.admin import admin_bp
    app.register_blueprint(admin_bp)

    # Register patient routes
    from app.routes.patient import patient_bp
    app.register_blueprint(patient_bp)

    # Register prediction API
    from app.routes.prediction import prediction_bp
    app.register_blueprint(prediction_bp)

    from app.routes.prediction_history import prediction_history_bp
    app.register_blueprint(prediction_history_bp)

    # User loader
    @login_manager.user_loader
    def load_user(user_id):
        try:
            return db.session.get(User, int(user_id))
        except (ValueError, TypeError):
            return None

    # Homepage
    @app.route("/")
    def home():
        return jsonify({
            "application": "MIMIC Diabetes Diagnosis System",
            "status": "running",
            "message": "Backend is working successfully!"
        })

    # Health check
    @app.route("/health")
    def health():
        return jsonify({
            "status": "healthy"
        })

    return app
