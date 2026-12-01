
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL


# Project root: MIMIC_Diabetes_Project
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

load_dotenv(PROJECT_ROOT / ".env")


class Config:

    SECRET_KEY = os.getenv("SECRET_KEY")

    SQLALCHEMY_DATABASE_URI = URL.create(
        drivername="mysql+pymysql",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "3306")),
        database=os.getenv("DB_NAME")
    )

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Private patient document storage
    UPLOAD_FOLDER = str(
        PROJECT_ROOT / "uploads" / "patient_documents"
    )

    # Maximum request upload size: 16 MB
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024

    # Initially supported document formats
    ALLOWED_UPLOAD_EXTENSIONS = {
        "pdf",
        "docx",
        "csv",
        "xlsx",
        "txt"
    }
