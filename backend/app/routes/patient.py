from app.services.clinical_information_service import (
    clinical_information_service
)
from datetime import datetime, timezone


from app.services.document_extraction_service import (
    document_extraction_service
)
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from flask import (
    Blueprint,
    render_template,
    jsonify,
    request,
    current_app
)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from app.extensions import db
from app.models import UploadedDocument
from app.utils.decorators import role_required
from app.services.demo_record_service import get_demo_record_service


patient_bp = Blueprint(
    "patient",
    __name__,
    url_prefix="/patient"
)


# --------------------------------------------------
# File Validation
# --------------------------------------------------

MIME_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "txt": "text/plain"
}


def validate_document(file, extension):

    stream = file.stream

    stream.seek(0)
    header = stream.read(8)
    stream.seek(0)

    # PDF validation
    if extension == "pdf":
        return header.startswith(b"%PDF-")

    # DOCX and XLSX validation
    if extension in {"docx", "xlsx"}:

        try:
            with ZipFile(stream) as archive:

                names = archive.namelist()

                if extension == "docx":
                    valid = "word/document.xml" in names
                else:
                    valid = "xl/workbook.xml" in names

                stream.seek(0)
                return valid

        except (BadZipFile, OSError):
            stream.seek(0)
            return False

    # CSV and TXT validation
    if extension in {"csv", "txt"}:

        sample = stream.read(8192)
        stream.seek(0)

        return bool(sample) and b"\x00" not in sample

    return False


# --------------------------------------------------
# Patient Profile
# --------------------------------------------------

@patient_bp.route("/profile")
@login_required
@role_required("patient")
def profile():

    return render_template(
        "patient/profile.html",
        user=current_user,
        profile=current_user.patient_profile
    )


# --------------------------------------------------
# Patient Prediction History
# --------------------------------------------------

@patient_bp.route("/history")
@login_required
@role_required("patient")
def history():

    return render_template(
        "patient/history.html"
    )


# --------------------------------------------------
# New Patient Assessment
# --------------------------------------------------

@patient_bp.route("/assessment")
@login_required
@role_required("patient")
def assessment():

    return render_template(
        "patient/assessment.html"
    )


# --------------------------------------------------
# Upload Patient Medical Documents
# --------------------------------------------------

@patient_bp.route("/upload", methods=["POST"])
@login_required
@role_required("patient")
def upload_documents():

    files = request.files.getlist("documents")

    if not files or all(not file.filename for file in files):
        return jsonify({
            "success": False,
            "message": "Please select at least one document."
        }), 400

    upload_folder = Path(current_app.config["UPLOAD_FOLDER"])
    allowed_extensions = current_app.config["ALLOWED_UPLOAD_EXTENSIONS"]
    max_file_size = current_app.config["MAX_CONTENT_LENGTH"]

    validated_files = []

    # Validate all files before saving any of them.
    for file in files:

        if not file.filename:
            return jsonify({
                "success": False,
                "message": "One or more selected files are invalid."
            }), 400

        safe_filename = secure_filename(
            file.filename.replace("\\", "/").split("/")[-1]
        )

        if not safe_filename:
            return jsonify({
                "success": False,
                "message": "A selected filename is invalid."
            }), 400

        if len(safe_filename) > 255:
            return jsonify({
                "success": False,
                "message": "A filename exceeds the allowed length."
            }), 400

        extension = Path(safe_filename).suffix.lower().lstrip(".")

        if extension not in allowed_extensions:
            return jsonify({
                "success": False,
                "message": f"File type .{extension} is not supported."
            }), 400

        file.stream.seek(0, 2)
        file_size = file.stream.tell()
        file.stream.seek(0)

        if file_size <= 0:
            return jsonify({
                "success": False,
                "message": f"{safe_filename} is empty."
            }), 400

        if file_size > max_file_size:
            return jsonify({
                "success": False,
                "message": f"{safe_filename} exceeds the file size limit."
            }), 400

        if not validate_document(file, extension):
            return jsonify({
                "success": False,
                "message": (
                    f"{safe_filename} does not appear to be "
                    f"a valid {extension.upper()} file."
                )
            }), 400

        validated_files.append({
            "file": file,
            "original_filename": safe_filename,
            "extension": extension,
            "file_size": file_size
        })

    saved_paths = []

    try:

        upload_folder.mkdir(parents=True, exist_ok=True)

        uploaded_records = []

        for item in validated_files:

            stored_filename = f"{uuid4().hex}.{item['extension']}"
            storage_path = upload_folder / stored_filename

            item["file"].save(str(storage_path))
            saved_paths.append(storage_path)

            document = UploadedDocument(
                patient_id=current_user.id,
                original_filename=item["original_filename"],
                stored_filename=stored_filename,
                file_extension=item["extension"],
                file_size_bytes=item["file_size"],
                mime_type=MIME_TYPES[item["extension"]],
                document_status="uploaded"
            )

            db.session.add(document)

            uploaded_records.append({
                "filename": item["original_filename"],
                "file_size_bytes": item["file_size"],
                "status": "uploaded"
            })

        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Documents uploaded successfully.",
            "documents": uploaded_records
        }), 201

    except Exception:

        db.session.rollback()

        for path in saved_paths:

            try:
                path.unlink(missing_ok=True)

            except OSError:
                current_app.logger.exception(
                    "Unable to remove an incomplete upload."
                )

        current_app.logger.exception(
            "Patient document upload failed."
        )

        return jsonify({
            "success": False,
            "message": "Unable to upload documents. Please try again."
        }), 500



# --------------------------------------------------
# Retrieve Patient's Uploaded Documents
# --------------------------------------------------

@patient_bp.route("/documents", methods=["GET"])
@login_required
@role_required("patient")
def uploaded_documents():

    documents = (
        UploadedDocument.query
        .filter_by(patient_id=current_user.id)
        .order_by(UploadedDocument.uploaded_at.desc())
        .all()
    )

    return jsonify({
        "success": True,
        "documents": [
            {
                "id": document.id,
                "filename": document.original_filename,
                "file_type": document.file_extension.upper(),
                "file_size": document.file_size_bytes,

                # Upload information
                "status": document.document_status,
                "uploaded_at": document.uploaded_at.isoformat(),

                # Extraction information
                "extraction_status": document.extraction_status,
                "extraction_error": document.extraction_error,
                "extracted_at": (
                    document.extracted_at.isoformat()
                    if document.extracted_at
                    else None
                )
            }
            for document in documents
        ]
    }), 200




# --------------------------------------------------
# Extract Text and Identify Clinical Information
# --------------------------------------------------

@patient_bp.route(
    "/documents/<int:document_id>/extract",
    methods=["POST"]
)
@login_required
@role_required("patient")
def extract_uploaded_document(document_id):

    document = UploadedDocument.query.filter_by(
        id=document_id,
        patient_id=current_user.id
    ).first()

    if document is None:
        return jsonify({
            "success": False,
            "message": "Document not found."
        }), 404

    if document.file_extension not in {"pdf", "txt"}:
        return jsonify({
            "success": False,
            "message": (
                "Extraction is currently supported "
                "for PDF and TXT files only."
            )
        }), 400

    upload_folder = Path(
        current_app.config["UPLOAD_FOLDER"]
    )

    original_path = upload_folder / document.stored_filename

    if not original_path.is_file():
        return jsonify({
            "success": False,
            "message": "The uploaded document could not be found."
        }), 404

    extracted_folder = upload_folder / "extracted_text"

    new_extracted_path = None

    try:

        document.extraction_status = "processing"
        document.extraction_error = None

        db.session.commit()

        # ------------------------------------------
        # 1. Extract original document text
        # ------------------------------------------

        extraction_result = (
            document_extraction_service.extract_document(
                original_path,
                document.file_extension
            )
        )

        if extraction_result["status"] == "needs_ocr":

            document.extraction_status = "needs_ocr"
            document.extraction_error = (
                extraction_result["message"]
            )
            document.extracted_at = None

            db.session.commit()

            return jsonify({
                "success": True,
                "message": extraction_result["message"],
                "extraction_status": "needs_ocr"
            }), 200

        original_text = extraction_result["text"]

        # ------------------------------------------
        # 2. Identify candidate clinical information
        # ------------------------------------------

        clinical_result = (
            clinical_information_service.extract_information(
                original_text
            )
        )

        # ------------------------------------------
        # 3. Save original extracted text privately
        # ------------------------------------------

        extracted_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        extracted_filename = f"{uuid4().hex}.txt"

        new_extracted_path = (
            extracted_folder / extracted_filename
        )

        new_extracted_path.write_text(
            original_text,
            encoding="utf-8"
        )

        # ------------------------------------------
        # 4. Update document database record
        # ------------------------------------------

        old_filename = document.extracted_text_filename

        document.extracted_text_filename = extracted_filename
        document.extraction_status = "extracted"
        document.extraction_error = None
        document.extracted_at = datetime.now(timezone.utc)

        db.session.commit()

        # ------------------------------------------
        # 5. Remove previous extracted text file
        # ------------------------------------------

        if old_filename:

            old_path = (
                extracted_folder / Path(old_filename).name
            )

            try:
                old_path.unlink(missing_ok=True)

            except OSError:

                current_app.logger.exception(
                    "Unable to remove previous extracted text."
                )

        # ------------------------------------------
        # 6. Return extraction and identification results
        # ------------------------------------------

        return jsonify({
            "success": True,
            "message": (
                "Document text extracted and clinical "
                "information identified successfully."
            ),
            "extraction_status": "extracted",
            "filename": document.original_filename,
            "character_count": len(original_text),
            "clinical_information": {
                "fields_found": clinical_result["fields_found"],
                "fields_count": clinical_result["fields_count"]
            }
        }), 200

    except Exception:

        db.session.rollback()

        # Remove a newly created file if processing failed.
        if new_extracted_path and new_extracted_path.exists():

            try:
                new_extracted_path.unlink()

            except OSError:
                current_app.logger.exception(
                    "Unable to remove incomplete extracted text file."
                )

        document = UploadedDocument.query.filter_by(
            id=document_id,
            patient_id=current_user.id
        ).first()

        if document:

            document.extraction_status = "failed"
            document.extraction_error = (
                "Text extraction failed. Please try again."
            )

            try:
                db.session.commit()

            except Exception:
                db.session.rollback()

        current_app.logger.exception(
            "Patient document extraction or "
            "clinical information identification failed."
        )

        return jsonify({
            "success": False,
            "message": "Unable to process the uploaded document."
        }), 500




# --------------------------------------------------
# Retrieve Synthetic Demonstration Record
# --------------------------------------------------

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

        current_app.logger.exception(
            "Unable to retrieve the demonstration record."
        )

        return jsonify({
            "success": False,
            "message": "Unable to load the demonstration record."
        }), 500
