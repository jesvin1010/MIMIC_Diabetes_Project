
from pathlib import Path


class DocumentExtractionService:

    # --------------------------------------------------
    # EXTRACT TEXT FROM TXT
    # --------------------------------------------------

    def extract_txt(self, file_path):

        file_path = Path(file_path)

        try:
            text = file_path.read_text(
                encoding="utf-8-sig"
            )

        except UnicodeDecodeError:
            text = file_path.read_text(
                encoding="latin-1"
            )

        return self._validate_extracted_text(text)

    # --------------------------------------------------
    # EXTRACT TEXT FROM PDF
    # --------------------------------------------------

    def extract_pdf(self, file_path):

        import fitz

        file_path = Path(file_path)

        extracted_pages = []

        with fitz.open(file_path) as document:

            if document.is_encrypted:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            for page in document:

                page_text = page.get_text("text")

                if page_text and page_text.strip():
                    extracted_pages.append(page_text.strip())

        text = "\n\n".join(extracted_pages)

        if not text.strip():
            return {
                "status": "needs_ocr",
                "text": None,
                "message": (
                    "No extractable text was found. "
                    "This PDF may contain scanned pages "
                    "and require OCR."
                )
            }

        return {
            "status": "extracted",
            "text": self._validate_extracted_text(text),
            "message": "PDF text extracted successfully."
        }

    # --------------------------------------------------
    # VALIDATE EXTRACTED TEXT
    # --------------------------------------------------

    def _validate_extracted_text(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "The document does not contain readable text."
            )

        return text.strip()

    # --------------------------------------------------
    # MAIN EXTRACTION METHOD
    # --------------------------------------------------

    def extract_document(self, file_path, extension):

        extension = extension.lower().lstrip(".")

        if extension == "txt":

            text = self.extract_txt(file_path)

            return {
                "status": "extracted",
                "text": text,
                "message": "TXT text extracted successfully."
            }

        if extension == "pdf":
            return self.extract_pdf(file_path)

        raise ValueError(
            f"Unsupported extraction format: {extension}"
        )


# --------------------------------------------------
# SHARED SERVICE INSTANCE
# --------------------------------------------------

document_extraction_service = DocumentExtractionService()
