
import re


class ClinicalInformationService:
    """
    Extracts candidate clinical information from structured labels
    and natural-language medical text.

    Extracted values must be reviewed before clinical use.
    """

    PATTERNS = {
        "age": [
            r"\b(?:age|aged)\s*[:\-]?\s*(\d{1,3})\s*(?:years?|yrs?)?\b",
            r"\b(\d{1,3})\s*[- ]year[- ]old\b",
            r"\b(?:the\s+)?age\s+of\s+the\s+patient\s+is\s+(\d{1,3})\b"
        ],
        "gender": [
            r"\b(?:sex|gender)\s*[:\-]?\s*(male|female)\b",
            r"\b(?:is|being)\s+a\s+(male|female)\b",
            r"\b(male|female)\s+patient\b",
            r"\b(man|woman)\b"
        ],
        "bmi": [
            r"\bBMI\s*(?:is|was|of|[:\-])?\s*(\d{1,2}(?:\.\d+)?)\b"
        ],
        "glucose": [
            r"\b(?:fasting\s+)?(?:blood\s+)?glucose(?:\s+level)?\s*(?:is|was|of|[:\-])?\s*(\d{2,3}(?:\.\d+)?)\s*(mg/dL|mmol/L)?",
            r"\bfasting\s+blood\s+sugar\s*(?:is|was|of|[:\-])?\s*(\d{2,3}(?:\.\d+)?)\s*(mg/dL|mmol/L)?"
        ],
        "hba1c": [
            r"\b(?:HbA1c|A1c|glycated\s+haemoglobin|glycated\s+hemoglobin)\s*(?:is|was|of|[:\-])?\s*(\d{1,2}(?:\.\d+)?)\s*(%)?"
        ],
        "blood_pressure": [
            r"\b(?:blood\s+pressure|BP)\s*(?:is|was|of|[:\-])?\s*(\d{2,3})\s*/\s*(\d{2,3})\s*(?:mmHg)?"
        ],
        "weight": [
            r"\bweight\s*(?:is|was|of|[:\-])?\s*(\d{2,3}(?:\.\d+)?)\s*(kg|lbs?|pounds?)\b"
        ]
    }

    def extract_information(self, clinical_text):

        if not isinstance(clinical_text, str) or not clinical_text.strip():
            raise ValueError("Clinical text is empty or invalid.")

        results = {}

        for field, patterns in self.PATTERNS.items():

            matches = []

            for pattern in patterns:

                for match in re.finditer(
                    pattern,
                    clinical_text,
                    flags=re.IGNORECASE
                ):

                    if field == "blood_pressure":
                        value = {
                            "systolic": match.group(1),
                            "diastolic": match.group(2),
                            "unit": "mmHg"
                        }

                    elif field == "gender":
                        gender = match.group(1).lower()

                        if gender == "man":
                            gender = "male"
                        elif gender == "woman":
                            gender = "female"

                        value = gender

                    else:
                        value = match.group(1)

                    unit = None

                    if field in {"glucose", "hba1c", "weight"}:
                        unit = (
                            match.group(2)
                            if match.lastindex and match.lastindex >= 2
                            else None
                        )

                    candidate = {
                        "value": value,
                        "unit": unit,
                        "source_text": match.group(0).strip()
                    }

                    if candidate not in matches:
                        matches.append(candidate)

            if matches:
                results[field] = matches

        return {
            "success": True,
            "fields_found": results,
            "original_text": clinical_text,
            "fields_count": len(results)
        }


clinical_information_service = ClinicalInformationService()
