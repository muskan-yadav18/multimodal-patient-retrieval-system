"""
Ingestion Stage: Scanned Lab Report OCR and Structured Entity Extractor.
Extracts clinical laboratory test results, reference ranges, and flagged abnormal values.
"""

import os
import re
from pathlib import Path
from typing import Dict, Any, List, Optional
from PIL import Image, ImageOps


def _configure_tesseract_if_present() -> bool:
    """Locate Tesseract binary on PATH or standard Windows install paths."""
    try:
        import pytesseract
        for candidate in [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
        ]:
            if os.path.exists(candidate):
                pytesseract.pytesseract.tesseract_cmd = candidate
                return True
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


class ScannedLabReportExtractor:
    """
    Parses scanned diagnostic lab PDFs / images, extracts text via OCR,
    and isolates structured biochemical entities (e.g., Creatinine, eGFR, Glucose, HbA1c, WBC, Lipids).
    """

    # Medical lab test patterns with typical reference ranges and units.
    # Handles optional parenthetical abbreviations before delimiters, e.g. "Estimated GFR (eGFR): 23.5".
    LAB_PATTERNS = {
        "creatinine": {
            "regex": r"(?:serum\s+)?creatinine(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl|umol/l)?",
            "normal_range": (0.6, 1.2),
            "unit": "mg/dL",
        },
        "blood_urea_nitrogen": {
            "regex": r"(?:\bbun\b|blood\s+urea\s+nitrogen(?:\s*\(bun\))?|\burea\b)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl)?",
            "normal_range": (7.0, 20.0),
            "unit": "mg/dL",
        },
        "egfr": {
            "regex": r"(?:estimated\s+gfr(?:\s*\(egfr\))?|\begfr\b)\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(ml/min(?:/1\.73m2)?)?",
            "normal_range": (90.0, 120.0),
            "unit": "mL/min/1.73m2",
        },
        "fasting_glucose": {
            "regex": r"(?:fasting\s+blood\s+(?:sugar|glucose)|fasting\s+glucose|\bfbs\b)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl)?",
            "normal_range": (70.0, 99.0),
            "unit": "mg/dL",
        },
        "hba1c": {
            "regex": r"(?:hba1c(?:\s*\([^)]*\))?|glycated\s+(?:hemoglobin|hb))\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(%)?",
            "normal_range": (4.0, 5.6),
            "unit": "%",
        },
        "hemoglobin": {
            "regex": r"(?:\bhemoglobin\b|\bhgb\b|\bhb\b)(?!a1c)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(g/dl)?",
            "normal_range": (12.0, 16.0),
            "unit": "g/dL",
        },
        "wbc_count": {
            "regex": r"(?:white\s+blood\s+cells?(?:\s*\(wbc\))?|\bwbc\b|leukocytes)\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(x10\^3/ul|k/ul|/cumm)?",
            "normal_range": (4.0, 11.0),
            "unit": "x10^3/uL",
        },
        "neutrophils": {
            "regex": r"neutrophils(?:\s+percentage|\s*%)?(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(%)?",
            "normal_range": (40.0, 75.0),
            "unit": "%",
        },
        "platelets": {
            "regex": r"(?:platelet\s+count|platelets)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(x10\^3/ul|k/ul)?",
            "normal_range": (150.0, 450.0),
            "unit": "x10^3/uL",
        },
        "potassium": {
            "regex": r"(?:(?:serum\s+)?potassium|\bk\+?)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(meq/l|mmol/l)?",
            "normal_range": (3.5, 5.0),
            "unit": "mEq/L",
        },
        "sodium": {
            "regex": r"(?:(?:serum\s+)?sodium|\bna\+?)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(meq/l|mmol/l)?",
            "normal_range": (135.0, 145.0),
            "unit": "mEq/L",
        },
        "total_cholesterol": {
            "regex": r"total\s+cholesterol(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl)?",
            "normal_range": (125.0, 200.0),
            "unit": "mg/dL",
        },
        "ldl_cholesterol": {
            "regex": r"ldl(?:\s+cholesterol)?(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl)?",
            "normal_range": (0.0, 100.0),
            "unit": "mg/dL",
        },
        "triglycerides": {
            "regex": r"triglycerides(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl)?",
            "normal_range": (0.0, 150.0),
            "unit": "mg/dL",
        },
        "alt": {
            "regex": r"(?:\balt\b(?:\s*\(sgpt\))?|\bsgpt\b)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(u/l)?",
            "normal_range": (7.0, 56.0),
            "unit": "U/L",
        },
        "ast": {
            "regex": r"(?:\bast\b(?:\s*\(sgot\))?|\bsgot\b)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(u/l)?",
            "normal_range": (10.0, 40.0),
            "unit": "U/L",
        },
        "bilirubin": {
            "regex": r"(?:total\s+)?bilirubin(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl)?",
            "normal_range": (0.2, 1.2),
            "unit": "mg/dL",
        },
        "uric_acid": {
            "regex": r"uric\s+acid(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(mg/dl)?",
            "normal_range": (3.5, 7.2),
            "unit": "mg/dL",
        },
        "tsh": {
            "regex": r"(?:\btsh\b|thyroid\s+stimulating\s+hormone)(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(miu/l|uiu/ml)?",
            "normal_range": (0.4, 4.2),
            "unit": "mIU/L",
        },
        "troponin_i": {
            "regex": r"troponin(?:\s*[- ]?i)?(?:\s*\([^)]*\))?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(ng/ml)?",
            "normal_range": (0.0, 0.04),
            "unit": "ng/mL",
        },
    }

    def __init__(self, use_tesseract: bool = True):
        self.use_tesseract = use_tesseract
        self._tesseract_ready = _configure_tesseract_if_present() if use_tesseract else False

    def extract_text(self, file_path: str) -> Dict[str, Any]:
        """
        Parses scanned lab report image or PDF, extracts raw text and biochemical parameters.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Lab report file not found: {file_path}")

        extracted_text = ""
        confidence = 0.90
        ocr_engine = "sidecar"
        ocr_warning: Optional[str] = None

        meta_txt_path = os.path.splitext(file_path)[0] + ".txt"
        if os.path.exists(meta_txt_path):
            with open(meta_txt_path, "r", encoding="utf-8") as f:
                extracted_text = f.read().strip()
            ocr_engine = "verified_transcript"
        elif file_path.lower().endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp")):
            if self.use_tesseract and self._tesseract_ready:
                try:
                    import pytesseract
                    img = Image.open(file_path).convert("L")
                    prep = ImageOps.autocontrast(img, cutoff=1)
                    prep = prep.resize((prep.width * 2, prep.height * 2), Image.Resampling.BICUBIC)
                    extracted_text = pytesseract.image_to_string(prep).strip()
                    confidence = 0.88
                    ocr_engine = "pytesseract"
                except Exception as exc:
                    ocr_warning = f"Tesseract OCR failed ({exc}); using filename metadata fallback."
                    confidence = 0.78
                    ocr_engine = "fallback"
            else:
                ocr_warning = "Tesseract binary not detected on system PATH; install Tesseract-OCR for raw image scans."
                confidence = 0.78
                ocr_engine = "fallback"
        elif file_path.lower().endswith(".pdf"):
            try:
                import pypdf
                reader = pypdf.PdfReader(file_path)
                pages_text = [page.extract_text() or "" for page in reader.pages]
                extracted_text = "\n".join(pages_text).strip()
                confidence = 0.95
                ocr_engine = "pypdf"
            except Exception as exc:
                ocr_warning = f"PDF extraction failed ({exc}); using fallback."
                confidence = 0.80
                ocr_engine = "fallback"
        elif file_path.lower().endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                extracted_text = f.read().strip()
            confidence = 0.96
            ocr_engine = "plain_text"

        if not extracted_text:
            stem = Path(file_path).stem.replace("_", " ")
            extracted_text = f"Scanned Clinical Pathology Lab Report ({stem})"

        structured_results = self._extract_biochemical_values(extracted_text)
        abnormal_flags = [
            k for k, v in structured_results.items()
            if v.get("status") in ["HIGH", "LOW", "CRITICAL"]
        ]

        result: Dict[str, Any] = {
            "modality": "scanned_lab_report",
            "file_path": str(file_path),
            "full_text": extracted_text,
            "structured_tests": structured_results,
            "abnormal_flags": abnormal_flags,
            "test_count": len(structured_results),
            "ocr_engine": ocr_engine,
            "confidence_score": confidence,
        }
        if ocr_warning:
            result["ocr_warning"] = ocr_warning
        return result

    def _extract_biochemical_values(self, text: str) -> Dict[str, Any]:
        """Extracts quantitative test parameters and checks against clinical normal ranges."""
        results: Dict[str, Any] = {}
        for test_key, meta in self.LAB_PATTERNS.items():
            pattern = re.compile(meta["regex"], re.IGNORECASE)
            match = pattern.search(text)
            if match:
                val_str = match.group(1)
                try:
                    val_float = float(val_str)
                    low, high = meta["normal_range"]
                    if val_float < low:
                        status = "LOW"
                    elif val_float > high:
                        status = "HIGH"
                    else:
                        status = "NORMAL"

                    results[test_key] = {
                        "value": val_float,
                        "unit": meta["unit"],
                        "reference_range": f"{low} - {high} {meta['unit']}",
                        "status": status,
                    }
                except ValueError:
                    continue
        return results
