"""
Dataset Ingestion and Pipeline Coordinator.
Loads multimodal patient records and orchestrates OCR, tabular extraction,
and image feature processing.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from src.config import SYNTHETIC_DATA_DIR
from src.ingestion.ocr_handwritten import HandwrittenPrescriptionExtractor
from src.ingestion.ocr_scanned_reports import ScannedLabReportExtractor
from src.ingestion.medical_image_processor import MedicalImageProcessor


class MultimodalDatasetLoader:
    """
    Coordinates ingestion pipeline across diverse healthcare modalities.
    """

    def __init__(self, use_trocr: bool = False, use_tesseract: bool = True):
        self.prescription_extractor = HandwrittenPrescriptionExtractor(use_trocr=use_trocr)
        self.lab_extractor = ScannedLabReportExtractor(use_tesseract=use_tesseract)
        self.image_processor = MedicalImageProcessor()

    def load_cohort_manifest(self, manifest_path: Optional[Path] = None) -> List[Dict[str, Any]]:
        """Loads master manifest containing multimodal record pointers."""
        m_path = manifest_path or (SYNTHETIC_DATA_DIR / "patient_cohort_manifest.json")
        if not m_path.exists():
            from src.datasets.generate_synthetic_sample_data import generate_all_synthetic_patients
            return generate_all_synthetic_patients()

        with open(m_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        return manifest

    def process_record(self, raw_record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Routes the record to its specific modality extraction pipeline and
        guarantees consistent normalized metadata fields (`extracted_text`, `confidence_score`).
        """
        modality = raw_record.get("modality", "scanned_lab_report")
        file_path = raw_record.get("file_path", "")

        processed_doc = raw_record.copy()
        processed_doc.setdefault("patient_id", "PID-UNKNOWN")
        processed_doc.setdefault("patient_name", "Unknown Patient")
        processed_doc.setdefault("category", "general")
        processed_doc.setdefault("record_date", "")

        if modality == "handwritten_prescription":
            res = self.prescription_extractor.extract_text(file_path)
            processed_doc["full_text"] = res["full_text"]
            processed_doc["detected_medications"] = res["detected_medications"]
            processed_doc["detected_dosages"] = res["detected_dosages"]
            processed_doc["ocr_engine"] = res.get("ocr_engine", "unknown")
            processed_doc["confidence_score"] = res["confidence_score"]
            if not processed_doc.get("extracted_text"):
                processed_doc["extracted_text"] = res["full_text"]
            if not processed_doc.get("clinical_summary"):
                meds = ", ".join(res["detected_medications"]) or "general prescription"
                processed_doc["clinical_summary"] = f"Handwritten prescription featuring {meds}."

        elif modality == "scanned_lab_report":
            res = self.lab_extractor.extract_text(file_path)
            processed_doc["full_text"] = res["full_text"]
            processed_doc["structured_tests"] = res["structured_tests"]
            processed_doc["abnormal_flags"] = res["abnormal_flags"]
            processed_doc["ocr_engine"] = res.get("ocr_engine", "unknown")
            if "ocr_warning" in res:
                processed_doc["ocr_warning"] = res["ocr_warning"]
            processed_doc["confidence_score"] = res["confidence_score"]
            if not processed_doc.get("extracted_text"):
                processed_doc["extracted_text"] = res["full_text"]
            if not processed_doc.get("clinical_summary"):
                flags = ", ".join(res["abnormal_flags"]) or "within normal panel limits"
                processed_doc["clinical_summary"] = f"Scanned laboratory report; abnormal parameters: {flags}."

        elif modality == "diagnostic_image":
            res = self.image_processor.process(file_path)
            processed_doc["quality_score"] = res["quality_score"]
            processed_doc["contrast_stddev"] = res.get("contrast_stddev")
            processed_doc["edge_energy"] = res.get("edge_energy")
            processed_doc["clinical_impression"] = res["clinical_impression"]
            processed_doc["confidence_score"] = res["quality_score"]
            if not processed_doc.get("extracted_text"):
                processed_doc["extracted_text"] = res["clinical_impression"]
            if not processed_doc.get("clinical_summary"):
                processed_doc["clinical_summary"] = res["clinical_impression"][:160]

        return processed_doc
