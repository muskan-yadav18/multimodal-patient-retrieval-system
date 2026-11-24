"""
Dataset Ingestion and Pipeline Coordinator.
Loads multimodal patient records and orchestrates OCR, tabular extraction,
and image feature processing.
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from src.config import SYNTHETIC_DATA_DIR
from src.ingestion.ocr_handwritten import HandwrittenPrescriptionExtractor
from src.ingestion.ocr_scanned_reports import ScannedLabReportExtractor
from src.ingestion.medical_image_processor import MedicalImageProcessor

class MultimodalDatasetLoader:
    """
    Coordinates ingestion pipeline across diverse healthcare modalities.
    """
    def __init__(self):
        self.prescription_extractor = HandwrittenPrescriptionExtractor()
        self.lab_extractor = ScannedLabReportExtractor()
        self.image_processor = MedicalImageProcessor()

    def load_cohort_manifest(self, manifest_path: Path = None) -> List[Dict[str, Any]]:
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
        Routes the record to its specific modality extraction pipeline.
        """
        modality = raw_record.get("modality")
        file_path = raw_record.get("file_path")

        processed_doc = raw_record.copy()

        if modality == "handwritten_prescription":
            res = self.prescription_extractor.extract_text(file_path)
            processed_doc["full_text"] = res["full_text"]
            processed_doc["detected_medications"] = res["detected_medications"]
            processed_doc["detected_dosages"] = res["detected_dosages"]
            processed_doc["confidence_score"] = res["confidence_score"]

        elif modality == "scanned_lab_report":
            res = self.lab_extractor.extract_text(file_path)
            processed_doc["full_text"] = res["full_text"]
            processed_doc["structured_tests"] = res["structured_tests"]
            processed_doc["abnormal_flags"] = res["abnormal_flags"]
            processed_doc["confidence_score"] = res["confidence_score"]

        elif modality == "diagnostic_image":
            res = self.image_processor.process(file_path)
            processed_doc["quality_score"] = res["quality_score"]
            processed_doc["clinical_impression"] = res["clinical_impression"]
            processed_doc["confidence_score"] = res["quality_score"]

        return processed_doc
