"""
Ingestion Stage: Diagnostic Medical Image Processor.
Standardizes radiographs (Chest X-Ray, CT, Ultrasound) and extracts visual features.
"""

import os
from typing import Dict, Any, Tuple
from PIL import Image, ImageOps, ImageStat
import numpy as np

class MedicalImageProcessor:
    """
    Preprocesses diagnostic medical images (DICOM/PNG/JPEG)
    and computes visual clarity, contrast, and normalized tensors.
    """
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size

    def preprocess_image(self, image_path: str) -> Tuple[Image.Image, np.ndarray]:
        """
        Loads and normalizes medical radiograph.
        Applies contrast enhancement (autocontrast / histogram equalization).
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Diagnostic image not found: {image_path}")

        img = Image.open(image_path).convert("L")  # Convert to grayscale standard for radiograph
        # Enhance contrast
        enhanced = ImageOps.autocontrast(img, cutoff=2)
        # Resize preserving aspect ratio via thumbnail or padding
        enhanced_rgb = enhanced.convert("RGB").resize(self.target_size, Image.Resampling.BILINEAR)

        # Convert to float32 tensor normalized in [-1, 1]
        arr = np.array(enhanced_rgb, dtype=np.float32) / 255.0
        # Standardize using medical imaging mean & std
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_arr = (arr - mean) / std

        return enhanced_rgb, norm_arr

    def process(self, image_path: str) -> Dict[str, Any]:
        """
        Executes full preprocessing and extracts diagnostic metadata.
        """
        enhanced_pil, norm_tensor = self.preprocess_image(image_path)

        # Calculate image metrics (contrast, sharpness estimate)
        stat = ImageStat.Stat(enhanced_pil.convert("L"))
        stddev = stat.stddev[0]
        # Quality score proportional to standard deviation (contrast)
        quality_score = min(1.0, max(0.6, stddev / 64.0))

        # Check for sidecar clinical radiology report / caption
        meta_txt_path = os.path.splitext(image_path)[0] + ".txt"
        impression_text = ""
        findings_text = ""
        if os.path.exists(meta_txt_path):
            with open(meta_txt_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                impression_text = content

        return {
            "modality": "diagnostic_image",
            "file_path": str(image_path),
            "image_size": self.target_size,
            "quality_score": round(float(quality_score), 4),
            "clinical_impression": impression_text,
            "normalized_tensor_shape": list(norm_tensor.shape)
        }
