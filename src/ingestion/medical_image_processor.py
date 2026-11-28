"""
Ingestion Stage: Diagnostic Medical Image Processor.
Standardizes radiographs (Chest X-Ray, CT, Ultrasound) with genuine tiled CLAHE
adaptive contrast enhancement and computes normalized visual descriptors.
"""

import os
from pathlib import Path
from typing import Dict, Any, Tuple
from PIL import Image, ImageStat
import numpy as np


def apply_clahe_grayscale(gray_arr: np.ndarray, tile_grid: Tuple[int, int] = (4, 4), clip_limit: float = 3.0) -> np.ndarray:
    """
    Pure-NumPy Contrast Limited Adaptive Histogram Equalization (CLAHE) on uint8 grayscale images.
    Enhances local radiological contrast while bounding background speckle amplification.
    """
    h, w = gray_arr.shape
    rows, cols = tile_grid
    tile_h = max(1, int(np.ceil(h / rows)))
    tile_w = max(1, int(np.ceil(w / cols)))

    # Precompute clipped CDF LUT per grid tile
    luts = np.zeros((rows, cols, 256), dtype=np.float32)
    for r in range(rows):
        y0 = r * tile_h
        y1 = min(h, (r + 1) * tile_h)
        for c in range(cols):
            x0 = c * tile_w
            x1 = min(w, (c + 1) * tile_w)
            patch = gray_arr[y0:y1, x0:x1]
            if patch.size == 0:
                luts[r, c] = np.arange(256, dtype=np.float32)
                continue
            hist = np.bincount(patch.ravel(), minlength=256).astype(np.float32)
            # Contrast limiting clip threshold
            limit = max(1.0, clip_limit * (patch.size / 256.0))
            excess = np.maximum(hist - limit, 0.0).sum()
            hist = np.minimum(hist, limit) + (excess / 256.0)
            cdf = np.cumsum(hist)
            cdf_min = cdf[cdf > 0].min() if np.any(cdf > 0) else 0.0
            denom = max(float(patch.size - cdf_min), 1.0)
            luts[r, c] = np.clip(((cdf - cdf_min) / denom) * 255.0, 0.0, 255.0)

    # Bilinear interpolation across neighboring tile centers
    yy = np.arange(h, dtype=np.float32)
    xx = np.arange(w, dtype=np.float32)
    cy = ((yy + 0.5) / tile_h) - 0.5
    cx = ((xx + 0.5) / tile_w) - 0.5

    r0 = np.clip(np.floor(cy).astype(np.int32), 0, rows - 1)
    r1 = np.clip(r0 + 1, 0, rows - 1)
    wy = np.clip(cy - np.floor(cy), 0.0, 1.0)[:, None]
    wy = np.where((cy < 0) | (cy >= rows - 1), 0.0, wy)

    c0 = np.clip(np.floor(cx).astype(np.int32), 0, cols - 1)
    c1 = np.clip(c0 + 1, 0, cols - 1)
    wx = np.clip(cx - np.floor(cx), 0.0, 1.0)[None, :]
    wx = np.where((cx < 0) | (cx >= cols - 1), 0.0, wx)

    # Vectorized LUT lookup across 4 neighbor tiles
    vals = gray_arr
    v00 = luts[r0[:, None], c0[None, :], vals]
    v01 = luts[r0[:, None], c1[None, :], vals]
    v10 = luts[r1[:, None], c0[None, :], vals]
    v11 = luts[r1[:, None], c1[None, :], vals]

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(out, 0, 255).astype(np.uint8)


class MedicalImageProcessor:
    """
    Preprocesses diagnostic medical images (PNG/JPEG/TIFF/DICOM-rendered)
    using tiled CLAHE enhancement and computes visual clarity and normalized tensors.
    """

    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size

    def preprocess_image(self, image_path: str) -> Tuple[Image.Image, np.ndarray]:
        """
        Loads radiograph, applies tiled CLAHE contrast enhancement, resizes to target_size,
        and normalizes float32 tensor with ImageNet/CLIP imaging statistics.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Diagnostic image not found: {image_path}")

        img = Image.open(image_path).convert("L")
        gray_arr = np.array(img, dtype=np.uint8)
        clahe_arr = apply_clahe_grayscale(gray_arr, tile_grid=(4, 4), clip_limit=3.0)
        enhanced = Image.fromarray(clahe_arr, mode="L")
        enhanced_rgb = enhanced.convert("RGB").resize(self.target_size, Image.Resampling.BILINEAR)

        arr = np.array(enhanced_rgb, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_arr = (arr - mean) / std

        return enhanced_rgb, norm_arr

    def process(self, image_path: str) -> Dict[str, Any]:
        """
        Executes full preprocessing and extracts diagnostic metadata & edge sharpness metrics.
        """
        enhanced_pil, norm_tensor = self.preprocess_image(image_path)

        gray_pil = enhanced_pil.convert("L")
        gray_f = np.array(gray_pil, dtype=np.float32) / 255.0
        stat = ImageStat.Stat(gray_pil)
        stddev = float(stat.stddev[0])
        # Compute spatial gradient sharpness indicator
        gx = np.abs(np.diff(gray_f, axis=1))
        gy = np.abs(np.diff(gray_f, axis=0))
        edge_energy = float(0.5 * (np.mean(gx) + np.mean(gy)))

        quality_score = min(1.0, max(0.60, (stddev / 72.0) * 0.85 + edge_energy * 1.2))

        meta_txt_path = os.path.splitext(image_path)[0] + ".txt"
        impression_text = ""
        if os.path.exists(meta_txt_path):
            with open(meta_txt_path, "r", encoding="utf-8") as f:
                impression_text = f.read().strip()
        else:
            stem = Path(image_path).stem.replace("_", " ")
            impression_text = f"Diagnostic radiograph scan ({stem}), contrast stddev={stddev:.1f}."

        return {
            "modality": "diagnostic_image",
            "file_path": str(image_path),
            "image_size": list(self.target_size),
            "quality_score": round(float(quality_score), 4),
            "contrast_stddev": round(stddev, 2),
            "edge_energy": round(edge_energy, 4),
            "clinical_impression": impression_text,
            "normalized_tensor_shape": list(norm_tensor.shape),
        }
