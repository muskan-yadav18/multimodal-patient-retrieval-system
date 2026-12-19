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

    @staticmethod
    def extract_rich_visual_features(image_input: Any) -> np.ndarray:
        """
        Extracts a 288-dim pure-pixel diagnostic visual representation (zero text leakage):
        - 8x8 spatial mean & 8x8 local std after CLAHE (128 dims)
        - 4x4x4 gradient orientation energy histogram (64 dims)
        - Multi-scale spatial intensity histograms (global 32 + 4 quadrants x 12 = 80 dims)
        - Anatomical symmetry, radial center-surround & texture roughness descriptors (16 dims)
        """
        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input).convert("L")
        else:
            img = image_input.convert("L")

        arr64 = np.array(img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
        clahe64 = apply_clahe_grayscale(arr64, tile_grid=(4, 4), clip_limit=3.0).astype(np.float32) / 255.0

        # 1. 8x8 spatial mean + 8x8 local std (128 dims)
        blocks = clahe64.reshape(8, 8, 8, 8)
        spatial_mean = blocks.mean(axis=(1, 3)).reshape(-1)
        spatial_std = blocks.std(axis=(1, 3)).reshape(-1)

        # 2. 4x4x4 oriented gradient energy (64 dims)
        gx = np.diff(clahe64, axis=1, prepend=clahe64[:, :1])
        gy = np.diff(clahe64, axis=0, prepend=clahe64[:1, :])
        mag = np.sqrt(gx ** 2 + gy ** 2)
        ang = np.mod(np.arctan2(gy, gx), np.pi)  # unsigned [0, pi)
        ori_bins = np.clip((ang / np.pi * 4.0).astype(np.int32), 0, 3)
        hog_feats = np.zeros((4, 4, 4), dtype=np.float32)
        for r in range(4):
            for c in range(4):
                patch_m = mag[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
                patch_o = ori_bins[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
                for b in range(4):
                    hog_feats[r, c, b] = float(patch_m[patch_o == b].mean()) if np.any(patch_o == b) else 0.0
        hog_flat = hog_feats.reshape(-1)

        # 3. Global 32-bin + 4-quadrant 12-bin histograms (80 dims)
        g_hist, _ = np.histogram(clahe64, bins=32, range=(0.0, 1.0))
        g_hist = g_hist.astype(np.float32) / float(clahe64.size)
        q_hists = []
        for q in (clahe64[:32, :32], clahe64[:32, 32:], clahe64[32:, :32], clahe64[32:, 32:]):
            qh, _ = np.histogram(q, bins=12, range=(0.0, 1.0))
            q_hists.append(qh.astype(np.float32) / float(q.size))
        hist_feats = np.concatenate([g_hist] + q_hists, axis=0)

        # 4. Anatomical morphology, symmetry, radial & speckle descriptors (16 dims)
        left_half = clahe64[:, :32]
        right_half = clahe64[:, 32:]
        top_half = clahe64[:32, :]
        bot_half = clahe64[32:, :]
        center_box = clahe64[16:48, 16:48]
        periphery = np.concatenate([clahe64[:16, :].ravel(), clahe64[48:, :].ravel()])
        lower_corners = np.concatenate([clahe64[46:, :16].ravel(), clahe64[46:, 48:].ravel()])
        mid_cardiac = clahe64[22:48, 22:44]

        # Local speckle / Laplacian roughness
        lap = np.abs(4.0 * clahe64[1:-1, 1:-1] - clahe64[:-2, 1:-1] - clahe64[2:, 1:-1] - clahe64[1:-1, :-2] - clahe64[1:-1, 2:])
        lr_diff = float(np.mean(np.abs(left_half - np.fliplr(right_half))))
        tb_diff = float(np.mean(np.abs(top_half - bot_half)))

        morph_feats = np.array([
            float(np.mean(clahe64)),
            float(np.std(clahe64)),
            float(np.mean(center_box)),
            float(np.std(center_box)),
            float(np.mean(periphery)),
            float(np.mean(lower_corners)),
            float(np.mean(mid_cardiac)),
            float(np.mean(left_half) - np.mean(right_half)),
            float(np.mean(top_half) - np.mean(bot_half)),
            lr_diff,
            tb_diff,
            float(np.mean(lap)),
            float(np.std(lap)),
            float(np.mean(clahe64 > 0.72)),
            float(np.mean(clahe64 < 0.22)),
            float(np.mean(mag)),
        ], dtype=np.float32)

        return np.concatenate([spatial_mean, spatial_std, hog_flat, hist_feats, morph_feats], axis=0).astype(np.float32)
