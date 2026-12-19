"""
Configuration module for Multimodal Intelligent Patient Record Retrieval System.
Course: DSN5098 Master Thesis (Phase I & Phase 2)
Domain: Artificial Intelligence / Multimodal Information Retrieval / Healthcare Informatics
"""

import os
from pathlib import Path

# Base Paths
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "indexes"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic_patients"
DOCS_DIR = PROJECT_ROOT / "docs"
THESIS_DIR = PROJECT_ROOT / "thesis"

# Create directories if they do not exist
for path in [DATA_DIR, INDEX_DIR, SYNTHETIC_DATA_DIR, DOCS_DIR, THESIS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Hardware Configuration
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"  # Fallback when torch is unavailable

# Multimodal Embedding Configuration
EMBEDDING_DIM = 512
TEXT_MODEL_NAME = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
FALLBACK_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TEXT_LENGTH = 256
IMAGE_SIZE = (224, 224)

# FAISS Configuration
FAISS_INDEX_TYPE = "IndexFlatIP"  # Inner product for cosine similarity on normalized vectors
FAISS_INDEX_FILE = INDEX_DIR / "patient_records_faiss.index"
METADATA_STORE_FILE = INDEX_DIR / "patient_records_metadata.json"
BM25_STORE_FILE = INDEX_DIR / "patient_records_bm25.pkl"

# Hybrid Retrieval Parameters (validation-tuned on 180-record cohort)
DEFAULT_TOP_K = 10
HYBRID_ALPHA = 0.35  # Weight for dense retrieval (1 - HYBRID_ALPHA for BM25)
RRF_K = 40           # Reciprocal Rank Fusion constant

# Clinical Re-ranking Weights (validation-tuned preset)
CLINICAL_WEIGHTS = {
    "dense_similarity": 0.60,
    "clinical_concept_match": 0.08,
    "modality_diversity": 0.22,
    "temporal_recency": 0.05,
    "confidence_score": 0.05,
}

# Modality Categories
MODALITIES = [
    "handwritten_prescription",
    "scanned_lab_report",
    "diagnostic_image"
]
