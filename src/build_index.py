"""
Index Construction Pipeline.
Orchestrates Ingestion -> Embedding (BiomedCLIP) -> Indexing (FAISS & BM25)
and persists indexed vectors and clinical metadata.
"""

import sys
from pathlib import Path
from typing import Dict, Any
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FAISS_INDEX_FILE, METADATA_STORE_FILE, BM25_STORE_FILE, EMBEDDING_DIM
from src.datasets.dataset_loader import MultimodalDatasetLoader
from src.embeddings.biomed_clip_encoder import MultimodalBiomedCLIPEncoder
from src.indexing.faiss_index import FAISSIndexManager
from src.indexing.keyword_index import BM25KeywordIndex


def format_record_for_indexing(processed: Dict[str, Any]) -> str:
    """Formats normalized multimodal record fields into rich searchable clinical text."""
    details = (
        processed.get("extracted_text")
        or processed.get("full_text")
        or processed.get("clinical_impression")
        or ""
    )
    meds = processed.get("detected_medications") or []
    flags = processed.get("abnormal_flags") or []

    lines = [
        f"Patient: {processed.get('patient_name', 'Unknown')} ({processed.get('patient_id', 'PID-UNKNOWN')})",
        f"Category: {processed.get('category', 'general')}",
        f"Modality: {processed.get('modality', 'unknown')}",
        f"Date: {processed.get('record_date', '')}",
        f"Summary: {processed.get('clinical_summary', '')}",
        f"Details: {details}",
    ]
    if meds:
        lines.append(f"Medications: {', '.join(meds)}")
    if flags:
        lines.append(f"Abnormal Flags: {', '.join(flags)}")
    return "\n".join(lines)


def build_multimodal_indices():
    """Builds and serializes dense and sparse indices over all clinical records."""
    print("=" * 70)
    print("STEP 1: Initializing Multimodal Dataset Loader & Ingestion Processors")
    print("=" * 70)
    loader = MultimodalDatasetLoader()
    manifest = loader.load_cohort_manifest()
    print(f"Loaded {len(manifest)} clinical records from manifest.")
    if not manifest:
        raise RuntimeError("No records found in cohort manifest to index.")

    print("\n" + "=" * 70)
    print("STEP 2: Initializing BiomedCLIP Multimodal Dual Encoder")
    print("=" * 70)
    encoder = MultimodalBiomedCLIPEncoder(embedding_dim=EMBEDDING_DIM)

    print("\n" + "=" * 70)
    print("STEP 3: Processing Documents and Generating 512-d Embeddings")
    print("=" * 70)

    vectors = []
    metadata_list = []
    bm25_texts = []

    for idx, raw_rec in enumerate(manifest, 1):
        processed = loader.process_record(raw_rec)
        modality = processed["modality"]
        fpath = processed["file_path"]
        text_repr = format_record_for_indexing(processed)

        if modality == "diagnostic_image":
            caption = (
                processed.get("clinical_impression")
                or processed.get("extracted_text")
                or processed.get("clinical_summary", "")
            )
            vec = encoder.encode_image(fpath, caption_hint=caption)[0]
        else:
            vec = encoder.encode_text(text_repr)[0]

        vectors.append(vec)
        bm25_texts.append(text_repr)
        metadata_list.append(processed)
        print(
            f"[{idx}/{len(manifest)}] Indexed: {processed['record_id']} | "
            f"Modality: {modality} | Vector Norm: {np.linalg.norm(vec):.4f}"
        )

    vectors_np = np.array(vectors, dtype=np.float32)

    print("\n" + "=" * 70)
    print("STEP 4: Constructing FAISS Dense Index and BM25 Sparse Index")
    print("=" * 70)
    faiss_mgr = FAISSIndexManager(
        dimension=EMBEDDING_DIM,
        index_file=FAISS_INDEX_FILE,
        metadata_file=METADATA_STORE_FILE,
    )
    faiss_mgr.add_records(vectors_np, metadata_list)
    faiss_mgr.save()
    print(f"FAISS index successfully saved to: {FAISS_INDEX_FILE} (Total: {faiss_mgr.count()} vectors)")
    print(f"Metadata store saved to: {METADATA_STORE_FILE}")

    bm25_idx = BM25KeywordIndex(storage_file=BM25_STORE_FILE)
    bm25_idx.add_records(bm25_texts, metadata_list)
    bm25_idx.save()
    print(f"BM25 index successfully saved to: {BM25_STORE_FILE}")

    print("\n" + "=" * 70)
    print("Multimodal Index Construction Completed Successfully!")
    print("=" * 70)


if __name__ == "__main__":
    build_multimodal_indices()
