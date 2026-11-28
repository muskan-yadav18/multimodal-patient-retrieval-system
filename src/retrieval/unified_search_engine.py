"""
Unified Search Engine Controller.
Coordinates query embedding, dense FAISS lookup, sparse BM25 lookup,
hybrid score fusion, clinical relevance re-ranking, and incremental indexing.
"""

from typing import Dict, Any, Optional
import time

from src.config import (
    FAISS_INDEX_FILE,
    METADATA_STORE_FILE,
    BM25_STORE_FILE,
    EMBEDDING_DIM,
    HYBRID_ALPHA,
    RRF_K,
    CLINICAL_WEIGHTS,
)
from src.build_index import format_record_for_indexing
from src.datasets.dataset_loader import MultimodalDatasetLoader
from src.embeddings.biomed_clip_encoder import MultimodalBiomedCLIPEncoder
from src.indexing.faiss_index import FAISSIndexManager
from src.indexing.keyword_index import BM25KeywordIndex
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.clinical_reranker import ClinicalRelevanceReranker


class UnifiedMultimodalSearchEngine:
    """
    Unified Query Processor for Multimodal Patient Record Retrieval.
    Enables cross-modal querying across handwritten prescriptions, scanned reports, and imaging.
    """

    def __init__(self, use_hf: bool = False):
        self.encoder = MultimodalBiomedCLIPEncoder(embedding_dim=EMBEDDING_DIM, use_hf=use_hf)
        self.faiss_manager = FAISSIndexManager(
            dimension=EMBEDDING_DIM,
            index_file=FAISS_INDEX_FILE,
            metadata_file=METADATA_STORE_FILE,
        )
        self.bm25_index = BM25KeywordIndex(storage_file=BM25_STORE_FILE)
        self.clinical_reranker = ClinicalRelevanceReranker(weights=CLINICAL_WEIGHTS)
        self.hybrid_retriever: Optional[HybridRetriever] = None

        self.is_loaded = False
        self.reload_indices()

    def reload_indices(self) -> bool:
        """Loads or reloads indices from disk."""
        faiss_ok = self.faiss_manager.load()
        bm25_ok = self.bm25_index.load()
        self.is_loaded = faiss_ok and bm25_ok
        if self.is_loaded:
            self.hybrid_retriever = HybridRetriever(
                self.faiss_manager,
                self.bm25_index,
                default_alpha=HYBRID_ALPHA,
                rrf_k=RRF_K,
            )
        return self.is_loaded

    def index_new_record(self, raw_record: Dict[str, Any], persist: bool = True) -> Dict[str, Any]:
        """
        Ingests, embeds, and adds a single patient record to both FAISS and BM25 indices.
        """
        if not self.is_loaded:
            self.reload_indices()

        loader = MultimodalDatasetLoader()
        processed = loader.process_record(raw_record)
        text_repr = format_record_for_indexing(processed)

        if processed["modality"] == "diagnostic_image":
            caption = (
                processed.get("clinical_impression")
                or processed.get("extracted_text")
                or processed.get("clinical_summary", "")
            )
            vec = self.encoder.encode_image(processed["file_path"], caption_hint=caption)
        else:
            vec = self.encoder.encode_text(text_repr)

        self.faiss_manager.add_records(vec, [processed])
        self.bm25_index.add_records([text_repr], [processed])

        if persist:
            self.faiss_manager.save()
            self.bm25_index.save()

        self.is_loaded = True
        self.hybrid_retriever = HybridRetriever(
            self.faiss_manager,
            self.bm25_index,
            default_alpha=HYBRID_ALPHA,
            rrf_k=RRF_K,
        )
        return processed

    def search(
        self,
        query_text: str,
        modality_filter: Optional[str] = None,
        top_k: int = 10,
        use_clinical_rerank: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end multimodal search:
        1. Encodes query text into 512-d normalized vector
        2. Retrieves dense (FAISS) + sparse (BM25) candidates and fuses with RRF
        3. Applies modality filter cleanly before top-k cutoff (if requested)
        4. Applies progressive Clinical-Relevance Re-ranking
        """
        if not query_text or not query_text.strip() or top_k <= 0:
            return {
                "query": query_text,
                "modality_filter": modality_filter or "all",
                "total_results": 0,
                "results": [],
                "latency": {"encode_ms": 0.0, "retrieval_ms": 0.0, "rerank_ms": 0.0, "total_ms": 0.0},
            }

        if not self.is_loaded or self.hybrid_retriever is None:
            self.reload_indices()
            if not self.is_loaded or self.hybrid_retriever is None:
                raise RuntimeError("Indices not built. Please run `python -m src.build_index` first.")

        start_time = time.perf_counter()

        # 1. Query Encoding
        t0 = time.perf_counter()
        q_vec = self.encoder.encode_text(query_text)[0]
        encode_latency_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Hybrid Retrieval (expand pool when modality_filter is active to avoid missing matches)
        t1 = time.perf_counter()
        pool_k = self.faiss_manager.count() if (modality_filter and modality_filter != "all") else max(top_k * 2, 12)
        hybrid_candidates = self.hybrid_retriever.search(
            query_text=query_text,
            query_vector=q_vec,
            top_k=pool_k,
            fusion_method="rrf",
        )
        retrieval_latency_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Modality Filter prior to clinical re-ranking so diversity/ranking operates on valid pool
        if modality_filter and modality_filter != "all":
            filtered_candidates = [r for r in hybrid_candidates if r.get("modality") == modality_filter]
        else:
            filtered_candidates = hybrid_candidates

        # 4. Clinical Re-ranking
        t2 = time.perf_counter()
        if use_clinical_rerank:
            final_results = self.clinical_reranker.rerank(
                query=query_text,
                candidates=filtered_candidates,
                top_k=top_k,
            )
        else:
            final_results = filtered_candidates[:top_k]
        rerank_latency_ms = (time.perf_counter() - t2) * 1000.0

        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "query": query_text,
            "modality_filter": modality_filter or "all",
            "total_results": len(final_results),
            "results": final_results,
            "latency": {
                "encode_ms": round(encode_latency_ms, 2),
                "retrieval_ms": round(retrieval_latency_ms, 2),
                "rerank_ms": round(rerank_latency_ms, 2),
                "total_ms": round(total_latency_ms, 2),
            },
        }
