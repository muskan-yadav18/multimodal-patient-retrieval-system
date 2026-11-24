"""
Unified Search Engine Controller.
Coordinates query embedding, dense FAISS lookup, sparse BM25 lookup,
hybrid score fusion, and clinical relevance re-ranking.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import time
import numpy as np

from src.config import FAISS_INDEX_FILE, METADATA_STORE_FILE, BM25_STORE_FILE, EMBEDDING_DIM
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
    def __init__(self):
        self.encoder = MultimodalBiomedCLIPEncoder(embedding_dim=EMBEDDING_DIM)
        self.faiss_manager = FAISSIndexManager(dimension=EMBEDDING_DIM, index_file=FAISS_INDEX_FILE, metadata_file=METADATA_STORE_FILE)
        self.bm25_index = BM25KeywordIndex(storage_file=BM25_STORE_FILE)
        self.clinical_reranker = ClinicalRelevanceReranker()

        # Load existing indices
        self.is_loaded = False
        self.reload_indices()

    def reload_indices(self) -> bool:
        """Loads or reloads indices from disk."""
        faiss_ok = self.faiss_manager.load()
        bm25_ok = self.bm25_index.load()
        self.is_loaded = faiss_ok and bm25_ok
        if self.is_loaded:
            self.hybrid_retriever = HybridRetriever(self.faiss_manager, self.bm25_index)
        return self.is_loaded

    def search(self, query_text: str, modality_filter: Optional[str] = None, 
               top_k: int = 10, use_clinical_rerank: bool = True) -> Dict[str, Any]:
        """
        Executes end-to-end multimodal search:
        1. Encodes query text into 512-d normalized vector
        2. Retrieves dense (FAISS) + sparse (BM25) candidates
        3. Fuses scores using Reciprocal Rank Fusion
        4. Applies Clinical-Relevance Re-ranking
        5. Filters by modality if requested
        """
        if not self.is_loaded:
            self.reload_indices()
            if not self.is_loaded:
                raise RuntimeError("Indices not built. Please run build_index.py first.")

        start_time = time.perf_counter()

        # 1. Query Encoding
        t0 = time.perf_counter()
        q_vec = self.encoder.encode_text(query_text)[0]
        encode_latency_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Hybrid Retrieval
        t1 = time.perf_counter()
        hybrid_candidates = self.hybrid_retriever.search(
            query_text=query_text,
            query_vector=q_vec,
            top_k=top_k * 2,  # Retrieve candidate pool
            fusion_method="rrf"
        )
        retrieval_latency_ms = (time.perf_counter() - t1) * 1000.0

        # 3. Clinical Re-ranking
        t2 = time.perf_counter()
        if use_clinical_rerank:
            ranked_results = self.clinical_reranker.rerank(
                query=query_text,
                candidates=hybrid_candidates,
                top_k=top_k * 2
            )
        else:
            ranked_results = hybrid_candidates
        rerank_latency_ms = (time.perf_counter() - t2) * 1000.0

        # 4. Modality Filter
        if modality_filter and modality_filter != "all":
            final_results = [r for r in ranked_results if r.get("modality") == modality_filter][:top_k]
        else:
            final_results = ranked_results[:top_k]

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
                "total_ms": round(total_latency_ms, 2)
            }
        }
