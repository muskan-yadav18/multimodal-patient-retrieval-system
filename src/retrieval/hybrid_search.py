"""
Retrieval Stage: Hybrid Search (Dense + Sparse Fusion).
Combines FAISS dense vector retrieval with BM25 sparse keyword retrieval
using convex score blending and Reciprocal Rank Fusion (RRF).
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np

class HybridRetriever:
    """
    Executes hybrid multimodal retrieval by unifying dense semantic search
    and sparse lexical search over indexed patient records.
    """
    def __init__(self, faiss_manager, bm25_index, default_alpha: float = 0.65, rrf_k: int = 60):
        self.faiss_manager = faiss_manager
        self.bm25_index = bm25_index
        self.alpha = default_alpha
        self.rrf_k = rrf_k

    def search(self, query_text: str, query_vector: np.ndarray, top_k: int = 10, 
               fusion_method: str = "rrf") -> List[Dict[str, Any]]:
        """
        Executes hybrid search using either 'rrf' (Reciprocal Rank Fusion)
        or 'linear' (convex combination of normalized scores).
        """
        # Retrieve candidate pools from both indices (retrieve 2x top_k for effective fusion)
        candidate_k = min(top_k * 3, max(self.faiss_manager.count(), 1))
        dense_results = self.faiss_manager.search(query_vector, top_k=candidate_k)
        sparse_results = self.bm25_index.search(query_text, top_k=candidate_k)

        if fusion_method == "linear":
            return self._linear_fusion(dense_results, sparse_results, top_k)
        else:
            return self._rrf_fusion(dense_results, sparse_results, top_k)

    def _rrf_fusion(self, dense_results: List[Tuple[float, Dict[str, Any]]], 
                    sparse_results: List[Tuple[float, Dict[str, Any]]], 
                    top_k: int = 10) -> List[Dict[str, Any]]:
        """Reciprocal Rank Fusion algorithm."""
        combined_records: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}

        # Dense ranking
        for rank, (score, meta) in enumerate(dense_results, start=1):
            rec_id = meta.get("record_id", str(meta.get("file_path", "")))
            if rec_id not in combined_records:
                combined_records[rec_id] = meta.copy()
                combined_records[rec_id]["dense_score"] = float(score)
                combined_records[rec_id]["sparse_score"] = 0.0
            rrf_scores[rec_id] = rrf_scores.get(rec_id, 0.0) + (1.0 / (self.rrf_k + rank))

        # Sparse ranking
        for rank, (score, meta) in enumerate(sparse_results, start=1):
            rec_id = meta.get("record_id", str(meta.get("file_path", "")))
            if rec_id not in combined_records:
                combined_records[rec_id] = meta.copy()
                combined_records[rec_id]["dense_score"] = 0.0
                combined_records[rec_id]["sparse_score"] = float(score)
            else:
                combined_records[rec_id]["sparse_score"] = float(score)
            rrf_scores[rec_id] = rrf_scores.get(rec_id, 0.0) + (1.0 / (self.rrf_k + rank))

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda r_id: rrf_scores[r_id], reverse=True)[:top_k]

        final_results = []
        for r_id in sorted_ids:
            item = combined_records[r_id]
            item["rrf_score"] = round(float(rrf_scores[r_id]), 6)
            # Normalized hybrid score estimate
            item["hybrid_score"] = round(
                self.alpha * item.get("dense_score", 0.0) + (1.0 - self.alpha) * item.get("sparse_score", 0.0), 4
            )
            final_results.append(item)

        return final_results

    def _linear_fusion(self, dense_results: List[Tuple[float, Dict[str, Any]]], 
                       sparse_results: List[Tuple[float, Dict[str, Any]]], 
                       top_k: int = 10) -> List[Dict[str, Any]]:
        """Convex linear interpolation of dense similarity and sparse BM25 scores."""
        combined_records: Dict[str, Dict[str, Any]] = {}

        for score, meta in dense_results:
            rec_id = meta.get("record_id", str(meta.get("file_path", "")))
            if rec_id not in combined_records:
                combined_records[rec_id] = meta.copy()
            combined_records[rec_id]["dense_score"] = float(score)
            combined_records[rec_id]["sparse_score"] = 0.0

        for score, meta in sparse_results:
            rec_id = meta.get("record_id", str(meta.get("file_path", "")))
            if rec_id not in combined_records:
                combined_records[rec_id] = meta.copy()
                combined_records[rec_id]["dense_score"] = 0.0
            combined_records[rec_id]["sparse_score"] = float(score)

        for rec_id, item in combined_records.items():
            d = item.get("dense_score", 0.0)
            s = item.get("sparse_score", 0.0)
            item["hybrid_score"] = round(self.alpha * d + (1.0 - self.alpha) * s, 4)

        sorted_items = sorted(combined_records.values(), key=lambda x: x["hybrid_score"], reverse=True)[:top_k]
        return sorted_items
