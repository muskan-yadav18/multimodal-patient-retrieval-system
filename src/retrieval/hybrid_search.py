"""
Retrieval Stage: Hybrid Search (Dense + Sparse Fusion).
Combines FAISS dense vector retrieval with BM25 sparse keyword retrieval
using convex score blending and Reciprocal Rank Fusion (RRF).
"""

from typing import List, Dict, Any, Tuple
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

    def search(
        self,
        query_text: str,
        query_vector: np.ndarray,
        top_k: int = 10,
        fusion_method: str = "rrf",
    ) -> List[Dict[str, Any]]:
        """
        Executes hybrid search using either 'rrf' (Reciprocal Rank Fusion)
        or 'linear' (convex combination of normalized scores).
        """
        if top_k <= 0:
            return []

        max_docs = max(self.faiss_manager.count(), 1)
        candidate_k = min(max(top_k * 4, 24), max_docs)
        dense_results = self.faiss_manager.search(query_vector, top_k=candidate_k)
        sparse_results = self.bm25_index.search(query_text, top_k=candidate_k)

        if fusion_method == "linear":
            return self._linear_fusion(dense_results, sparse_results, top_k)
        return self._rrf_fusion(dense_results, sparse_results, top_k)

    def _rrf_fusion(
        self,
        dense_results: List[Tuple[float, Dict[str, Any]]],
        sparse_results: List[Tuple[float, Dict[str, Any]]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """Reciprocal Rank Fusion algorithm with calibrated [0, 1] hybrid scores."""
        combined_records: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}

        for rank, (score, meta) in enumerate(dense_results, start=1):
            rec_id = meta.get("record_id", str(meta.get("file_path", "")))
            if rec_id not in combined_records:
                combined_records[rec_id] = meta.copy()
                combined_records[rec_id]["dense_score"] = float(score)
                combined_records[rec_id]["sparse_score"] = 0.0
            rrf_scores[rec_id] = rrf_scores.get(rec_id, 0.0) + (1.0 / (self.rrf_k + rank))

        for rank, (score, meta) in enumerate(sparse_results, start=1):
            rec_id = meta.get("record_id", str(meta.get("file_path", "")))
            if rec_id not in combined_records:
                combined_records[rec_id] = meta.copy()
                combined_records[rec_id]["dense_score"] = 0.0
                combined_records[rec_id]["sparse_score"] = float(score)
            else:
                combined_records[rec_id]["sparse_score"] = float(score)
            rrf_scores[rec_id] = rrf_scores.get(rec_id, 0.0) + (1.0 / (self.rrf_k + rank))

        sorted_ids = sorted(rrf_scores.keys(), key=lambda r_id: rrf_scores[r_id], reverse=True)[:top_k]
        max_possible_rrf = 2.0 / (self.rrf_k + 1.0)

        final_results = []
        for r_id in sorted_ids:
            item = combined_records[r_id]
            raw_rrf = float(rrf_scores[r_id])
            rrf_norm = float(np.clip(raw_rrf / max_possible_rrf, 0.0, 1.0))
            dense_norm = float(np.clip(item.get("dense_score", 0.0), 0.0, 1.0))
            sparse_norm = float(np.clip(item.get("sparse_score", 0.0), 0.0, 1.0))
            convex_sim = self.alpha * dense_norm + (1.0 - self.alpha) * sparse_norm

            item["rrf_score"] = round(raw_rrf, 6)
            item["rrf_normalized"] = round(rrf_norm, 4)
            item["hybrid_score"] = round(0.50 * rrf_norm + 0.50 * convex_sim, 4)
            final_results.append(item)

        return final_results

    def _linear_fusion(
        self,
        dense_results: List[Tuple[float, Dict[str, Any]]],
        sparse_results: List[Tuple[float, Dict[str, Any]]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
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

        for item in combined_records.values():
            d = float(np.clip(item.get("dense_score", 0.0), 0.0, 1.0))
            s = float(np.clip(item.get("sparse_score", 0.0), 0.0, 1.0))
            item["hybrid_score"] = round(self.alpha * d + (1.0 - self.alpha) * s, 4)

        sorted_items = sorted(combined_records.values(), key=lambda x: x["hybrid_score"], reverse=True)[:top_k]
        return sorted_items
