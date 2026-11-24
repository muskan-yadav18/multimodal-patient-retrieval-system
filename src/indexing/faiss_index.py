"""
Indexing Stage: FAISS Vector Index and Patient Metadata Store.
Provides dense vector indexing using IndexFlatIP (cosine similarity on L2-normalized vectors)
and synchronous metadata persistence.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

class FAISSIndexManager:
    """
    Manages vector indexing and nearest-neighbor search for multimodal patient records.
    """
    def __init__(self, dimension: int = 512, index_file: Optional[Path] = None, metadata_file: Optional[Path] = None):
        self.dimension = dimension
        self.index_file = index_file
        self.metadata_file = metadata_file
        self.metadata: List[Dict[str, Any]] = []

        if FAISS_AVAILABLE:
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            self.index = None
            self._np_vectors = np.empty((0, self.dimension), dtype=np.float32)

    def add_records(self, vectors: np.ndarray, metadata_list: List[Dict[str, Any]]):
        """
        Adds normalized vectors and corresponding metadata dictionaries to the index.
        """
        if len(vectors) != len(metadata_list):
            raise ValueError(f"Vectors count ({len(vectors)}) != metadata count ({len(metadata_list)})")

        # Ensure vectors are float32 and normalized
        vectors = vectors.astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized_vectors = vectors / norms

        if FAISS_AVAILABLE:
            self.index.add(normalized_vectors)
        else:
            if self._np_vectors.shape[0] == 0:
                self._np_vectors = normalized_vectors
            else:
                self._np_vectors = np.vstack([self._np_vectors, normalized_vectors])

        self.metadata.extend(metadata_list)

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Searches the index with query vector, returns list of (similarity_score, metadata).
        """
        if self.count() == 0:
            return []

        # Ensure query vector is shape (1, dimension) and normalized
        query_vector = query_vector.astype(np.float32).reshape(1, -1)
        q_norm = np.linalg.norm(query_vector)
        if q_norm > 0:
            query_vector = query_vector / q_norm

        k = min(top_k, self.count())

        if FAISS_AVAILABLE:
            distances, indices = self.index.search(query_vector, k)
            scores = distances[0]
            idx_list = indices[0]
        else:
            # Fallback pure NumPy dot product
            scores_all = np.dot(self._np_vectors, query_vector.T).flatten()
            idx_list = np.argsort(-scores_all)[:k]
            scores = scores_all[idx_list]

        results = []
        for score, idx in zip(scores, idx_list):
            if idx >= 0 and idx < len(self.metadata):
                results.append((float(score), self.metadata[idx]))
        return results

    def count(self) -> int:
        """Returns total records indexed."""
        if FAISS_AVAILABLE:
            return self.index.ntotal
        return len(self._np_vectors)

    def save(self, index_path: Optional[Path] = None, meta_path: Optional[Path] = None):
        """Persists FAISS index to disk and metadata to JSON file."""
        i_path = index_path or self.index_file
        m_path = meta_path or self.metadata_file

        if i_path:
            i_path = Path(i_path)
            i_path.parent.mkdir(parents=True, exist_ok=True)
            if FAISS_AVAILABLE:
                faiss.write_index(self.index, str(i_path))
            else:
                np.save(str(i_path).replace(".index", ".npy"), self._np_vectors)

        if m_path:
            m_path = Path(m_path)
            m_path.parent.mkdir(parents=True, exist_ok=True)
            with open(m_path, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2)

    def load(self, index_path: Optional[Path] = None, meta_path: Optional[Path] = None) -> bool:
        """Loads index and metadata from disk."""
        i_path = index_path or self.index_file
        m_path = meta_path or self.metadata_file

        if not (i_path and Path(i_path).exists() and m_path and Path(m_path).exists()):
            return False

        try:
            if FAISS_AVAILABLE:
                self.index = faiss.read_index(str(i_path))
            else:
                npy_path = str(i_path).replace(".index", ".npy")
                if os.path.exists(npy_path):
                    self._np_vectors = np.load(npy_path)

            with open(m_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            return True
        except Exception as e:
            print(f"Error loading index: {e}")
            return False
