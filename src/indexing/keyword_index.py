"""
Indexing Stage: BM25 Sparse Lexical Index.
Provides tokenized BM25 keyword retrieval for exact clinical entities, dosages, and test names.
"""

import pickle
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from rank_bm25 import BM25Okapi

class BM25KeywordIndex:
    """
    Maintains a BM25 index over clinical document representations
    for exact token matching and sparse retrieval.
    """
    def __init__(self, storage_file: Optional[Path] = None):
        self.storage_file = storage_file
        self.corpus_tokens: List[List[str]] = []
        self.metadata: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Okapi] = None

    def tokenize(self, text: str) -> List[str]:
        """Clinical tokenizer removing punctuation while preserving alphanumeric medical terms."""
        text_clean = re.sub(r'[^a-zA-Z0-9\.\-\s]', ' ', text.lower())
        tokens = [t.strip() for t in text_clean.split() if len(t.strip()) > 1]
        return tokens

    def add_records(self, texts: List[str], metadata_list: List[Dict[str, Any]]):
        """Builds BM25 index from a batch of clinical text documents."""
        new_tokens = [self.tokenize(t) for t in texts]
        self.corpus_tokens.extend(new_tokens)
        self.metadata.extend(metadata_list)
        if self.corpus_tokens:
            self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Computes BM25 scores for query and returns ranked (score, metadata) pairs.
        Scores are normalized to [0, 1].
        """
        if self.bm25 is None or not self.corpus_tokens:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        max_score = float(np.max(scores)) if len(scores) > 0 else 1.0
        if max_score <= 0:
            max_score = 1.0

        # Sort indices in descending order
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in sorted_indices:
            raw_score = scores[idx]
            if raw_score > 0:
                normalized_score = float(raw_score / max_score)
                results.append((normalized_score, self.metadata[idx]))
        return results

    def save(self, storage_file: Optional[Path] = None):
        """Serializes BM25 corpus and metadata."""
        s_path = storage_file or self.storage_file
        if s_path:
            s_path = Path(s_path)
            s_path.parent.mkdir(parents=True, exist_ok=True)
            with open(s_path, "wb") as f:
                pickle.dump({
                    "corpus_tokens": self.corpus_tokens,
                    "metadata": self.metadata
                }, f)

    def load(self, storage_file: Optional[Path] = None) -> bool:
        """Loads BM25 corpus and reinitializes index."""
        s_path = storage_file or self.storage_file
        if not (s_path and Path(s_path).exists()):
            return False
        try:
            with open(s_path, "rb") as f:
                data = pickle.load(f)
                self.corpus_tokens = data.get("corpus_tokens", [])
                self.metadata = data.get("metadata", [])
                if self.corpus_tokens:
                    self.bm25 = BM25Okapi(self.corpus_tokens)
            return True
        except Exception as e:
            print(f"Error loading BM25 index: {e}")
            return False

import numpy as np
