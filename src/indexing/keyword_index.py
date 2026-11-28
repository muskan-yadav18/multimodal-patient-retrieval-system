"""
Indexing Stage: BM25 Sparse Lexical Index.
Provides tokenized BM25 keyword retrieval for exact clinical entities, dosages, and test names.
"""

import pickle
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from rank_bm25 import BM25Okapi


class BM25KeywordIndex:
    """
    Maintains a BM25 index over clinical document representations
    for exact token matching and sparse retrieval.
    """

    def __init__(self, storage_file: Optional[Path] = None):
        self.storage_file = Path(storage_file) if storage_file else None
        self.corpus_tokens: List[List[str]] = []
        self.metadata: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Okapi] = None

    def tokenize(self, text: str) -> List[str]:
        """
        Clinical tokenizer preserving alphanumeric medical terms, decimal labs,
        compound identifiers (e.g., PID-NEPH-101), and splitting hyphenated drugs.
        """
        text_clean = re.sub(r"[^a-zA-Z0-9\.\-\s]", " ", text.lower())
        tokens: List[str] = []
        for raw_tok in text_clean.split():
            tok = raw_tok.strip(".-")
            if len(tok) <= 1:
                continue
            tokens.append(tok)
            if "-" in tok:
                for sub in tok.split("-"):
                    sub = sub.strip(".")
                    if len(sub) > 1:
                        tokens.append(sub)
        return tokens

    def _build_bm25(self):
        if not self.corpus_tokens:
            self.bm25 = None
            return
        self.bm25 = BM25Okapi(self.corpus_tokens)
        # Small-corpus guard: RSJ IDF turns non-positive when N <= 2
        if len(self.corpus_tokens) <= 2:
            self.bm25.idf = {tok: max(float(val), 0.5) for tok, val in self.bm25.idf.items()}

    def add_records(self, texts: List[str], metadata_list: List[Dict[str, Any]]):
        """Builds or extends BM25 index from a batch of clinical text documents."""
        if not texts:
            return
        if len(texts) != len(metadata_list):
            raise ValueError(f"Texts count ({len(texts)}) != metadata count ({len(metadata_list)})")
        new_tokens = [self.tokenize(t) for t in texts]
        self.corpus_tokens.extend(new_tokens)
        self.metadata.extend(metadata_list)
        self._build_bm25()

    def count(self) -> int:
        """Returns total documents in BM25 corpus."""
        return len(self.metadata)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Computes BM25 scores for query and returns ranked (score, metadata) pairs.
        Scores are normalized to [0, 1].
        """
        if self.bm25 is None or not self.corpus_tokens or top_k <= 0:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        max_score = float(np.max(scores)) if len(scores) > 0 else 0.0

        if max_score <= 0.0:
            # Overlap fallback if all query tokens exceed RSJ document-frequency cutoff
            q_set = set(query_tokens)
            scores = np.array(
                [len(q_set & set(doc_toks)) / len(q_set) for doc_toks in self.corpus_tokens],
                dtype=np.float32,
            )
            max_score = float(np.max(scores)) if len(scores) > 0 else 0.0
            if max_score <= 0.0:
                return []

        sorted_indices = np.argsort(-scores)[:top_k]

        results = []
        for idx in sorted_indices:
            raw_score = float(scores[idx])
            if raw_score > 0:
                normalized_score = float(raw_score / max_score)
                results.append((normalized_score, self.metadata[int(idx)]))
        return results

    def save(self, storage_file: Optional[Path] = None):
        """Serializes BM25 corpus and metadata."""
        s_path = Path(storage_file) if storage_file else self.storage_file
        if s_path:
            s_path.parent.mkdir(parents=True, exist_ok=True)
            with open(s_path, "wb") as f:
                pickle.dump(
                    {
                        "corpus_tokens": self.corpus_tokens,
                        "metadata": self.metadata,
                    },
                    f,
                )

    def load(self, storage_file: Optional[Path] = None) -> bool:
        """Loads BM25 corpus and reinitializes index."""
        s_path = Path(storage_file) if storage_file else self.storage_file
        if not (s_path and s_path.exists()):
            return False
        try:
            with open(s_path, "rb") as f:
                data = pickle.load(f)
            self.corpus_tokens = data.get("corpus_tokens", [])
            self.metadata = data.get("metadata", [])
            if len(self.corpus_tokens) != len(self.metadata):
                return False
            self._build_bm25()
            return True
        except Exception as e:
            print(f"Error loading BM25 index: {e}")
            return False
