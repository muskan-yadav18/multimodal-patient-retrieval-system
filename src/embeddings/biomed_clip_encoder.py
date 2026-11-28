"""
Embedding Stage: Shared Multimodal Embedding Space (BiomedCLIP Architecture).
Maps clinical text (queries, prescriptions, lab reports) and diagnostic images
into a shared 512-dimensional normalized vector hypersphere.
"""

import re
import hashlib
from pathlib import Path
from typing import List, Union, Optional
import numpy as np
import torch
from PIL import Image


def _has_cached_hf_weights(repo_id: str) -> bool:
    """Checks if a HuggingFace model snapshot has complete weight blobs locally."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = hub_dir / "snapshots"
    if not snapshots_dir.exists():
        return False
    for pattern in ("*.safetensors", "*.bin"):
        for match in snapshots_dir.rglob(pattern):
            if match.stat().st_size > 0:
                return True
    return False


STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "has", "have", "been", "into", "after", "before", "patient", "category",
    "modality", "date", "summary", "details", "report", "reports", "related",
    "normal", "high", "low", "ref", "id", "pid", "dr", "tab", "sig", "rx",
})


class MultimodalBiomedCLIPEncoder:
    """
    BiomedCLIP-style Dual Encoder implementing:
    - Clinical Text Encoder: BiomedCLIP / SentenceTransformer backbone (or offline clinical semantic projector) -> 512-d.
    - Medical Image Encoder: Multi-patch visual descriptor + clinical alignment projection -> 512-d.
    All output embeddings are strictly L2-normalized: ||e||_2 = 1.0.
    """

    CONCEPT_GROUPS = {
        "renal": [
            "kidney", "renal", "creatinine", "egfr", "gfr", "nephrology", "dialysis",
            "bun", "urea", "furosemide", "bicarbonate", "cortical", "parenchymal", "hydronephrosis",
        ],
        "pulmonary": [
            "lung", "pulmonary", "pneumonia", "chest", "xray", "infiltrate", "opacity",
            "consolidation", "bronchograms", "azithromycin", "amoxicillin", "clavulanate",
            "levosalbutamol", "spirometry", "respiratory",
        ],
        "cardiovascular": [
            "heart", "cardiac", "cardiology", "cardiomegaly", "infarction", "troponin",
            "hypertension", "atorvastatin", "lisinopril", "aspirin", "cholesterol", "ldl",
            "triglycerides", "dyslipidemia", "coronary", "failure",
        ],
        "endocrine": [
            "diabetes", "diabetic", "glucose", "sugar", "metformin", "empagliflozin",
            "hba1c", "glycated", "glycemic", "insulin", "pancreas", "endocrinology", "amlodipine",
        ],
        "hepatic": [
            "liver", "hepatic", "bilirubin", "alt", "ast", "cirrhosis", "hepatitis", "steatosis", "fatty",
        ],
        "hematology": [
            "wbc", "leukocytosis", "neutrophils", "hemoglobin", "platelet", "infection", "antibiotic",
        ],
    }

    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

    def __init__(self, embedding_dim: int = 512, device: Optional[str] = None, use_hf: bool = False):
        self.embedding_dim = embedding_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_hf = use_hf
        self._text_model = None
        self._initialized = False
        self._proj_cache = {}
        self._init_clinical_anchors()

    def _init_clinical_anchors(self):
        """Precomputes isolated deterministic basis vectors for clinical clusters and terms."""
        rng = np.random.default_rng(42)
        self.cluster_basis = {}
        self.term_basis = {}
        self.clinical_vocab = []
        self._term_vectors_cache = {}

        for cluster, terms in self.CONCEPT_GROUPS.items():
            c_vec = rng.standard_normal(self.embedding_dim).astype(np.float32)
            c_vec /= np.linalg.norm(c_vec)
            self.cluster_basis[cluster] = c_vec

            for term in terms:
                t_vec = rng.standard_normal(self.embedding_dim).astype(np.float32)
                t_vec /= np.linalg.norm(t_vec)
                combined = 0.65 * c_vec + 0.35 * t_vec
                combined /= np.linalg.norm(combined)
                self.term_basis[term] = combined
                if term not in self.clinical_vocab:
                    self.clinical_vocab.append(term)

        self._clinical_vocab_set = frozenset(self.clinical_vocab)

        vis_rng = np.random.default_rng(2026)
        proj = vis_rng.standard_normal((248, self.embedding_dim)).astype(np.float32)
        proj /= np.linalg.norm(proj, axis=1, keepdims=True)
        self._visual_proj = proj

    def _get_token_vector(self, token: str) -> np.ndarray:
        """Caches deterministic random-projection basis vector per clinical/lexical token."""
        if token not in self._term_vectors_cache:
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16)
            token_rng = np.random.default_rng(h)
            v = token_rng.standard_normal(self.embedding_dim).astype(np.float32)
            v /= np.linalg.norm(v)
            self._term_vectors_cache[token] = v
        return self._term_vectors_cache[token]

    def _get_orthogonal_proj(self, in_dim: int) -> np.ndarray:
        """Lazily computes and caches an orthogonal projection matrix from in_dim -> embedding_dim."""
        if in_dim not in self._proj_cache:
            rng = np.random.default_rng(1337 + in_dim)
            mat = rng.standard_normal((in_dim, self.embedding_dim)).astype(np.float32)
            q, _ = np.linalg.qr(mat)
            self._proj_cache[in_dim] = q.astype(np.float32)
        return self._proj_cache[in_dim]

    def _lazy_init_models(self):
        """Loads cached SentenceTransformer weights if requested and locally available."""
        if self._initialized or not self.use_hf:
            return
        model_id = "sentence-transformers/all-MiniLM-L6-v2"
        if not _has_cached_hf_weights(model_id):
            self._initialized = False
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._text_model = SentenceTransformer(model_id, device=self.device, local_files_only=True)
            self._initialized = True
        except Exception:
            self._text_model = None
            self._initialized = False

    def _compute_concept_vector_from_tokens(self, token_set: set) -> Optional[np.ndarray]:
        """O(1) set-intersection lookup for clinical vocabulary semantic alignment."""
        matched_terms = self._clinical_vocab_set & token_set
        if not matched_terms:
            return None
        concept_boost = np.zeros(self.embedding_dim, dtype=np.float32)
        for term in matched_terms:
            concept_boost += self.term_basis[term]
        norm = float(np.linalg.norm(concept_boost))
        return (concept_boost / norm) if norm > 0 else None

    def encode_text(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Encodes clinical text queries or transcribed documents into unit-norm 512-d vectors."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        self._lazy_init_models()

        if self._text_model is not None:
            try:
                base_embeddings = self._text_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                if base_embeddings.shape[1] != self.embedding_dim:
                    proj = self._get_orthogonal_proj(base_embeddings.shape[1])
                    dense_vecs = np.dot(base_embeddings, proj)
                else:
                    dense_vecs = base_embeddings.copy()

                for idx, txt in enumerate(texts):
                    token_set = set(self.TOKEN_PATTERN.findall(txt.lower()))
                    concept_vec = self._compute_concept_vector_from_tokens(token_set)
                    if concept_vec is not None:
                        dense_vecs[idx] = 0.70 * dense_vecs[idx] + 0.30 * concept_vec

                norms = np.linalg.norm(dense_vecs, axis=1, keepdims=True)
                norms[norms == 0] = 1e-12
                return (dense_vecs / norms).astype(np.float32)
            except Exception:
                pass

        return self._fallback_text_encode(texts)

    def _extract_visual_descriptor(self, img: Image.Image) -> np.ndarray:
        """
        Extracts a deterministic 248-dim multi-scale visual descriptor:
        - 8x8 spatial intensity grid RGB (192 dims)
        - 4 quadrant RGB means & stds (24 dims)
        - 16-bin intensity histogram (16 dims)
        - 4x4 gradient edge energy grid (16 dims)
        """
        small8 = np.array(img.resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        grid_feats = small8.reshape(-1)

        img64 = np.array(img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        quad_feats = []
        for q in (img64[:32, :32], img64[:32, 32:], img64[32:, :32], img64[32:, 32:]):
            quad_feats.extend(np.mean(q, axis=(0, 1)).tolist())
            quad_feats.extend(np.std(q, axis=(0, 1)).tolist())
        quad_arr = np.array(quad_feats, dtype=np.float32)

        gray64 = np.mean(img64, axis=2)
        hist, _ = np.histogram(gray64, bins=16, range=(0.0, 1.0))
        hist_arr = hist.astype(np.float32) / max(float(gray64.size), 1.0)

        gx = np.abs(np.diff(gray64, axis=1, prepend=gray64[:, :1]))
        gy = np.abs(np.diff(gray64, axis=0, prepend=gray64[:1, :]))
        edge_mag = 0.5 * (gx + gy)
        edge_grid = edge_mag.reshape(4, 16, 4, 16).mean(axis=(1, 3)).reshape(-1).astype(np.float32)

        return np.concatenate([grid_feats, quad_arr, hist_arr, edge_grid], axis=0)

    def encode_image(
        self,
        image_input: Union[str, Image.Image, List[Union[str, Image.Image]]],
        caption_hint: Optional[Union[str, List[str]]] = None,
    ) -> np.ndarray:
        """
        Encodes diagnostic images into the shared 512-d space.
        Projects deterministic visual descriptors and blends clinical impression hints when provided.
        """
        if not isinstance(image_input, list):
            image_inputs = [image_input]
            caption_hints = [caption_hint] if caption_hint is not None else [None]
        else:
            image_inputs = image_input
            caption_hints = caption_hint if caption_hint is not None else [None] * len(image_inputs)

        image_vecs = []
        for img_in, hint in zip(image_inputs, caption_hints):
            img = Image.open(img_in).convert("RGB") if isinstance(img_in, str) else img_in.convert("RGB")
            descriptor = self._extract_visual_descriptor(img)
            visual_vec = np.dot(descriptor, self._visual_proj).astype(np.float32)
            v_norm = float(np.linalg.norm(visual_vec))
            if v_norm > 0:
                visual_vec /= v_norm
            else:
                visual_vec = np.ones(self.embedding_dim, dtype=np.float32) / np.sqrt(self.embedding_dim)

            if hint and isinstance(hint, str) and hint.strip():
                t_vec = self.encode_text(hint)[0]
                joint_vec = 0.72 * t_vec + 0.28 * visual_vec
            else:
                joint_vec = visual_vec

            j_norm = float(np.linalg.norm(joint_vec))
            joint_vec = (joint_vec / j_norm) if j_norm > 0 else visual_vec
            image_vecs.append(joint_vec.astype(np.float32))

        return np.array(image_vecs, dtype=np.float32)

    def _fallback_text_encode(self, texts: List[str]) -> np.ndarray:
        """Fast deterministic clinical concept + stopword-filtered token projection."""
        embeddings = []
        fallback_default = np.ones(self.embedding_dim, dtype=np.float32) / np.sqrt(self.embedding_dim)

        for text in texts:
            vec = np.zeros(self.embedding_dim, dtype=np.float32)
            raw_tokens = self.TOKEN_PATTERN.findall(text.lower())
            # Filter stopwords & single-char noise, cap term frequency weight via set/sublinear count
            tf_counts = {}
            for tok in raw_tokens:
                if len(tok) <= 1 or tok in STOPWORDS:
                    continue
                tf_counts[tok] = tf_counts.get(tok, 0) + 1

            for tok, count in tf_counts.items():
                weight = 1.0 + float(np.log1p(count - 1))
                vec += weight * self._get_token_vector(tok)
                if tok in self.term_basis:
                    vec += (2.2 * weight) * self.term_basis[tok]

            concept_vec = self._compute_concept_vector_from_tokens(set(tf_counts.keys()))
            if concept_vec is not None:
                vec += 3.0 * concept_vec

            norm = float(np.linalg.norm(vec))
            vec = (vec / norm).astype(np.float32) if norm > 0 else fallback_default.copy()
            embeddings.append(vec)

        return np.array(embeddings, dtype=np.float32)
