"""
Learned Cross-Modal Contrastive Dual Encoder (PyTorch InfoNCE Alignment).

Fits lexical-morphological text features (word + char_wb TF-IDF) and standardized
288-d pure-pixel CLAHE visual descriptors strictly on the training split, then trains
coupled MLP projection heads using symmetric InfoNCE contrastive loss into a shared
512-dimensional L2-normalized hypersphere.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.ingestion.medical_image_processor import MedicalImageProcessor


class _ProjectionMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 384, out_dim: int = 512, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, p=2, dim=-1)


class CrossModalContrastiveEncoder:
    """
    Trainable PyTorch dual encoder aligning clinical text and pure-pixel medical images
    into a shared 512-D unit-norm embedding space via symmetric InfoNCE loss.
    """

    def __init__(self, embedding_dim: int = 512, seed: int = 42, temperature: float = 0.08):
        self.embedding_dim = embedding_dim
        self.seed = seed
        self.temperature = temperature
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=768, lowercase=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=512, lowercase=True)
        self.vis_scaler = StandardScaler()
        self.text_head: Optional[_ProjectionMLP] = None
        self.image_head: Optional[_ProjectionMLP] = None
        self.is_trained = False
        self.training_history: List[float] = []

    def _featurize_texts(self, texts: List[str], fit: bool = False) -> np.ndarray:
        if fit:
            xw = self.word_vec.fit_transform(texts).toarray().astype(np.float32)
            xc = self.char_vec.fit_transform(texts).toarray().astype(np.float32)
        else:
            xw = self.word_vec.transform(texts).toarray().astype(np.float32)
            xc = self.char_vec.transform(texts).toarray().astype(np.float32)
        feats = np.concatenate([xw, 0.7 * xc], axis=1)
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (feats / norms).astype(np.float32)

    def _featurize_images(self, image_paths: List[str], fit: bool = False) -> np.ndarray:
        raw = np.vstack([MedicalImageProcessor.extract_rich_visual_features(p) for p in image_paths]).astype(np.float32)
        if fit:
            scaled = self.vis_scaler.fit_transform(raw)
        else:
            scaled = self.vis_scaler.transform(raw)
        return np.clip(scaled, -8.0, 8.0).astype(np.float32)

    def fit(
        self,
        train_records: List[Dict[str, Any]],
        epochs: int = 160,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-3,
    ) -> Dict[str, Any]:
        """
        Trains text and visual projection heads strictly on train_records.
        Pairs each patient's diagnostic image pixels with the patient's textual records
        and augments text-to-text paraphrase alignment within training phenotypes.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Gather all training texts (including OCR text and radiology text) for vectorizer fit
        all_train_texts = [
            f"{r.get('category', '')} {r.get('condition', '')} {r.get('extracted_text', '')} {r.get('clinical_summary', '')}"
            for r in train_records
        ]
        # Clean reference texts if available on train split help form query-like supervision
        for r in train_records:
            if r.get("clean_reference_text"):
                all_train_texts.append(r["clean_reference_text"])

        self._featurize_texts(all_train_texts, fit=True)

        # Group train records by patient_id to create authentic (image, patient_text) pairs
        by_pid: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in train_records:
            by_pid.setdefault(r["patient_id"], {})[r["modality"]] = r

        img_paths = []
        paired_texts = []
        aux_q_texts = []
        aux_doc_texts = []

        for pid, mods in by_pid.items():
            img_rec = mods.get("diagnostic_image")
            if not img_rec:
                continue
            rx_rec = mods.get("handwritten_prescription", {})
            lab_rec = mods.get("scanned_lab_report", {})
            # Cross-modal pair: pure pixels <-> combined patient text & radiology findings
            combined_txt = " ".join([
                str(img_rec.get("clinical_impression", "")),
                str(img_rec.get("condition", "")),
                str(rx_rec.get("clinical_summary", "")),
                str(lab_rec.get("clinical_summary", "")),
            ])
            img_paths.append(img_rec["file_path"])
            paired_texts.append(combined_txt)

            # Query-style paraphrase <-> noisy OCR document pair within train split only
            for doc in (rx_rec, lab_rec, img_rec):
                if doc:
                    aux_q_texts.append(f"{doc.get('condition', '')} {doc.get('clinical_summary', '')}")
                    aux_doc_texts.append(f"{doc.get('extracted_text', '')} {doc.get('clinical_summary', '')}")

        x_vis = self._featurize_images(img_paths, fit=True)
        x_txt_for_vis = self._featurize_texts(paired_texts, fit=False)
        x_q = self._featurize_texts(aux_q_texts, fit=False)
        x_d = self._featurize_texts(aux_doc_texts, fit=False)

        t_in_dim = x_txt_for_vis.shape[1]
        v_in_dim = x_vis.shape[1]

        self.text_head = _ProjectionMLP(t_in_dim, hidden_dim=384, out_dim=self.embedding_dim, dropout=0.25)
        self.image_head = _ProjectionMLP(v_in_dim, hidden_dim=384, out_dim=self.embedding_dim, dropout=0.25)

        opt = torch.optim.AdamW(
            list(self.text_head.parameters()) + list(self.image_head.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        xv_t = torch.from_numpy(x_vis)
        xt_t = torch.from_numpy(x_txt_for_vis)
        xq_t = torch.from_numpy(x_q)
        xd_t = torch.from_numpy(x_d)

        self.training_history = []
        self.text_head.train()
        self.image_head.train()

        for _ in range(epochs):
            opt.zero_grad()

            # Cross-modal symmetric InfoNCE loss (image <-> text)
            zv = self.image_head(xv_t)
            zt = self.text_head(xt_t)
            logits_vt = torch.matmul(zv, zt.T) / self.temperature
            labels_vt = torch.arange(logits_vt.size(0), dtype=torch.long)
            loss_cm = 0.5 * (F.cross_entropy(logits_vt, labels_vt) + F.cross_entropy(logits_vt.T, labels_vt))

            # Text-to-noisy-OCR symmetric InfoNCE alignment
            zq = self.text_head(xq_t)
            zd = self.text_head(xd_t)
            logits_qd = torch.matmul(zq, zd.T) / self.temperature
            labels_qd = torch.arange(logits_qd.size(0), dtype=torch.long)
            loss_qd = 0.5 * (F.cross_entropy(logits_qd, labels_qd) + F.cross_entropy(logits_qd.T, labels_qd))

            loss = 0.65 * loss_cm + 0.35 * loss_qd
            loss.backward()
            opt.step()
            scheduler.step()
            self.training_history.append(float(loss.item()))

        self.text_head.eval()
        self.image_head.eval()
        self.is_trained = True

        return {
            "seed": self.seed,
            "epochs": epochs,
            "train_cross_modal_pairs": len(img_paths),
            "train_text_pairs": len(aux_q_texts),
            "initial_loss": round(self.training_history[0], 4),
            "final_loss": round(self.training_history[-1], 4),
        }

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> np.ndarray:
        if not self.is_trained or self.text_head is None:
            raise RuntimeError("CrossModalContrastiveEncoder must be fitted on training data first.")
        if isinstance(texts, str):
            texts = [texts]
        x = self._featurize_texts(texts, fit=False)
        z = self.text_head(torch.from_numpy(x)).cpu().numpy().astype(np.float32)
        return z

    @torch.no_grad()
    def encode_image(self, image_paths: List[str], caption_hints: Optional[List[Optional[str]]] = None, alpha_vis: float = 1.0) -> np.ndarray:
        """
        Encodes images using ONLY pure pixel features when alpha_vis == 1.0 (zero text leakage),
        or optionally blends pure visual embeddings with clinical impression text when alpha_vis < 1.0.
        """
        if not self.is_trained or self.image_head is None:
            raise RuntimeError("CrossModalContrastiveEncoder must be fitted on training data first.")
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        x_v = self._featurize_images(image_paths, fit=False)
        zv = self.image_head(torch.from_numpy(x_v)).cpu().numpy().astype(np.float32)

        if alpha_vis < 1.0 and caption_hints is not None:
            hints = [h if (h and h.strip()) else "" for h in caption_hints]
            zt = self.encode_text(hints)
            blended = []
            for i, h in enumerate(hints):
                if h:
                    v = alpha_vis * zv[i] + (1.0 - alpha_vis) * zt[i]
                    n = float(np.linalg.norm(v))
                    blended.append((v / n) if n > 0 else zv[i])
                else:
                    blended.append(zv[i])
            return np.array(blended, dtype=np.float32)
        return zv
