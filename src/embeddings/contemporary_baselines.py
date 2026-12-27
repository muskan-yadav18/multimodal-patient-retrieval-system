"""
Contemporary Multimodal Retrieval Baselines (Train-Only, Zero Test Leakage).

Implements three contemporary neural/diversification comparators on the same splits:
1. SPLADESparseExpansionEncoder (Formal et al., SIGIR 2021 style):
   Log-saturation ReLU sparse lexical expansion over clinical terms for both
   text and 288-d pure-pixel images, trained with symmetric InfoNCE + L1 sparsity.
2. ColBERTLateInteractionEncoder (Santhanam et al., NAACL 2022 style):
   Multi-vector late interaction (MaxSim over <=24 text tokens and 4x4=16 spatial
   CLAHE visual image patches) trained end-to-end with symmetric InfoNCE.
3. MMRRerankerBaseline (Carbonell & Goldstein, SIGIR 1998):
   Standard cosine Maximal Marginal Relevance greedy diversification over dense vectors.
"""

import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.ingestion.medical_image_processor import MedicalImageProcessor, apply_clahe_grayscale


def _extract_16_visual_patches(image_path: str) -> np.ndarray:
    """Extracts a 4x4 grid of 16 spatial patch descriptors (each 24-d) from pure CLAHE pixels."""
    img = Image.open(image_path).convert("L").resize((64, 64), Image.Resampling.BILINEAR)
    clahe64 = apply_clahe_grayscale(np.array(img, dtype=np.uint8), tile_grid=(4, 4), clip_limit=3.0).astype(np.float32) / 255.0
    gx = np.diff(clahe64, axis=1, prepend=clahe64[:, :1])
    gy = np.diff(clahe64, axis=0, prepend=clahe64[:1, :])
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    ori_bins = np.clip((ang / np.pi * 4.0).astype(np.int32), 0, 3)

    patches = []
    for r in range(4):
        for c in range(4):
            p = clahe64[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
            pm = mag[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
            po = ori_bins[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
            hist, _ = np.histogram(p, bins=16, range=(0.0, 1.0))
            hist = hist.astype(np.float32) / float(p.size)
            ori_e = [float(pm[po == b].mean()) if np.any(po == b) else 0.0 for b in range(4)]
            stats = [
                float(np.mean(p)),
                float(np.std(p)),
                float(np.mean(p > 0.72)),
                float(np.mean(p < 0.22)),
            ]
            patches.append(np.concatenate([stats, ori_e, hist], axis=0))
    return np.vstack(patches).astype(np.float32)  # [16, 24]


class _SPLADEHead(nn.Module):
    def __init__(self, in_dim: int, vocab_dim: int, hidden_dim: int = 384, residual_lex: bool = False):
        super().__init__()
        self.residual_lex = residual_lex
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, vocab_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.mlp(x)
        if self.residual_lex and out.shape == x.shape:
            out = out + 1.5 * x
        return torch.log1p(F.relu(out))


class SPLADESparseExpansionEncoder:
    """
    SPLADE-style Learned Sparse Neural Expansion Retriever across text & pure-pixel scans.
    """

    def __init__(self, vocab_dim: int = 768, seed: int = 42, temperature: float = 0.12):
        self.vocab_dim = vocab_dim
        self.seed = seed
        self.temperature = temperature
        self.lex_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=vocab_dim, lowercase=True)
        self.vis_scaler = StandardScaler()
        self.text_splade: Optional[_SPLADEHead] = None
        self.vis_splade: Optional[_SPLADEHead] = None
        self.is_trained = False

    def fit(self, train_records: List[Dict[str, Any]], epochs: int = 120, lr: float = 2e-3) -> Dict[str, Any]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        all_texts = [
            f"{r.get('category', '')} {r.get('condition', '')} {r.get('extracted_text', '')} {r.get('clinical_summary', '')}"
            for r in train_records
        ]
        self.lex_vec.fit(all_texts)
        vdim = len(self.lex_vec.vocabulary_)

        by_pid: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in train_records:
            by_pid.setdefault(r["patient_id"], {})[r["modality"]] = r

        img_paths, paired_texts = [], []
        q_texts, d_texts = [], []
        for mods in by_pid.values():
            img_rec = mods.get("diagnostic_image")
            if not img_rec:
                continue
            rx_rec = mods.get("handwritten_prescription", {})
            lab_rec = mods.get("scanned_lab_report", {})
            img_paths.append(img_rec["file_path"])
            paired_texts.append(" ".join([
                str(img_rec.get("clinical_impression", "")),
                str(img_rec.get("condition", "")),
                str(rx_rec.get("clinical_summary", "")),
                str(lab_rec.get("clinical_summary", "")),
            ]))
            for doc in (rx_rec, lab_rec, img_rec):
                if doc:
                    q_texts.append(f"{doc.get('condition', '')} {doc.get('clinical_summary', '')}")
                    d_texts.append(f"{doc.get('extracted_text', '')} {doc.get('clinical_summary', '')}")

        x_vis = self.vis_scaler.fit_transform(
            np.vstack([MedicalImageProcessor.extract_rich_visual_features(p) for p in img_paths]).astype(np.float32)
        )
        x_vis = np.clip(x_vis, -8.0, 8.0).astype(np.float32)
        x_tv = self.lex_vec.transform(paired_texts).toarray().astype(np.float32)
        x_q = self.lex_vec.transform(q_texts).toarray().astype(np.float32)
        x_d = self.lex_vec.transform(d_texts).toarray().astype(np.float32)

        self.text_splade = _SPLADEHead(vdim, vdim, hidden_dim=384, residual_lex=True)
        self.vis_splade = _SPLADEHead(x_vis.shape[1], vdim, hidden_dim=384, residual_lex=False)

        opt = torch.optim.AdamW(
            list(self.text_splade.parameters()) + list(self.vis_splade.parameters()),
            lr=lr,
            weight_decay=1e-3,
        )
        xv_t = torch.from_numpy(x_vis)
        xt_t = torch.from_numpy(x_tv)
        xq_t = torch.from_numpy(x_q)
        xd_t = torch.from_numpy(x_d)

        self.text_splade.train()
        self.vis_splade.train()
        for _ in range(epochs):
            opt.zero_grad()
            wv = self.vis_splade(xv_t)
            wt = self.text_splade(xt_t)
            nv = F.normalize(wv, p=2, dim=-1)
            nt = F.normalize(wt, p=2, dim=-1)
            logits_cm = torch.matmul(nv, nt.T) / self.temperature
            lbl_cm = torch.arange(logits_cm.size(0), dtype=torch.long)
            loss_cm = 0.5 * (F.cross_entropy(logits_cm, lbl_cm) + F.cross_entropy(logits_cm.T, lbl_cm))

            wq = self.text_splade(xq_t)
            wd = self.text_splade(xd_t)
            nq = F.normalize(wq, p=2, dim=-1)
            nd = F.normalize(wd, p=2, dim=-1)
            logits_qd = torch.matmul(nq, nd.T) / self.temperature
            lbl_qd = torch.arange(logits_qd.size(0), dtype=torch.long)
            loss_qd = 0.5 * (F.cross_entropy(logits_qd, lbl_qd) + F.cross_entropy(logits_qd.T, lbl_qd))

            flops_reg = 1e-4 * (torch.mean(wv.sum(dim=-1)) + torch.mean(wt.sum(dim=-1)) + torch.mean(wd.sum(dim=-1)))
            loss = 0.60 * loss_cm + 0.40 * loss_qd + flops_reg
            loss.backward()
            opt.step()

        self.text_splade.eval()
        self.vis_splade.eval()
        self.is_trained = True
        return {"vocab_dim": vdim, "epochs": epochs}

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> np.ndarray:
        x = self.lex_vec.transform(texts).toarray().astype(np.float32)
        w = self.text_splade(torch.from_numpy(x))
        return F.normalize(w, p=2, dim=-1).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_image(self, image_paths: List[str]) -> np.ndarray:
        raw = np.vstack([MedicalImageProcessor.extract_rich_visual_features(p) for p in image_paths]).astype(np.float32)
        x = np.clip(self.vis_scaler.transform(raw), -8.0, 8.0).astype(np.float32)
        w = self.vis_splade(torch.from_numpy(x))
        return F.normalize(w, p=2, dim=-1).cpu().numpy().astype(np.float32)


class _LateTokenProj(nn.Module):
    def __init__(self, in_dim: int, token_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


class ColBERTLateInteractionEncoder:
    """
    ColBERTv2-style Late-Interaction Multi-Vector Retriever:
    Represents each text record as up to 20 sub-token embeddings and each diagnostic scan
    as 16 spatial 4x4 CLAHE patch embeddings (128-d), scoring pairs via exact MaxSim.
    """

    TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")

    def __init__(self, token_dim: int = 128, max_tokens: int = 20, seed: int = 42, temperature: float = 0.08):
        self.token_dim = token_dim
        self.max_tokens = max_tokens
        self.seed = seed
        self.temperature = temperature
        self.tok_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=384, lowercase=True)
        self.patch_scaler = StandardScaler()
        self.text_proj: Optional[_LateTokenProj] = None
        self.patch_proj: Optional[_LateTokenProj] = None
        self.is_trained = False

    def _text_to_token_mat(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        toks = self.TOKEN_RE.findall(text.lower())[: self.max_tokens]
        if not toks:
            toks = ["empty"]
        feats = self.tok_vec.transform(toks).toarray().astype(np.float32)
        mat = np.zeros((self.max_tokens, feats.shape[1]), dtype=np.float32)
        mask = np.zeros((self.max_tokens,), dtype=np.float32)
        n = min(len(toks), self.max_tokens)
        mat[:n] = feats[:n]
        mask[:n] = 1.0
        return mat, mask

    def _batch_texts(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        mats, masks = zip(*(self._text_to_token_mat(t) for t in texts))
        return torch.from_numpy(np.stack(mats)), torch.from_numpy(np.stack(masks))

    def fit(self, train_records: List[Dict[str, Any]], epochs: int = 90, lr: float = 2e-3) -> Dict[str, Any]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        vocab_tokens = []
        for r in train_records:
            vocab_tokens.extend(self.TOKEN_RE.findall(f"{r.get('condition', '')} {r.get('extracted_text', '')} {r.get('clinical_summary', '')}".lower()))
        self.tok_vec.fit(vocab_tokens or ["clinical"])
        t_in = len(self.tok_vec.vocabulary_)

        by_pid: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in train_records:
            by_pid.setdefault(r["patient_id"], {})[r["modality"]] = r

        img_paths, paired_texts = [], []
        q_texts, d_texts = [], []
        for mods in by_pid.values():
            img_rec = mods.get("diagnostic_image")
            if not img_rec:
                continue
            rx_rec = mods.get("handwritten_prescription", {})
            lab_rec = mods.get("scanned_lab_report", {})
            img_paths.append(img_rec["file_path"])
            paired_texts.append(" ".join([
                str(img_rec.get("clinical_impression", "")),
                str(img_rec.get("condition", "")),
                str(rx_rec.get("clinical_summary", "")),
                str(lab_rec.get("clinical_summary", "")),
            ]))
            for doc in (rx_rec, lab_rec, img_rec):
                if doc:
                    q_texts.append(f"{doc.get('condition', '')} {doc.get('clinical_summary', '')}")
                    d_texts.append(f"{doc.get('extracted_text', '')} {doc.get('clinical_summary', '')}")

        raw_patches = np.stack([_extract_16_visual_patches(p) for p in img_paths], axis=0)  # [N, 16, 24]
        B_n, P_n, F_n = raw_patches.shape
        scaled_p = np.clip(self.patch_scaler.fit_transform(raw_patches.reshape(-1, F_n)), -8.0, 8.0).reshape(B_n, P_n, F_n).astype(np.float32)

        xv_t = torch.from_numpy(scaled_p)  # [N, 16, 24]
        xt_mat, xt_mask = self._batch_texts(paired_texts)
        xq_mat, xq_mask = self._batch_texts(q_texts)
        xd_mat, xd_mask = self._batch_texts(d_texts)

        self.text_proj = _LateTokenProj(t_in, self.token_dim)
        self.patch_proj = _LateTokenProj(F_n, self.token_dim)
        opt = torch.optim.AdamW(
            list(self.text_proj.parameters()) + list(self.patch_proj.parameters()),
            lr=lr,
            weight_decay=1e-3,
        )

        def maxsim_matrix(q_emb: torch.Tensor, q_msk: torch.Tensor, d_emb: torch.Tensor, d_msk: Optional[torch.Tensor] = None) -> torch.Tensor:
            # q_emb: [Q, Lq, D], d_emb: [M, Ld, D] -> [Q, M]
            sim_tok = torch.einsum("qld,mkd->qmlk", q_emb, d_emb)
            if d_msk is not None:
                sim_tok = sim_tok.masked_fill((d_msk == 0)[None, :, None, :], -1e4)
            max_per_q = sim_tok.max(dim=-1).values  # [Q, M, Lq]
            denom = q_msk.sum(dim=-1, keepdim=True).clamp(min=1.0)
            return (max_per_q * q_msk[:, None, :]).sum(dim=-1) / denom

        self.text_proj.train()
        self.patch_proj.train()
        batch_sz = 48
        n_qd = xq_mat.size(0)
        for _ in range(epochs):
            opt.zero_grad()
            # Mini-batch cross-modal pairs if N > batch_sz
            if xv_t.size(0) > batch_sz:
                cm_idx = torch.randperm(xv_t.size(0))[:batch_sz]
                qv = self.text_proj(xt_mat[cm_idx])
                pv = self.patch_proj(xv_t[cm_idx])
                scores_tv = maxsim_matrix(qv, xt_mask[cm_idx], pv) / self.temperature
            else:
                qv = self.text_proj(xt_mat)
                pv = self.patch_proj(xv_t)
                scores_tv = maxsim_matrix(qv, xt_mask, pv) / self.temperature
            lbl_cm = torch.arange(scores_tv.size(0), dtype=torch.long)
            loss_cm = 0.5 * (F.cross_entropy(scores_tv, lbl_cm) + F.cross_entropy(scores_tv.T, lbl_cm))

            qd_idx = torch.randperm(n_qd)[: min(batch_sz, n_qd)]
            eq = self.text_proj(xq_mat[qd_idx])
            ed = self.text_proj(xd_mat[qd_idx])
            scores_qd = maxsim_matrix(eq, xq_mask[qd_idx], ed, xd_mask[qd_idx]) / self.temperature
            lbl_qd = torch.arange(scores_qd.size(0), dtype=torch.long)
            loss_qd = 0.5 * (F.cross_entropy(scores_qd, lbl_qd) + F.cross_entropy(scores_qd.T, lbl_qd))

            loss = 0.60 * loss_cm + 0.40 * loss_qd
            loss.backward()
            opt.step()

        self.text_proj.eval()
        self.patch_proj.eval()
        self.is_trained = True
        return {"token_dim": self.token_dim, "epochs": epochs}

    @torch.no_grad()
    def encode_corpus(self, records: List[Dict[str, Any]], texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        max_len = max(self.max_tokens, 16)
        vecs = np.zeros((len(records), max_len, self.token_dim), dtype=np.float32)
        masks = np.zeros((len(records), max_len), dtype=np.float32)

        txt_idx = [i for i, r in enumerate(records) if r["modality"] != "diagnostic_image"]
        img_idx = [i for i, r in enumerate(records) if r["modality"] == "diagnostic_image"]

        if txt_idx:
            tm, mk = self._batch_texts([texts[i] for i in txt_idx])
            emb = self.text_proj(tm).cpu().numpy()
            mk_np = mk.cpu().numpy()
            for pos, i in enumerate(txt_idx):
                vecs[i, : self.max_tokens] = emb[pos]
                masks[i, : self.max_tokens] = mk_np[pos]

        if img_idx:
            raw_p = np.stack([_extract_16_visual_patches(records[i]["file_path"]) for i in img_idx], axis=0)
            B_n, P_n, F_n = raw_p.shape
            sp = np.clip(self.patch_scaler.transform(raw_p.reshape(-1, F_n)), -8.0, 8.0).reshape(B_n, P_n, F_n).astype(np.float32)
            emb_i = self.patch_proj(torch.from_numpy(sp)).cpu().numpy()
            for pos, i in enumerate(img_idx):
                vecs[i, :P_n] = emb_i[pos]
                masks[i, :P_n] = 1.0

        return vecs, masks

    @torch.no_grad()
    def score_query(self, query: str, corpus_vecs: np.ndarray, corpus_masks: np.ndarray) -> np.ndarray:
        qm, q_msk = self._batch_texts([query])
        q_emb = self.text_proj(qm).cpu().numpy()[0]  # [Lq, D]
        qm_np = q_msk.cpu().numpy()[0]
        # [M, Ld, D] x [Lq, D] -> [M, Lq, Ld]
        sim = np.einsum("mld,qd->mqd" if False else "kd,mld->mkl", q_emb, corpus_vecs)
        sim = np.where(corpus_masks[:, None, :] > 0, sim, -1e4)
        max_q = sim.max(axis=-1)  # [M, Lq]
        denom = max(float(qm_np.sum()), 1.0)
        return (max_q * qm_np[None, :]).sum(axis=-1) / denom


class MMRRerankerBaseline:
    """Standard Maximal Marginal Relevance (MMR) diversification using dense cosine similarity."""

    def __init__(self, lam: float = 0.70):
        self.lam = lam

    def rerank(self, candidates: List[Dict[str, Any]], cand_vecs: np.ndarray, top_k: int = 10) -> List[Dict[str, Any]]:
        if not candidates or top_k <= 0:
            return []
        remaining = list(range(len(candidates)))
        selected_idx: List[int] = []
        limit = min(top_k, len(candidates))

        for _ in range(limit):
            best_i = remaining[0]
            best_score = -1e9
            for idx in remaining:
                rel = float(candidates[idx].get("hybrid_score", candidates[idx].get("dense_score", 0.0)))
                if not selected_idx:
                    red = 0.0
                else:
                    red = max(float(np.dot(cand_vecs[idx], cand_vecs[s])) for s in selected_idx)
                mmr_score = self.lam * rel - (1.0 - self.lam) * red
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_i = idx
            selected_idx.append(best_i)
            remaining.remove(best_i)

        return [candidates[i].copy() for i in selected_idx]
