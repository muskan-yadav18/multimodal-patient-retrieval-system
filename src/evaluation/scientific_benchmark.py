"""
Comprehensive Scientific Benchmark & Statistical Validation Suite.

Runs reproducible multi-seed evaluation on the patient-disjoint 576-record cohort
(192 patients, 12 specialties, 48 phenotypes: 96 Train / 48 Val / 48 Test):
  - Validation sweep (72 val queries on 144 val records)
  - 5-seed Held-Out Test evaluation (144 test queries x 5 seeds = 720 query runs)
  - Eleven configurations comparing traditional sparse/dense, contemporary neural
    models (SPLADE-style sparse expansion, ColBERT-style multi-vector MaxSim,
    InfoNCE Dense, Hybrid RRF, Standard Cosine MMR), and Proposed Progressive Rerank
  - Strict Pure-Pixel Cross-Modal Retrieval (Text->Image & Image->Text across 48 unseen patients)
  - Mechanistic Pure-Pixel vs. Multimodal Diagnostic Analysis (Cosine margin & Dense-Sparse Jaccard/Spearman)
  - Re-ranker Component Ablations, Query-Type Breakdown, and 1,000-Run CPU Latency Profile
  - Paired Wilcoxon signed-rank tests and 95% bootstrap confidence intervals
"""

import argparse
import ctypes
import json
import os
import time
import winreg
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.build_index import format_record_for_indexing
from src.config import DOCS_DIR
from src.datasets.expanded_cohort_generator import generate_expanded_benchmark_cohort
from src.embeddings.biomed_clip_encoder import MultimodalBiomedCLIPEncoder
from src.embeddings.contemporary_baselines import (
    ColBERTLateInteractionEncoder,
    MMRRerankerBaseline,
    SPLADESparseExpansionEncoder,
)
from src.embeddings.contrastive_aligner import CrossModalContrastiveEncoder
from src.indexing.faiss_index import FAISSIndexManager
from src.indexing.keyword_index import BM25KeywordIndex
from src.ingestion.medical_image_processor import MedicalImageProcessor
from src.ingestion.ocr_handwritten import HandwrittenPrescriptionExtractor
from src.ingestion.ocr_scanned_reports import ScannedLabReportExtractor
from src.retrieval.clinical_reranker import ClinicalRelevanceReranker
from src.retrieval.hybrid_search import HybridRetriever


def get_system_specs() -> Dict[str, Any]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu_name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        cpu_name = cpu_name.strip()
    except Exception:
        cpu_name = "Intel x86_64 CPU"
    import torch
    return {
        "cpu": cpu_name,
        "logical_cores": os.cpu_count(),
        "ram_gb": round(m.ullTotalPhys / (1024 ** 3), 2),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


def compute_ranking_metrics(retrieved_ids: List[str], relevant_ids: List[str], docs: List[Dict[str, Any]]) -> Dict[str, float]:
    rel_set = set(relevant_ids)
    m: Dict[str, float] = {}
    for k in (1, 3, 5):
        sub = retrieved_ids[:k]
        hits = sum(1 for rid in sub if rid in rel_set)
        m[f"P@{k}"] = hits / k
        m[f"R@{k}"] = hits / len(rel_set) if rel_set else 0.0

    rr = 0.0
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid in rel_set:
            rr = 1.0 / rank
            break
    m["MRR"] = rr

    ap = 0.0
    hits = 0
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid in rel_set:
            hits += 1
            ap += hits / rank
    m["MAP"] = ap / len(rel_set) if rel_set else 0.0

    dcg = 0.0
    for rank, rid in enumerate(retrieved_ids[:5], 1):
        if rid in rel_set:
            dcg += 1.0 / np.log2(rank + 1.0)
    idcg = sum(1.0 / np.log2(r + 1.0) for r in range(1, min(len(rel_set), 5) + 1))
    m["NDCG@5"] = (dcg / idcg) if idcg > 0 else 0.0

    top3_mods = {d.get("modality", "") for d in docs[:3]}
    m["Modality_Diversity@3"] = len(top3_mods) / 3.0 if docs else 0.0
    return m


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _build_split_indexes(records: List[Dict[str, Any]], dense_encoder: Any, pure_pixel_images: bool = True):
    faiss_mgr = FAISSIndexManager(dimension=512)
    bm25_idx = BM25KeywordIndex()

    texts = [format_record_for_indexing(r) for r in records]
    vecs = np.zeros((len(records), 512), dtype=np.float32)

    text_indices = [i for i, r in enumerate(records) if r["modality"] != "diagnostic_image"]
    img_indices = [i for i, r in enumerate(records) if r["modality"] == "diagnostic_image"]

    if text_indices:
        t_vecs = dense_encoder.encode_text([texts[i] for i in text_indices])
        for pos, idx in enumerate(text_indices):
            vecs[idx] = t_vecs[pos]

    if img_indices:
        img_paths = [records[i]["file_path"] for i in img_indices]
        if isinstance(dense_encoder, CrossModalContrastiveEncoder):
            if pure_pixel_images:
                i_vecs = dense_encoder.encode_image(img_paths, alpha_vis=1.0)
            else:
                hints = [records[i].get("clinical_impression", "") for i in img_indices]
                i_vecs = dense_encoder.encode_image(img_paths, caption_hints=hints, alpha_vis=0.60)
        else:
            if pure_pixel_images:
                i_vecs = dense_encoder.encode_image(img_paths, caption_hint=[None] * len(img_paths))
            else:
                hints = [records[i].get("clinical_impression", "") for i in img_indices]
                i_vecs = dense_encoder.encode_image(img_paths, caption_hint=hints)
        for pos, idx in enumerate(img_indices):
            vecs[idx] = i_vecs[pos]

    faiss_mgr.add_records(vecs, records)
    bm25_idx.add_records(texts, records)
    return faiss_mgr, bm25_idx, texts, vecs


def _build_splade_index(records: List[Dict[str, Any]], texts: List[str], splade_enc: SPLADESparseExpansionEncoder):
    vdim = len(splade_enc.lex_vec.vocabulary_)
    vecs = np.zeros((len(records), vdim), dtype=np.float32)
    t_idx = [i for i, r in enumerate(records) if r["modality"] != "diagnostic_image"]
    i_idx = [i for i, r in enumerate(records) if r["modality"] == "diagnostic_image"]
    if t_idx:
        tv = splade_enc.encode_text([texts[i] for i in t_idx])
        for p, i in enumerate(t_idx):
            vecs[i] = tv[p]
    if i_idx:
        iv = splade_enc.encode_image([records[i]["file_path"] for i in i_idx])
        for p, i in enumerate(i_idx):
            vecs[i] = iv[p]
    return vecs


def evaluate_split(
    records: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    train_records: List[Dict[str, Any]],
    contrastive_enc: CrossModalContrastiveEncoder,
    heuristic_enc: MultimodalBiomedCLIPEncoder,
    splade_enc: SPLADESparseExpansionEncoder = None,
    colbert_enc: ColBERTLateInteractionEncoder = None,
    alpha: float = 0.35,
    rrf_k: int = 40,
    rerank_weights: Dict[str, float] = None,
    include_diagnostics: bool = False,
) -> Dict[str, Any]:
    train_texts = [format_record_for_indexing(r) for r in train_records]
    tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=2000)
    tfidf_vec.fit(train_texts)

    h_faiss, h_bm25, split_texts, _ = _build_split_indexes(records, heuristic_enc, pure_pixel_images=True)
    c_pure_faiss, c_bm25, _, pure_doc_vecs = _build_split_indexes(records, contrastive_enc, pure_pixel_images=True)
    c_mm_faiss, _, _, mm_doc_vecs = _build_split_indexes(records, contrastive_enc, pure_pixel_images=False)

    rec_id_to_pos = {r["record_id"]: idx for idx, r in enumerate(records)}
    doc_tfidf_mat = tfidf_vec.transform(split_texts)

    splade_mat = _build_splade_index(records, split_texts, splade_enc) if splade_enc is not None else None
    if colbert_enc is not None:
        cb_vecs, cb_masks = colbert_enc.encode_corpus(records, split_texts)
    else:
        cb_vecs, cb_masks = None, None

    hybrid_pure = HybridRetriever(c_pure_faiss, c_bm25, default_alpha=alpha, rrf_k=rrf_k)
    hybrid_mm = HybridRetriever(c_mm_faiss, c_bm25, default_alpha=alpha, rrf_k=rrf_k)
    reranker = ClinicalRelevanceReranker(weights=rerank_weights)
    mmr_reranker = MMRRerankerBaseline(lam=0.70)

    methods = [
        "Heuristic Dense Baseline (No Training)",
        "TF-IDF Baseline",
        "Sparse Only (BM25)",
        "Contrastive Dense (Multimodal Img+Text)",
        "Contrastive Dense (Pure-Pixel Images)",
        "Hybrid Fusion (Dense Pure-Pixel + BM25)",
        "Hybrid + Standard Cosine MMR",
        "Proposed Full Pipeline (Multimodal + Rerank)",
        "Proposed Full Pipeline (Pure-Pixel + Rerank)",
    ]
    if splade_mat is not None:
        methods.insert(3, "SPLADE Sparse Expansion (Trained)")
    if cb_vecs is not None:
        methods.insert(7 if splade_mat is not None else 6, "ColBERT Late-Interaction (MaxSim)")

    per_method_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
    per_method_by_type: Dict[str, Dict[str, List[Dict[str, float]]]] = {m: {} for m in methods}
    failure_cases: List[Dict[str, Any]] = []
    success_cases: List[Dict[str, Any]] = []

    # Diagnostic accumulators for Pure-Pixel vs Multimodal mechanism analysis
    diag_pure_jacc, diag_mm_jacc = [], []
    diag_pure_rho, diag_mm_rho = [], []
    diag_pure_margin, diag_mm_margin = [], []
    diag_pure_img_hit3, diag_mm_img_hit3 = [], []

    for q_obj in queries:
        q = q_obj["query"]
        rel_ids = q_obj["relevant_ids"]
        qtype = q_obj.get("query_type", "general")

        hq = heuristic_enc.encode_text(q)[0]
        res_h = [meta for _, meta in h_faiss.search(hq, top_k=10)]

        qt = tfidf_vec.transform([q])
        sims = cosine_similarity(qt, doc_tfidf_mat).flatten()
        res_tfidf = [records[i] for i in np.argsort(-sims)[:10]]

        res_bm25 = [meta for _, meta in c_bm25.search(q, top_k=10)]

        cq = contrastive_enc.encode_text([q])[0]
        res_cd_pure = [meta for _, meta in c_pure_faiss.search(cq, top_k=10)]
        res_cd_mm = [meta for _, meta in c_mm_faiss.search(cq, top_k=10)]

        cand_pure = hybrid_pure.search(q, cq, top_k=24, fusion_method="rrf")
        res_hyb_pure = cand_pure[:10]

        cand_vecs_pure = np.vstack([pure_doc_vecs[rec_id_to_pos[c["record_id"]]] for c in cand_pure]) if cand_pure else np.zeros((0, 512))
        res_mmr = mmr_reranker.rerank(cand_pure, cand_vecs_pure, top_k=10)

        res_prop_pure = reranker.rerank(q, cand_pure, top_k=10)

        cand_mm = hybrid_mm.search(q, cq, top_k=24, fusion_method="rrf")
        res_prop_mm = reranker.rerank(q, cand_mm, top_k=10)

        mapping = {
            "Heuristic Dense Baseline (No Training)": res_h,
            "TF-IDF Baseline": res_tfidf,
            "Sparse Only (BM25)": res_bm25,
            "Contrastive Dense (Multimodal Img+Text)": res_cd_mm,
            "Contrastive Dense (Pure-Pixel Images)": res_cd_pure,
            "Hybrid Fusion (Dense Pure-Pixel + BM25)": res_hyb_pure,
            "Hybrid + Standard Cosine MMR": res_mmr,
            "Proposed Full Pipeline (Multimodal + Rerank)": res_prop_mm,
            "Proposed Full Pipeline (Pure-Pixel + Rerank)": res_prop_pure,
        }

        if splade_mat is not None:
            sq = splade_enc.encode_text([q])[0]
            ssims = np.matmul(splade_mat, sq)
            mapping["SPLADE Sparse Expansion (Trained)"] = [records[i] for i in np.argsort(-ssims)[:10]]

        if cb_vecs is not None:
            cbsims = colbert_enc.score_query(q, cb_vecs, cb_masks)
            mapping["ColBERT Late-Interaction (MaxSim)"] = [records[i] for i in np.argsort(-cbsims)[:10]]

        if include_diagnostics:
            bm25_top10_ids = {d["record_id"] for d in res_bm25}
            pure_top10_ids = {d["record_id"] for d in res_cd_pure}
            mm_top10_ids = {d["record_id"] for d in res_cd_mm}
            diag_pure_jacc.append(len(bm25_top10_ids & pure_top10_ids) / max(1, len(bm25_top10_ids | pure_top10_ids)))
            diag_mm_jacc.append(len(bm25_top10_ids & mm_top10_ids) / max(1, len(bm25_top10_ids | mm_top10_ids)))

            # Full-corpus dense-sparse Spearman rank correlation
            all_bm25 = c_bm25.bm25.get_scores(c_bm25.tokenize(q))
            all_pure = np.matmul(pure_doc_vecs, cq)
            all_mm = np.matmul(mm_doc_vecs, cq)
            rho_p = spearmanr(all_bm25, all_pure).statistic
            rho_m = spearmanr(all_bm25, all_mm).statistic
            if np.isfinite(rho_p):
                diag_pure_rho.append(float(rho_p))
            if np.isfinite(rho_m):
                diag_mm_rho.append(float(rho_m))

            # Visual separation margin against same-specialty hard negative images
            if qtype == "tri_modal":
                target_img = [rid for rid in rel_ids if rid.endswith("_image")]
                if target_img:
                    t_pos = rec_id_to_pos[target_img[0]]
                    t_cat = q_obj["category"]
                    hard_neg_pos = [
                        idx for idx, rec in enumerate(records)
                        if rec["modality"] == "diagnostic_image" and rec["category"] == t_cat and idx != t_pos
                    ]
                    if hard_neg_pos:
                        diag_pure_margin.append(float(np.dot(pure_doc_vecs[t_pos], cq) - np.mean([np.dot(pure_doc_vecs[h], cq) for h in hard_neg_pos])))
                        diag_mm_margin.append(float(np.dot(mm_doc_vecs[t_pos], cq) - np.mean([np.dot(mm_doc_vecs[h], cq) for h in hard_neg_pos])))
                diag_pure_img_hit3.append(1.0 if any(d["record_id"] in rel_ids and d["modality"] == "diagnostic_image" for d in res_prop_pure[:3]) else 0.0)
                diag_mm_img_hit3.append(1.0 if any(d["record_id"] in rel_ids and d["modality"] == "diagnostic_image" for d in res_prop_mm[:3]) else 0.0)

        for mname, docs in mapping.items():
            rids = [d["record_id"] for d in docs]
            met = compute_ranking_metrics(rids, rel_ids, docs)
            per_method_metrics[mname].append(met)
            per_method_by_type[mname].setdefault(qtype, []).append(met)

            if mname == "Proposed Full Pipeline (Pure-Pixel + Rerank)":
                if met["MAP"] < 0.70 and len(failure_cases) < 5:
                    failure_cases.append({
                        "query_id": q_obj["query_id"],
                        "query": q,
                        "query_type": qtype,
                        "expected_ids": rel_ids,
                        "top3_retrieved": [
                            {
                                "record_id": d["record_id"],
                                "modality": d["modality"],
                                "condition": d.get("condition"),
                                "noise_tier": d.get("noise_tier"),
                                "confidence_score": d.get("confidence_score"),
                                "clinical_score": d.get("clinical_score"),
                            }
                            for d in docs[:3]
                        ],
                        "MAP": round(met["MAP"], 4),
                    })
                elif met["MAP"] == 1.0 and qtype == "tri_modal" and len(success_cases) < 3:
                    success_cases.append({
                        "query_id": q_obj["query_id"],
                        "query": q,
                        "expected_ids": rel_ids,
                        "top3_retrieved": [
                            {
                                "record_id": d["record_id"],
                                "modality": d["modality"],
                                "condition": d.get("condition"),
                                "clinical_score": d.get("clinical_score"),
                                "hybrid_score": d.get("hybrid_score"),
                            }
                            for d in docs[:3]
                        ],
                    })

    out = {
        "per_query_metrics": per_method_metrics,
        "by_query_type": per_method_by_type,
        "success_cases": success_cases,
        "failure_cases": failure_cases,
    }
    if include_diagnostics:
        out["pure_vs_mm_diagnostics"] = {
            "dense_sparse_top10_jaccard_pure": round(float(np.mean(diag_pure_jacc)), 4),
            "dense_sparse_top10_jaccard_mm": round(float(np.mean(diag_mm_jacc)), 4),
            "dense_sparse_spearman_rho_pure": round(float(np.mean(diag_pure_rho)), 4),
            "dense_sparse_spearman_rho_mm": round(float(np.mean(diag_mm_rho)), 4),
            "visual_hard_neg_margin_pure": round(float(np.mean(diag_pure_margin)), 4),
            "visual_hard_neg_margin_mm": round(float(np.mean(diag_mm_margin)), 4),
            "tri_modal_image_hit_at3_pure": round(float(np.mean(diag_pure_img_hit3)), 4),
            "tri_modal_image_hit_at3_mm": round(float(np.mean(diag_mm_img_hit3)), 4),
        }
    return out


def evaluate_cross_modal_pure_pixels(
    test_records: List[Dict[str, Any]],
    contrastive_enc: CrossModalContrastiveEncoder,
    heuristic_enc: MultimodalBiomedCLIPEncoder,
    splade_enc: SPLADESparseExpansionEncoder = None,
    colbert_enc: ColBERTLateInteractionEncoder = None,
) -> Dict[str, Any]:
    """
    Strict Text->Image (T->I) and Image->Text (I->T) retrieval on 48 unseen test patients
    using ONLY pure-pixel features (zero caption/text hints on diagnostic images).
    """
    by_pid: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in test_records:
        by_pid.setdefault(r["patient_id"], {})[r["modality"]] = r

    img_recs = [mods["diagnostic_image"] for mods in by_pid.values() if "diagnostic_image" in mods]
    img_paths = [r["file_path"] for r in img_recs]

    txt_corpus = []
    for r in img_recs:
        pid = r["patient_id"]
        mods = by_pid[pid]
        combined = " ".join([
            str(mods.get("diagnostic_image", {}).get("clinical_impression", "")),
            str(mods.get("handwritten_prescription", {}).get("clinical_summary", "")),
            str(mods.get("scanned_lab_report", {}).get("clinical_summary", "")),
        ])
        txt_corpus.append(combined)

    def _dir_metrics(sim_mat):
        r1, r3, r5, mrr = [], [], [], []
        for i in range(sim_mat.shape[0]):
            order = np.argsort(-sim_mat[i])
            rank = int(np.where(order == i)[0][0]) + 1
            r1.append(1.0 if rank <= 1 else 0.0)
            r3.append(1.0 if rank <= 3 else 0.0)
            r5.append(1.0 if rank <= 5 else 0.0)
            mrr.append(1.0 / rank)
        return {
            "R@1": round(float(np.mean(r1)), 4),
            "R@3": round(float(np.mean(r3)), 4),
            "R@5": round(float(np.mean(r5)), 4),
            "MRR": round(float(np.mean(mrr)), 4),
        }

    results = {}
    for label, enc in [
        ("Heuristic Random Visual Proj", heuristic_enc),
        ("SPLADE Sparse Expansion", splade_enc),
        ("Trained InfoNCE Aligner", contrastive_enc),
    ]:
        if enc is None:
            continue
        if isinstance(enc, CrossModalContrastiveEncoder):
            v_vecs = enc.encode_image(img_paths, alpha_vis=1.0)
            t_vecs = enc.encode_text(txt_corpus)
        elif isinstance(enc, SPLADESparseExpansionEncoder):
            v_vecs = enc.encode_image(img_paths)
            t_vecs = enc.encode_text(txt_corpus)
        else:
            v_vecs = enc.encode_image(img_paths, caption_hint=[None] * len(img_paths))
            t_vecs = enc.encode_text(txt_corpus)

        sim_t2i = np.matmul(t_vecs, v_vecs.T)
        results[label] = {
            "Text_to_Image": _dir_metrics(sim_t2i),
            "Image_to_Text": _dir_metrics(sim_t2i.T),
        }

    if colbert_enc is not None:
        img_only_recs = [{"modality": "diagnostic_image", "file_path": p} for p in img_paths]
        txt_only_recs = [{"modality": "handwritten_prescription"} for _ in txt_corpus]
        v_cb, v_mk = colbert_enc.encode_corpus(img_only_recs, [""] * len(img_paths))
        t_cb, t_mk = colbert_enc.encode_corpus(txt_only_recs, txt_corpus)
        # sim_t2i[q, d]: query q in t_cb attends to doc d in v_cb
        sim_cb_t2i = np.zeros((len(txt_corpus), len(img_paths)), dtype=np.float32)
        for qi, qtxt in enumerate(txt_corpus):
            sim_cb_t2i[qi] = colbert_enc.score_query(qtxt, v_cb, v_mk)
        # sim_i2t[i, j]: image i patches attend to text j tokens
        sim_cb_i2t = np.zeros((len(img_paths), len(txt_corpus)), dtype=np.float32)
        for ii in range(len(img_paths)):
            q_emb = v_cb[ii, :16]
            s = np.einsum("kd,mld->mkl", q_emb, t_cb)
            s = np.where(t_mk[:, None, :] > 0, s, -1e4)
            sim_cb_i2t[ii] = s.max(axis=-1).mean(axis=-1)
        results["ColBERT Late-Interaction (16 Patches)"] = {
            "Text_to_Image": _dir_metrics(sim_cb_t2i),
            "Image_to_Text": _dir_metrics(sim_cb_i2t),
        }

    return results


def profile_detailed_latency(
    test_records: List[Dict[str, Any]],
    test_queries: List[Dict[str, Any]],
    contrastive_enc: CrossModalContrastiveEncoder,
    repeats: int = 50,
    alpha: float = 0.35,
    rrf_k: int = 40,
    rerank_weights: Dict[str, float] = None,
) -> Dict[str, Any]:
    """Measures offline ingestion and online CPU search latency (20 queries x 50 reps = 1,000 runs)."""
    rx_ext = HandwrittenPrescriptionExtractor(use_trocr=False)
    lab_ext = ScannedLabReportExtractor(use_tesseract=False)
    img_proc = MedicalImageProcessor()

    ing_stats = {}
    for mod, ext_fn in [
        ("handwritten_prescription", lambda p: rx_ext.extract_text(p)),
        ("scanned_lab_report", lambda p: lab_ext.extract_text(p)),
        ("diagnostic_image", lambda p: (img_proc.process(p), MedicalImageProcessor.extract_rich_visual_features(p))),
    ]:
        sample_recs = [r for r in test_records if r["modality"] == mod][:12]
        times = []
        for r in sample_recs:
            t0 = time.perf_counter()
            ext_fn(r["file_path"])
            times.append((time.perf_counter() - t0) * 1000.0)
        ing_stats[mod] = {
            "mean_ms": round(float(np.mean(times)), 3),
            "median_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
        }

    faiss_mgr, bm25_idx, _, _ = _build_split_indexes(test_records, contrastive_enc, pure_pixel_images=True)
    hybrid = HybridRetriever(faiss_mgr, bm25_idx, default_alpha=alpha, rrf_k=rrf_k)
    reranker = ClinicalRelevanceReranker(weights=rerank_weights)

    for _ in range(5):
        qv = contrastive_enc.encode_text([test_queries[0]["query"]])[0]
        cands = hybrid.search(test_queries[0]["query"], qv, top_k=24)
        reranker.rerank(test_queries[0]["query"], cands, top_k=10)

    enc_t, ret_t, rrk_t, tot_t = [], [], [], []
    for q_obj in test_queries[:20]:
        q = q_obj["query"]
        for _ in range(repeats):
            t0 = time.perf_counter()
            qv = contrastive_enc.encode_text([q])[0]
            t1 = time.perf_counter()
            cands = hybrid.search(q, qv, top_k=24, fusion_method="rrf")
            t2 = time.perf_counter()
            reranker.rerank(q, cands, top_k=10)
            t3 = time.perf_counter()
            enc_t.append((t1 - t0) * 1000.0)
            ret_t.append((t2 - t1) * 1000.0)
            rrk_t.append((t3 - t2) * 1000.0)
            tot_t.append((t3 - t0) * 1000.0)

    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(a)), 3),
            "median_ms": round(float(np.median(a)), 3),
            "std_ms": round(float(np.std(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
        }

    return {
        "timed_query_executions": len(tot_t),
        "offline_ingestion_per_doc": ing_stats,
        "online_query_encode": _stats(enc_t),
        "online_dual_retrieval_rrf": _stats(ret_t),
        "online_clinical_rerank": _stats(rrk_t),
        "online_total_query_to_results": _stats(tot_t),
    }


def run_full_scientific_evaluation(
    seeds: Tuple[int, ...] = (42, 101, 202, 303, 404),
    epochs: int = 160,
    out_file: Path = DOCS_DIR / "scientific_benchmark_results.json",
) -> Dict[str, Any]:
    specs = get_system_specs()
    print("Hardware:", specs)

    primary_manifest = generate_expanded_benchmark_cohort(seed=seeds[0])
    train_recs = [r for r in primary_manifest["records"] if r["split"] == "train"]
    val_recs = [r for r in primary_manifest["records"] if r["split"] == "val"]
    test_recs = [r for r in primary_manifest["records"] if r["split"] == "test"]
    val_queries = primary_manifest["val_queries"]
    test_queries = primary_manifest["test_queries"]

    t_train0 = time.perf_counter()
    c_enc_primary = CrossModalContrastiveEncoder(embedding_dim=512, seed=seeds[0])
    train_summary = c_enc_primary.fit(train_recs, epochs=epochs)
    train_ms = round((time.perf_counter() - t_train0) * 1000.0, 1)

    spl_primary = SPLADESparseExpansionEncoder(vocab_dim=768, seed=seeds[0])
    spl_primary.fit(train_recs, epochs=110)

    cb_primary = ColBERTLateInteractionEncoder(token_dim=128, max_tokens=20, seed=seeds[0])
    cb_primary.fit(train_recs, epochs=80)

    h_enc = MultimodalBiomedCLIPEncoder(embedding_dim=512, use_hf=False)

    # Validation sweep for alpha & rrf_k (on val split only)
    val_sweep = []
    for alpha in (0.35, 0.45, 0.55, 0.65):
        for rrf_k in (20, 40, 60):
            v_res = evaluate_split(val_recs, val_queries, train_recs, c_enc_primary, h_enc, alpha=alpha, rrf_k=rrf_k)
            prop_m = v_res["per_query_metrics"]["Proposed Full Pipeline (Pure-Pixel + Rerank)"]
            val_sweep.append({
                "alpha": alpha,
                "rrf_k": rrf_k,
                "val_MAP": round(float(np.mean([x["MAP"] for x in prop_m])), 4),
                "val_NDCG@5": round(float(np.mean([x["NDCG@5"] for x in prop_m])), 4),
                "val_Div@3": round(float(np.mean([x["Modality_Diversity@3"] for x in prop_m])), 4),
            })

    best_hp = max(val_sweep, key=lambda x: (x["val_MAP"], x["val_NDCG@5"]))
    best_alpha = float(best_hp["alpha"])
    best_rrf_k = int(best_hp["rrf_k"])

    # Validation sweep for clinical re-ranking weights
    weight_candidates = {
        "Default Config (0.40/0.25/0.15/0.10/0.10)": {"dense_similarity": 0.40, "clinical_concept_match": 0.25, "modality_diversity": 0.15, "temporal_recency": 0.10, "confidence_score": 0.10},
        "Val-Tuned Balanced (0.60/0.08/0.22/0.05/0.05)": {"dense_similarity": 0.60, "clinical_concept_match": 0.08, "modality_diversity": 0.22, "temporal_recency": 0.05, "confidence_score": 0.05},
        "Similarity-Heavy (0.72/0.05/0.15/0.04/0.04)": {"dense_similarity": 0.72, "clinical_concept_match": 0.05, "modality_diversity": 0.15, "temporal_recency": 0.04, "confidence_score": 0.04},
    }
    val_weight_sweep = []
    for wname, wts in weight_candidates.items():
        vw = evaluate_split(val_recs, val_queries, train_recs, c_enc_primary, h_enc, alpha=best_alpha, rrf_k=best_rrf_k, rerank_weights=wts)
        pm = vw["per_query_metrics"]["Proposed Full Pipeline (Pure-Pixel + Rerank)"]
        val_weight_sweep.append({
            "preset": wname,
            "weights": wts,
            "val_MAP": round(float(np.mean([x["MAP"] for x in pm])), 4),
            "val_NDCG@5": round(float(np.mean([x["NDCG@5"] for x in pm])), 4),
            "val_Div@3": round(float(np.mean([x["Modality_Diversity@3"] for x in pm])), 4),
        })
    best_w_entry = max(val_weight_sweep, key=lambda x: (x["val_MAP"] + 0.25 * x["val_Div@3"], x["val_NDCG@5"]))
    best_weights = best_w_entry["weights"]

    # Component ablation on primary test split
    ablation_configs = {
        "Selected Full Rerank": best_weights,
        "No Diversity (w_div=0.00)": {**best_weights, "dense_similarity": best_weights["dense_similarity"] + best_weights["modality_diversity"], "modality_diversity": 0.0},
        "No Confidence (w_conf=0.00)": {**best_weights, "dense_similarity": best_weights["dense_similarity"] + best_weights["confidence_score"], "confidence_score": 0.0},
        "No Concept Cluster (w_conc=0.00)": {**best_weights, "dense_similarity": best_weights["dense_similarity"] + best_weights["clinical_concept_match"], "clinical_concept_match": 0.0},
    }
    component_ablations = {}
    for cname, wts in ablation_configs.items():
        r_ab = evaluate_split(test_recs, test_queries, train_recs, c_enc_primary, h_enc, alpha=best_alpha, rrf_k=best_rrf_k, rerank_weights=wts)
        pm = r_ab["per_query_metrics"]["Proposed Full Pipeline (Pure-Pixel + Rerank)"]
        component_ablations[cname] = {
            k: round(float(np.mean([x[k] for x in pm])), 4)
            for k in ("P@1", "P@3", "R@3", "R@5", "MRR", "MAP", "NDCG@5", "Modality_Diversity@3")
        }

    # Multi-seed held-out Test Evaluation (5 seeds x 144 queries = 720 runs)
    seed_aggregates: Dict[str, List[Dict[str, float]]] = {}
    all_query_maps: Dict[str, List[float]] = {}
    all_query_ndcgs: Dict[str, List[float]] = {}
    all_query_divs: Dict[str, List[float]] = {}
    cross_modal_seeds: Dict[str, List[Dict[str, Any]]] = {}
    diag_seeds: List[Dict[str, float]] = []
    query_type_breakdown_primary = None
    primary_cases = None

    for s in seeds:
        print(f"--- Evaluating seed {s} ---", flush=True)
        manifest = primary_manifest if s == seeds[0] else generate_expanded_benchmark_cohort(seed=s)
        tr = [r for r in manifest["records"] if r["split"] == "train"]
        te = [r for r in manifest["records"] if r["split"] == "test"]
        tq = manifest["test_queries"]

        if s == seeds[0]:
            c_enc, spl_enc, cb_enc = c_enc_primary, spl_primary, cb_primary
        else:
            c_enc = CrossModalContrastiveEncoder(embedding_dim=512, seed=s)
            c_enc.fit(tr, epochs=epochs)
            spl_enc = SPLADESparseExpansionEncoder(vocab_dim=768, seed=s)
            spl_enc.fit(tr, epochs=110)
            cb_enc = ColBERTLateInteractionEncoder(token_dim=128, max_tokens=20, seed=s)
            cb_enc.fit(tr, epochs=80)

        ev = evaluate_split(
            te, tq, tr, c_enc, h_enc,
            splade_enc=spl_enc, colbert_enc=cb_enc,
            alpha=best_alpha, rrf_k=best_rrf_k, rerank_weights=best_weights,
            include_diagnostics=True,
        )
        diag_seeds.append(ev["pure_vs_mm_diagnostics"])
        cm = evaluate_cross_modal_pure_pixels(te, c_enc, h_enc, splade_enc=spl_enc, colbert_enc=cb_enc)
        for cm_name, cm_vals in cm.items():
            cross_modal_seeds.setdefault(cm_name, []).append(cm_vals)

        if s == seeds[0]:
            primary_cases = {
                "success_cases": ev["success_cases"],
                "failure_cases": ev["failure_cases"],
            }
            qtb = {}
            for qtype, mlist in ev["by_query_type"]["Proposed Full Pipeline (Pure-Pixel + Rerank)"].items():
                qtb[qtype] = {
                    k: round(float(np.mean([x[k] for x in mlist])), 4)
                    for k in ("P@1", "P@3", "R@3", "R@5", "MAP", "NDCG@5", "Modality_Diversity@3")
                }
            query_type_breakdown_primary = qtb

        for mname, qlist in ev["per_query_metrics"].items():
            seed_mean = {k: float(np.mean([x[k] for x in qlist])) for k in qlist[0].keys()}
            seed_aggregates.setdefault(mname, []).append(seed_mean)
            all_query_maps.setdefault(mname, []).extend([x["MAP"] for x in qlist])
            all_query_ndcgs.setdefault(mname, []).extend([x["NDCG@5"] for x in qlist])
            all_query_divs.setdefault(mname, []).extend([x["Modality_Diversity@3"] for x in qlist])

    metric_keys = ("P@1", "P@3", "R@3", "R@5", "MRR", "MAP", "NDCG@5", "Modality_Diversity@3")
    summary_table = {}
    prop_maps = all_query_maps["Proposed Full Pipeline (Pure-Pixel + Rerank)"]
    prop_divs = all_query_divs["Proposed Full Pipeline (Pure-Pixel + Rerank)"]

    for mname, slist in seed_aggregates.items():
        row = {}
        for k in metric_keys:
            vals = [s[k] for s in slist]
            row[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        row["MAP_95CI"] = bootstrap_ci(all_query_maps[mname])
        row["NDCG5_95CI"] = bootstrap_ci(all_query_ndcgs[mname])
        row["Div3_95CI"] = bootstrap_ci(all_query_divs[mname])
        if mname != "Proposed Full Pipeline (Pure-Pixel + Rerank)":
            try:
                _, p_map = wilcoxon(prop_maps, all_query_maps[mname], zero_method="wilcox")
            except ValueError:
                p_map = 1.0
            try:
                _, p_div = wilcoxon(prop_divs, all_query_divs[mname], zero_method="wilcox")
            except ValueError:
                p_div = 1.0
            row["wilcoxon_p_vs_proposed_MAP"] = float(f"{p_map:.2e}")
            row["wilcoxon_p_vs_proposed_Div3"] = float(f"{p_div:.2e}")
        summary_table[mname] = row

    cross_modal_summary = {}
    for cm_name, cm_list in cross_modal_seeds.items():
        cross_modal_summary[cm_name] = {}
        for direction in ("Text_to_Image", "Image_to_Text"):
            cross_modal_summary[cm_name][direction] = {
                k: {
                    "mean": round(float(np.mean([c[direction][k] for c in cm_list])), 4),
                    "std": round(float(np.std([c[direction][k] for c in cm_list])), 4),
                }
                for k in ("R@1", "R@3", "R@5", "MRR")
            }

    diag_summary = {
        k: {
            "mean": round(float(np.mean([d[k] for d in diag_seeds])), 4),
            "std": round(float(np.std([d[k] for d in diag_seeds])), 4),
        }
        for k in diag_seeds[0].keys()
    }

    generate_expanded_benchmark_cohort(seed=seeds[0])
    latency_profile = profile_detailed_latency(
        test_recs,
        test_queries,
        c_enc_primary,
        repeats=50,
        alpha=best_alpha,
        rrf_k=best_rrf_k,
        rerank_weights=best_weights,
    )

    final_report = {
        "hardware_environment": specs,
        "dataset_summary": {
            "total_patients": primary_manifest["total_patients"],
            "total_records": primary_manifest["total_records"],
            "specialties": primary_manifest["specialties"],
            "phenotypes": primary_manifest["phenotypes"],
            "splits": primary_manifest["splits"],
            "val_queries": len(val_queries),
            "test_queries_per_seed": len(test_queries),
            "total_test_query_evaluations": len(test_queries) * len(seeds),
            "seeds": list(seeds),
        },
        "contrastive_training_primary": {**train_summary, "train_wall_ms": train_ms},
        "validation_selected_config": {
            "alpha": best_alpha,
            "rrf_k": best_rrf_k,
            "weights_preset": best_w_entry["preset"],
            "weights": best_weights,
        },
        "validation_hyperparameter_sweep": val_sweep,
        "validation_weight_sweep": val_weight_sweep,
        "main_test_results_5_seeds": summary_table,
        "pure_vs_multimodal_diagnostics_5_seeds": diag_summary,
        "cross_modal_pure_pixel_retrieval_5_seeds": cross_modal_summary,
        "reranker_component_ablation": component_ablations,
        "query_type_breakdown_seed42": query_type_breakdown_primary,
        "latency_profile_50_reps": latency_profile,
        "qualitative_cases_seed42": primary_cases,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    print("Saved scientific benchmark results to:", out_file)
    return final_report


def main():
    parser = argparse.ArgumentParser(description="Run reproducible 5-seed scientific benchmark suite.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404], help="Random seeds.")
    parser.add_argument("--epochs", type=int, default=160, help="Training epochs for InfoNCE aligner.")
    parser.add_argument("--output", type=Path, default=DOCS_DIR / "scientific_benchmark_results.json", help="Output JSON path.")
    args = parser.parse_args()

    rep = run_full_scientific_evaluation(seeds=tuple(args.seeds), epochs=args.epochs, out_file=args.output)
    print("\n=== MAIN TEST RESULTS (5 SEEDS x 144 QUERIES = 720 RUNS) ===")
    for k, v in rep["main_test_results_5_seeds"].items():
        print(
            f"{k:46s} | P@1={v['P@1']['mean']:.4f} | P@3={v['P@3']['mean']:.4f} | "
            f"R@5={v['R@5']['mean']:.4f} | MAP={v['MAP']['mean']:.4f}±{v['MAP']['std']:.4f} | "
            f"Div@3={v['Modality_Diversity@3']['mean']:.4f}"
        )
    print("\n=== PURE-PIXEL VS MULTIMODAL DIAGNOSTICS ===")
    print(json.dumps(rep["pure_vs_multimodal_diagnostics_5_seeds"], indent=2))
    print("\n=== PURE-PIXEL CROSS-MODAL (48 UNSEEN TEST IMAGES, ZERO CAPTION) ===")
    print(json.dumps(rep["cross_modal_pure_pixel_retrieval_5_seeds"], indent=2))


if __name__ == "__main__":
    main()
