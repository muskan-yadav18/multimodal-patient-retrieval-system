"""
Comprehensive Scientific Benchmark & Statistical Validation Suite.

Runs rigorous multi-seed evaluation on the patient-disjoint 180-record cohort:
  - Validation sweep (18 val queries on 36 val records)
  - 5-seed Test evaluation (60 held-out test queries on 72 test records)
  - Six retrieval configurations: Prior Heuristic Baseline, TF-IDF Baseline,
    BM25 Sparse Baseline, Trained Contrastive Dense-Only (Pure-Pixel & Multimodal),
    Hybrid Fusion (Calibrated RRF + Convex), and Proposed Clinical Re-Ranked Pipeline
  - Strict Cross-Modal Retrieval Evaluation (Text->Image & Image->Text with ZERO caption leakage)
  - Confidence-Aware & Modality-Diversity Ablations + Query-Type Breakdown
  - Detailed CPU Latency Profiling (50 repetitions/query: mean, median, std, p95, p99)
  - Paired Wilcoxon signed-rank tests and 95% bootstrap confidence intervals
"""

import ctypes
import json
import os
import time
import winreg
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.build_index import format_record_for_indexing
from src.config import DOCS_DIR
from src.datasets.expanded_cohort_generator import generate_expanded_benchmark_cohort
from src.embeddings.biomed_clip_encoder import MultimodalBiomedCLIPEncoder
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
            # Heuristic baseline
            if pure_pixel_images:
                i_vecs = dense_encoder.encode_image(img_paths, caption_hint=[None] * len(img_paths))
            else:
                hints = [records[i].get("clinical_impression", "") for i in img_indices]
                i_vecs = dense_encoder.encode_image(img_paths, caption_hint=hints)
        for pos, idx in enumerate(img_indices):
            vecs[idx] = i_vecs[pos]

    faiss_mgr.add_records(vecs, records)
    bm25_idx.add_records(texts, records)
    return faiss_mgr, bm25_idx, texts


def evaluate_split(
    records: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    train_records: List[Dict[str, Any]],
    contrastive_enc: CrossModalContrastiveEncoder,
    heuristic_enc: MultimodalBiomedCLIPEncoder,
    alpha: float = 0.65,
    rrf_k: int = 60,
    rerank_weights: Dict[str, float] = None,
) -> Dict[str, Any]:
    # Fit TF-IDF strictly on training texts
    train_texts = [format_record_for_indexing(r) for r in train_records]
    tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=1500)
    tfidf_vec.fit(train_texts)

    # Indexes:
    # 1. Heuristic baseline (pure pixel images)
    h_faiss, h_bm25, split_texts = _build_split_indexes(records, heuristic_enc, pure_pixel_images=True)
    # 2. Trained Contrastive (pure pixel images - zero text hints)
    c_pure_faiss, c_bm25, _ = _build_split_indexes(records, contrastive_enc, pure_pixel_images=True)
    # 3. Trained Contrastive (multimodal image + impression blend alpha_vis=0.60)
    c_mm_faiss, _, _ = _build_split_indexes(records, contrastive_enc, pure_pixel_images=False)

    doc_tfidf_mat = tfidf_vec.transform(split_texts)

    hybrid_pure = HybridRetriever(c_pure_faiss, c_bm25, default_alpha=alpha, rrf_k=rrf_k)
    hybrid_mm = HybridRetriever(c_mm_faiss, c_bm25, default_alpha=alpha, rrf_k=rrf_k)
    reranker = ClinicalRelevanceReranker(weights=rerank_weights)

    methods = [
        "Heuristic Dense Baseline (No Training)",
        "TF-IDF Baseline",
        "Sparse Only (BM25)",
        "Contrastive Dense (Pure-Pixel Images)",
        "Contrastive Dense (Multimodal Img+Text)",
        "Hybrid Fusion (Dense Pure-Pixel + BM25)",
        "Proposed Full Pipeline (Pure-Pixel + Rerank)",
        "Proposed Full Pipeline (Multimodal + Rerank)",
    ]

    per_method_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
    per_method_by_type: Dict[str, Dict[str, List[Dict[str, float]]]] = {m: {} for m in methods}
    failure_cases: List[Dict[str, Any]] = []
    success_cases: List[Dict[str, Any]] = []

    for q_obj in queries:
        q = q_obj["query"]
        rel_ids = q_obj["relevant_ids"]
        qtype = q_obj.get("query_type", "general")

        # 1. Heuristic Dense
        hq = heuristic_enc.encode_text(q)[0]
        res_h = [meta for _, meta in h_faiss.search(hq, top_k=10)]

        # 2. TF-IDF
        qt = tfidf_vec.transform([q])
        sims = cosine_similarity(qt, doc_tfidf_mat).flatten()
        top_t_idx = np.argsort(-sims)[:10]
        res_tfidf = [records[i] for i in top_t_idx]

        # 3. Sparse BM25
        res_bm25 = [meta for _, meta in c_bm25.search(q, top_k=10)]

        # 4 & 5. Contrastive Dense Pure-Pixel and Multimodal
        cq = contrastive_enc.encode_text([q])[0]
        res_cd_pure = [meta for _, meta in c_pure_faiss.search(cq, top_k=10)]
        res_cd_mm = [meta for _, meta in c_mm_faiss.search(cq, top_k=10)]

        # 6. Hybrid Fusion (Pure-Pixel + BM25)
        cand_pure = hybrid_pure.search(q, cq, top_k=24, fusion_method="rrf")
        res_hyb_pure = cand_pure[:10]

        # 7. Proposed Reranked (Pure-Pixel)
        res_prop_pure = reranker.rerank(q, cand_pure, top_k=10)

        # 8. Proposed Reranked (Multimodal)
        cand_mm = hybrid_mm.search(q, cq, top_k=24, fusion_method="rrf")
        res_prop_mm = reranker.rerank(q, cand_mm, top_k=10)

        mapping = {
            "Heuristic Dense Baseline (No Training)": res_h,
            "TF-IDF Baseline": res_tfidf,
            "Sparse Only (BM25)": res_bm25,
            "Contrastive Dense (Pure-Pixel Images)": res_cd_pure,
            "Contrastive Dense (Multimodal Img+Text)": res_cd_mm,
            "Hybrid Fusion (Dense Pure-Pixel + BM25)": res_hyb_pure,
            "Proposed Full Pipeline (Pure-Pixel + Rerank)": res_prop_pure,
            "Proposed Full Pipeline (Multimodal + Rerank)": res_prop_mm,
        }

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

    return {
        "per_query_metrics": per_method_metrics,
        "by_query_type": per_method_by_type,
        "success_cases": success_cases,
        "failure_cases": failure_cases,
    }


def evaluate_cross_modal_pure_pixels(
    test_records: List[Dict[str, Any]],
    contrastive_enc: CrossModalContrastiveEncoder,
    heuristic_enc: MultimodalBiomedCLIPEncoder,
) -> Dict[str, Any]:
    """
    Strict Text->Image (T->I) and Image->Text (I->T) retrieval on unseen test patients
    using ONLY 288-d pure pixel features (zero caption/text hints on images).
    """
    by_pid: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in test_records:
        by_pid.setdefault(r["patient_id"], {})[r["modality"]] = r

    img_recs = [mods["diagnostic_image"] for mods in by_pid.values() if "diagnostic_image" in mods]
    img_paths = [r["file_path"] for r in img_recs]
    img_ids = [r["record_id"] for r in img_recs]

    # Paired patient clinical text summary (diagnosis + lab + Rx summary) for each test patient
    txt_corpus = []
    txt_pids = []
    for r in img_recs:
        pid = r["patient_id"]
        mods = by_pid[pid]
        combined = " ".join([
            str(mods.get("diagnostic_image", {}).get("clinical_impression", "")),
            str(mods.get("handwritten_prescription", {}).get("clinical_summary", "")),
            str(mods.get("scanned_lab_report", {}).get("clinical_summary", "")),
        ])
        txt_corpus.append(combined)
        txt_pids.append(pid)

    results = {}
    for label, enc in [("Heuristic Baseline (Random Visual Proj)", heuristic_enc), ("Trained Contrastive Aligner (InfoNCE)", contrastive_enc)]:
        if isinstance(enc, CrossModalContrastiveEncoder):
            v_vecs = enc.encode_image(img_paths, alpha_vis=1.0)
            t_vecs = enc.encode_text(txt_corpus)
        else:
            v_vecs = enc.encode_image(img_paths, caption_hint=[None] * len(img_paths))
            t_vecs = enc.encode_text(txt_corpus)

        sim_t2i = np.matmul(t_vecs, v_vecs.T)  # [24, 24]
        sim_i2t = sim_t2i.T

        def _dir_metrics(sim_mat):
            r1, r3, r5, mrr, map_list = [], [], [], [], []
            for i in range(sim_mat.shape[0]):
                order = np.argsort(-sim_mat[i])
                rank = int(np.where(order == i)[0][0]) + 1
                r1.append(1.0 if rank <= 1 else 0.0)
                r3.append(1.0 if rank <= 3 else 0.0)
                r5.append(1.0 if rank <= 5 else 0.0)
                mrr.append(1.0 / rank)
                map_list.append(1.0 / rank)
            return {
                "R@1": round(float(np.mean(r1)), 4),
                "R@3": round(float(np.mean(r3)), 4),
                "R@5": round(float(np.mean(r5)), 4),
                "MRR": round(float(np.mean(mrr)), 4),
            }

        results[label] = {
            "Text_to_Image": _dir_metrics(sim_t2i),
            "Image_to_Text": _dir_metrics(sim_i2t),
        }
    return results


def profile_detailed_latency(
    test_records: List[Dict[str, Any]],
    test_queries: List[Dict[str, Any]],
    contrastive_enc: CrossModalContrastiveEncoder,
    repeats: int = 50,
    alpha: float = 0.45,
    rrf_k: int = 40,
    rerank_weights: Dict[str, float] = None,
) -> Dict[str, Any]:
    """
    Measures offline ingestion/training and online query latency (50 repetitions per query)
    with mean, median, std, p95, and p99 breakdowns on CPU.
    """
    # 1. Offline ingestion latency per modality (sample 12 records per modality)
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

    # 2. Online search latency breakdown over 20 test queries x 50 repetitions = 1,000 timed runs
    faiss_mgr, bm25_idx, _ = _build_split_indexes(test_records, contrastive_enc, pure_pixel_images=True)
    hybrid = HybridRetriever(faiss_mgr, bm25_idx, default_alpha=alpha, rrf_k=rrf_k)
    reranker = ClinicalRelevanceReranker(weights=rerank_weights)

    # Warmup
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


def run_full_scientific_evaluation(seeds: Tuple[int, ...] = (42, 101, 202, 303, 404)) -> Dict[str, Any]:
    specs = get_system_specs()
    print("Hardware:", specs)

    # Generate primary cohort (seed=42) and run validation hyperparameter sweep
    primary_manifest = generate_expanded_benchmark_cohort(seed=seeds[0])
    train_recs = [r for r in primary_manifest["records"] if r["split"] == "train"]
    val_recs = [r for r in primary_manifest["records"] if r["split"] == "val"]
    test_recs = [r for r in primary_manifest["records"] if r["split"] == "test"]
    val_queries = primary_manifest["val_queries"]
    test_queries = primary_manifest["test_queries"]

    t_train0 = time.perf_counter()
    c_enc_primary = CrossModalContrastiveEncoder(embedding_dim=512, seed=seeds[0])
    train_summary = c_enc_primary.fit(train_recs, epochs=160)
    train_ms = round((time.perf_counter() - t_train0) * 1000.0, 1)
    h_enc = MultimodalBiomedCLIPEncoder(embedding_dim=512, use_hf=False)

    # Validation sweep for alpha & rrf_k (on val split only!)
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

    # Validation sweep for clinical re-ranking weights (on val split only!)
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

    # Re-ranking component ablation on primary test split around selected weights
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

    # Multi-seed held-out Test Evaluation (5 seeds x 60 queries = 300 query-evaluations)
    seed_aggregates: Dict[str, List[Dict[str, float]]] = {}
    all_query_maps: Dict[str, List[float]] = {}
    all_query_ndcgs: Dict[str, List[float]] = {}
    all_query_divs: Dict[str, List[float]] = {}
    cross_modal_seeds: Dict[str, List[Dict[str, Any]]] = {}
    query_type_breakdown_primary = None
    primary_cases = None

    for s in seeds:
        manifest = primary_manifest if s == seeds[0] else generate_expanded_benchmark_cohort(seed=s)
        tr = [r for r in manifest["records"] if r["split"] == "train"]
        te = [r for r in manifest["records"] if r["split"] == "test"]
        tq = manifest["test_queries"]

        c_enc = c_enc_primary if s == seeds[0] else CrossModalContrastiveEncoder(embedding_dim=512, seed=s)
        if s != seeds[0]:
            c_enc.fit(tr, epochs=160)

        ev = evaluate_split(te, tq, tr, c_enc, h_enc, alpha=best_alpha, rrf_k=best_rrf_k, rerank_weights=best_weights)
        cm = evaluate_cross_modal_pure_pixels(te, c_enc, h_enc)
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

    # Aggregate mean +/- std across seeds + 95% bootstrap CI on 300 query runs + Wilcoxon p-values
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

    # Restore primary seed=42 manifest on disk so cohort files match reported cases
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
            "total_patients": 60,
            "total_records": 180,
            "specialties": 6,
            "phenotypes": 24,
            "splits": {"train": 72, "val": 36, "test": 72},
            "val_queries": len(val_queries),
            "test_queries_per_seed": len(test_queries),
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
        "cross_modal_pure_pixel_retrieval_5_seeds": cross_modal_summary,
        "reranker_component_ablation": component_ablations,
        "query_type_breakdown_seed42": query_type_breakdown_primary,
        "latency_profile_50_reps": latency_profile,
        "qualitative_cases_seed42": primary_cases,
    }

    out_file = DOCS_DIR / "scientific_benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    print("Saved scientific benchmark results to:", out_file)
    return final_report


if __name__ == "__main__":
    rep = run_full_scientific_evaluation()
    print("\n=== MAIN TEST RESULTS (5 SEEDS x 60 QUERIES = 300 RUNS) ===")
    for k, v in rep["main_test_results_5_seeds"].items():
        print(
            f"{k:46s} | P@1={v['P@1']['mean']:.4f} | P@3={v['P@3']['mean']:.4f} | "
            f"R@5={v['R@5']['mean']:.4f} | MAP={v['MAP']['mean']:.4f}±{v['MAP']['std']:.4f} | "
            f"Div@3={v['Modality_Diversity@3']['mean']:.4f}"
        )
    print("\n=== PURE-PIXEL CROSS-MODAL (24 UNSEEN TEST IMAGES, ZERO CAPTION) ===")
    print(json.dumps(rep["cross_modal_pure_pixel_retrieval_5_seeds"], indent=2))
    print("\n=== LATENCY (ms, 50 reps x 20 queries) ===")
    print(json.dumps(rep["latency_profile_50_reps"], indent=2))
