"""
Evaluation and Benchmarking Module.
Computes Precision@k, Recall@k, MRR, MAP, NDCG@5, Modality Diversity, and Latency
across 4 ablation configurations:
1. Dense Retrieval Only (BiomedCLIP)
2. Sparse Retrieval Only (BM25)
3. Hybrid Fusion (Dense + BM25)
4. Proposed Complete Pipeline (Hybrid + Clinical-Relevance Re-ranking)
"""

import sys
import time
import json
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.unified_search_engine import UnifiedMultimodalSearchEngine

# Ground Truth Benchmark Queries with Relevant Record IDs
BENCHMARK_GROUND_TRUTH = [
    {
        "query": "kidney function creatinine BUN eGFR and renal ultrasound reports",
        "category": "nephrology",
        "relevant_ids": ["PID-NEPH-101_prescription", "PID-NEPH-101_lab_report", "PID-NEPH-101_ultrasound"],
    },
    {
        "query": "pulmonary lower lobe pneumonia infiltrate and azithromycin prescription",
        "category": "pulmonology",
        "relevant_ids": ["PID-PULM-102_prescription", "PID-PULM-102_lab_report", "PID-PULM-102_chest_xray"],
    },
    {
        "query": "cardiomegaly heart failure chest x-ray atorvastatin and cholesterol lab results",
        "category": "cardiology",
        "relevant_ids": ["PID-CARD-103_prescription", "PID-CARD-103_lab_report", "PID-CARD-103_chest_xray"],
    },
    {
        "query": "type 2 diabetes fasting blood sugar HbA1c and metformin prescription",
        "category": "endocrinology",
        "relevant_ids": ["PID-ENDO-104_prescription", "PID-ENDO-104_lab_report", "PID-ENDO-104_ultrasound"],
    },
    {
        "query": "furosemide dosage stage 4 chronic kidney disease",
        "category": "nephrology",
        "relevant_ids": ["PID-NEPH-101_prescription", "PID-NEPH-101_lab_report"],
    },
    {
        "query": "right lower lobe consolidation air bronchograms and leukocytosis",
        "category": "pulmonology",
        "relevant_ids": ["PID-PULM-102_chest_xray", "PID-PULM-102_lab_report"],
    },
    {
        "query": "elevated LDL triglycerides and lisinopril antihypertensive regimen",
        "category": "cardiology",
        "relevant_ids": ["PID-CARD-103_lab_report", "PID-CARD-103_prescription"],
    },
    {
        "query": "hepatic steatosis fatty liver ultrasound in diabetic patient",
        "category": "endocrinology",
        "relevant_ids": ["PID-ENDO-104_ultrasound", "PID-ENDO-104_lab_report"],
    },
]


def calculate_metrics_for_ranking(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k_values=(1, 3, 5),
) -> Dict[str, float]:
    """Computes Precision@k, Recall@k, RR (Reciprocal Rank), AP (Average Precision), and NDCG@5."""
    rel_set = set(relevant_ids)
    metrics: Dict[str, float] = {}

    for k in k_values:
        sub_list = retrieved_ids[:k]
        hits = sum(1 for doc_id in sub_list if doc_id in rel_set)
        metrics[f"P@{k}"] = hits / k if k > 0 else 0.0
        metrics[f"R@{k}"] = hits / len(rel_set) if rel_set else 0.0

    rr = 0.0
    for rank, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in rel_set:
            rr = 1.0 / rank
            break
    metrics["RR"] = rr

    ap = 0.0
    hits = 0
    for rank, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in rel_set:
            hits += 1
            ap += hits / rank
    metrics["AP"] = ap / len(rel_set) if rel_set else 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:5], 1):
        rel = 1.0 if doc_id in rel_set else 0.0
        dcg += (2.0 ** rel - 1.0) / np.log2(rank + 1.0)

    idcg = sum((2.0 ** 1.0 - 1.0) / np.log2(r + 1.0) for r in range(1, min(len(rel_set), 5) + 1))
    metrics["NDCG@5"] = (dcg / idcg) if idcg > 0 else 0.0

    return metrics


def _execute_mode(search_engine: UnifiedMultimodalSearchEngine, mode_name: str, query: str) -> List[Dict[str, Any]]:
    """Executes one retrieval mode without redundant query encoding."""
    if mode_name == "Dense Only (BiomedCLIP)":
        q_vec = search_engine.encoder.encode_text(query)[0]
        raw = search_engine.faiss_manager.search(q_vec, top_k=10)
        return [meta for _, meta in raw]
    elif mode_name == "Sparse Only (BM25)":
        raw = search_engine.bm25_index.search(query, top_k=10)
        return [meta for _, meta in raw]
    elif mode_name == "Hybrid Fusion (Dense + BM25)":
        res = search_engine.search(query, top_k=10, use_clinical_rerank=False)
        return res["results"]
    else:
        res = search_engine.search(query, top_k=10, use_clinical_rerank=True)
        return res["results"]


def run_ablation_benchmarks(repeats: int = 3):
    """Runs automated benchmarks evaluating all pipeline stages with accurate latency timing."""
    search_engine = UnifiedMultimodalSearchEngine()

    modes = [
        {"name": "Dense Only (BiomedCLIP)"},
        {"name": "Sparse Only (BM25)"},
        {"name": "Hybrid Fusion (Dense + BM25)"},
        {"name": "Proposed Pipeline (Hybrid + Clinical Re-ranking)"},
    ]

    # Warmup pass so cold cache/JIT doesn't skew latency
    _execute_mode(search_engine, "Proposed Pipeline (Hybrid + Clinical Re-ranking)", BENCHMARK_GROUND_TRUTH[0]["query"])

    all_mode_results = {}

    print("=" * 80)
    print(f"RUNNING MULTIMODAL RETRIEVAL BENCHMARKS ACROSS {len(BENCHMARK_GROUND_TRUTH)} CLINICAL QUERIES")
    print("=" * 80)

    for mode in modes:
        mode_name = mode["name"]
        print(f"\nEvaluating Configuration: [{mode_name}]")
        mode_metrics = []
        latencies = []
        modality_diversity_scores = []

        for item in BENCHMARK_GROUND_TRUTH:
            q = item["query"]
            rel_ids = item["relevant_ids"]

            run_times = []
            retrieved_docs = []
            for _ in range(max(1, repeats)):
                t0 = time.perf_counter()
                retrieved_docs = _execute_mode(search_engine, mode_name, q)
                run_times.append((time.perf_counter() - t0) * 1000.0)
            latencies.append(float(np.mean(run_times)))

            retrieved_ids = [doc.get("record_id", "") for doc in retrieved_docs]
            m = calculate_metrics_for_ranking(retrieved_ids, rel_ids)
            mode_metrics.append(m)

            top3_modalities = set(doc.get("modality", "") for doc in retrieved_docs[:3])
            distinct_all = len(set(doc.get("modality", "") for doc in retrieved_docs))
            denom = min(3, distinct_all) if distinct_all > 0 else 1
            diversity = (len(top3_modalities) / denom) if retrieved_docs else 0.0
            modality_diversity_scores.append(diversity)

        agg = {
            "P@1": float(np.mean([m["P@1"] for m in mode_metrics])),
            "P@3": float(np.mean([m["P@3"] for m in mode_metrics])),
            "P@5": float(np.mean([m["P@5"] for m in mode_metrics])),
            "R@3": float(np.mean([m["R@3"] for m in mode_metrics])),
            "R@5": float(np.mean([m["R@5"] for m in mode_metrics])),
            "MRR": float(np.mean([m["RR"] for m in mode_metrics])),
            "MAP": float(np.mean([m["AP"] for m in mode_metrics])),
            "NDCG@5": float(np.mean([m["NDCG@5"] for m in mode_metrics])),
            "Modality_Diversity@3": float(np.mean(modality_diversity_scores)),
            "Avg_Latency_ms": float(np.mean(latencies)),
        }

        all_mode_results[mode_name] = agg

        print(f"   Precision@1: {agg['P@1']:.4f} | Precision@3: {agg['P@3']:.4f} | Precision@5: {agg['P@5']:.4f}")
        print(f"   Recall@3:    {agg['R@3']:.4f} | Recall@5:    {agg['R@5']:.4f}")
        print(f"   MRR:         {agg['MRR']:.4f} | MAP:          {agg['MAP']:.4f} | NDCG@5: {agg['NDCG@5']:.4f}")
        print(f"   Modality Div: {agg['Modality_Diversity@3']:.4f} | Latency: {agg['Avg_Latency_ms']:.2f} ms")

    out_path = PROJECT_ROOT / "docs" / "benchmark_evaluation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_mode_results, f, indent=2)

    print("\n" + "=" * 80)
    print(f"Benchmark evaluation results saved to: {out_path}")
    print("=" * 80)
    return all_mode_results


if __name__ == "__main__":
    run_ablation_benchmarks()
