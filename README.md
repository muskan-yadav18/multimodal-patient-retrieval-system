# Multimodal Intelligent Patient Record Retrieval System

An open-source, CPU-runnable Python research prototype and interactive Streamlit application for retrieving patient evidence across three distinct document types: **handwritten prescriptions**, **scanned laboratory reports**, and **diagnostic images** (radiographs, CT/MRI, musculoskeletal X-rays, and B-Mode ultrasounds).

> **Research Prototype Disclaimer:** All synthetic patient cohorts (`12`-record Streamlit demo and `576`-record evaluation benchmark) are computer-generated simulations created for academic retrieval benchmarking. This software is not validated or cleared for hospital clinical decision-making.

---

## Key Architecture (`src/`)

1. **Modality-Specific Ingestion (`src/ingestion/`):**
   - `ocr_handwritten.py`: Grayscale normalization, Otsu thresholding + horizontal ink-projection line segmentation, optional cached TrOCR/Tesseract decoding, pharmaceutical lexicon matching, and calibrated confidence scoring.
   - `ocr_scanned_reports.py`: Regular-expression panel parser across `20` clinical analytes with reference-range `HIGH` / `LOW` / `NORMAL` flagging.
   - `medical_image_processor.py`: Pure-NumPy `4x4` tiled bilinear CLAHE contrast enhancement (`224x224`) and deterministic `288-d` pure-pixel descriptor extraction (`8x8` mean/std grids, `4x4x4` gradient orientations, multi-scale intensity histograms, and `16` anatomical morphology descriptors) with zero caption leakage.
2. **Contrastive Alignment & Contemporary Baselines (`src/embeddings/`):**
   - `contrastive_aligner.py`: Train-only `CrossModalContrastiveEncoder` fitting word+char TF-IDF (`1280-d`) and `StandardScaler` (`288-d`) strictly on the training split, aligning image and text vectors into a unit-norm `512-d` space via joint symmetric InfoNCE loss (`tau = 0.08`).
   - `contemporary_baselines.py`: Train-only implementations of `SPLADESparseExpansionEncoder` (learned log-saturation sparse term expansion), `ColBERTLateInteractionEncoder` (`4x4 = 16` spatial image patches + token MaxSim), and `MMRRerankerBaseline` (standard cosine Maximal Marginal Relevance).
   - `biomed_clip_encoder.py`: Offline-safe baseline encoder (`use_hf=False`) used for interactive walkthrough defaults and unaligned comparison.
3. **Hybrid Retrieval & Modality-Aware Re-Ranking (`src/indexing/`, `src/retrieval/`):**
   - `faiss_index.py` & `keyword_index.py`: Exact inner-product dense store (`IndexFlatIP`) paired with compound-tokenizing `BM25Okapi`.
   - `hybrid_search.py`: Normalized Reciprocal Rank Fusion (`rrf_k = 40`) convexly blended with dense-sparse similarity (`alpha = 0.35`).
   - `clinical_reranker.py`: Greedy iterative re-ranker optimizing static utility (similarity, word-boundary concept clusters across `12` specialties, temporal recency, OCR confidence) plus piecewise progressive modality diversity `D(d | S_{t-1})`.

---

## Reproducibility Guide

### 1. Environment Setup (Windows / Python 3.11–3.14, CPU)

```bat
pip install -r requirements.txt
```

### 2. Run Automated Unit Tests

```bat
python -m unittest discover -s tests -v
```

### 3. Generate the Reproducible 576-Record Synthetic Benchmark Cohort (`seed = 42`)

```bat
python -m src.datasets.expanded_cohort_generator --seed 42
```

This creates `data/benchmark_cohort/expanded_cohort_manifest.json` (`192` patients, `576` records, `12` specialties, `48` phenotypes: `96 Train / 48 Val / 48 Test` patients, `72` validation queries, `144` held-out test queries).

### 4. Run the Full 5-Seed Scientific Benchmark (`720` Query Runs + Latency + Diagnostics)

```bat
python -m src.evaluation.scientific_benchmark --seeds 42 101 202 303 404 --epochs 160
```

Outputs full statistical results, bootstrap 95% confidence intervals, paired Wilcoxon p-values, pure-pixel cross-modal metrics, pure-pixel vs. multimodal redundancy diagnostics, ablations, and `1,000`-run CPU latency breakdowns to `docs/scientific_benchmark_results.json`.

### 5. Launch the Interactive Streamlit Dashboard

```bat
streamlit run app.py
```
