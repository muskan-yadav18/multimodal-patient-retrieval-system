"""
Streamlit Web Interface for Multimodal Intelligent Patient Record Retrieval System.
Course: DSN5098 Master Thesis (Phase I & Phase 2)
Integrated M.Tech - School of Computing Science and Engineering
"""

import json
import sys
import uuid
from datetime import date
from pathlib import Path

# Ensure project root and src are in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
for p in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
import streamlit as st
from PIL import Image

from src.build_index import build_multimodal_indices
from src.config import (
    DEVICE,
    DOCS_DIR,
    EMBEDDING_DIM,
    FAISS_INDEX_FILE,
    MODALITIES,
    SYNTHETIC_DATA_DIR,
)
from src.evaluation.benchmark import BENCHMARK_GROUND_TRUTH, run_ablation_benchmarks
from src.retrieval.unified_search_engine import UnifiedMultimodalSearchEngine

MODALITY_LABELS = {
    "all": "All Modalities (Unified Triad)",
    "handwritten_prescription": "Handwritten Prescriptions",
    "scanned_lab_report": "Scanned Lab Reports",
    "diagnostic_image": "Diagnostic Images (X-Ray / US)",
}

MODALITY_BADGES = {
    "handwritten_prescription": "📝 Handwritten Prescription",
    "scanned_lab_report": "🧪 Scanned Lab Report",
    "diagnostic_image": "🩻 Diagnostic Image",
}

PRESET_QUERIES = [
    "kidney function related reports creatinine and renal ultrasound",
    "pulmonary lower lobe pneumonia infiltrate and azithromycin prescription",
    "cardiomegaly heart failure chest x-ray atorvastatin and cholesterol lab results",
    "type 2 diabetes fasting blood sugar HbA1c and metformin prescription",
    "hepatic steatosis fatty liver ultrasound in diabetic patient",
]


def _get_engine() -> UnifiedMultimodalSearchEngine:
    """Initializes and caches the UnifiedMultimodalSearchEngine in session state."""
    if "search_engine" not in st.session_state:
        st.session_state.search_engine = UnifiedMultimodalSearchEngine()
    return st.session_state.search_engine


def _render_result_card(rank: int, doc: dict):
    """Renders a single retrieved clinical record across any modality."""
    mod = doc.get("modality", "unknown")
    badge = MODALITY_BADGES.get(mod, mod)
    pid = doc.get("patient_id", "N/A")
    pname = doc.get("patient_name", "Unknown")
    rec_id = doc.get("record_id", "record")
    cat = str(doc.get("category", "general")).title()
    rec_date = doc.get("record_date", "N/A")

    clinical_score = doc.get("clinical_score")
    hybrid_score = doc.get("hybrid_score")
    dense_score = doc.get("dense_score", 0.0)
    sparse_score = doc.get("sparse_score", 0.0)

    header = f"**Rank {rank}** | {badge} | `{rec_id}` — **{pname}** (`{pid}`) | {cat} | {rec_date}"
    with st.container(border=True):
        st.markdown(header)

        mcols = st.columns(4)
        if clinical_score is not None:
            mcols[0].metric("Clinical Score", f"{clinical_score:.4f}")
        else:
            mcols[0].metric("Hybrid Score", f"{hybrid_score or 0.0:.4f}")
        mcols[1].metric("Hybrid RRF", f"{hybrid_score or 0.0:.4f}")
        mcols[2].metric("Dense Cosine", f"{dense_score:.4f}")
        mcols[3].metric("Sparse BM25", f"{sparse_score:.4f}")

        left_col, right_col = st.columns([1, 2])
        fpath = doc.get("file_path", "")
        with left_col:
            if fpath and Path(fpath).exists() and Path(fpath).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
                try:
                    img = Image.open(fpath)
                    st.image(img, caption=Path(fpath).name, width="stretch")
                except Exception as exc:
                    st.warning(f"Could not preview image: {exc}")
            elif fpath and Path(fpath).exists():
                st.info(f"Document file: `{Path(fpath).name}`")
            else:
                st.warning("Preview file not found on disk.")

        with right_col:
            st.markdown(f"**Clinical Summary:** {doc.get('clinical_summary', 'N/A')}")

            if mod == "handwritten_prescription":
                meds = doc.get("detected_medications") or []
                dosages = doc.get("detected_dosages") or []
                st.markdown(f"**Detected Medications:** {', '.join(meds) if meds else 'None parsed'}")
                st.markdown(f"**Dosages / Regimen:** {', '.join(dosages) if dosages else 'None parsed'}")
                st.caption(f"OCR Engine: `{doc.get('ocr_engine', 'n/a')}` | Confidence: `{doc.get('confidence_score', 0.0):.2f}`")

            elif mod == "scanned_lab_report":
                tests = doc.get("structured_tests") or {}
                flags = doc.get("abnormal_flags") or []
                if flags:
                    st.error(f"Abnormal Analytes Flagged: {', '.join(f.upper() for f in flags)}")
                if tests:
                    rows = [
                        {
                            "Analyte": k.replace("_", " ").title(),
                            "Value": v.get("value"),
                            "Unit": v.get("unit"),
                            "Reference": v.get("reference_range"),
                            "Status": v.get("status"),
                        }
                        for k, v in tests.items()
                    ]
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                if doc.get("ocr_warning"):
                    st.warning(doc["ocr_warning"])

            elif mod == "diagnostic_image":
                st.markdown(f"**Radiology Impression:** {doc.get('clinical_impression', 'N/A')}")
                st.caption(
                    f"Quality Score: `{doc.get('quality_score', 0.0):.4f}` | "
                    f"Contrast StdDev: `{doc.get('contrast_stddev', 'n/a')}` | "
                    f"Edge Energy: `{doc.get('edge_energy', 'n/a')}`"
                )

            breakdown = doc.get("clinical_breakdown")
            if breakdown:
                with st.expander("Clinical Re-Ranking Score Breakdown"):
                    st.json(breakdown)

            full_txt = doc.get("extracted_text") or doc.get("full_text") or ""
            if full_txt:
                with st.expander("View Full Extracted Clinical Text"):
                    st.text(full_txt)


def main():
    st.set_page_config(
        page_title="Multimodal Patient Retrieval System",
        page_icon="🏥",
        layout="wide",
    )

    st.title("🏥 Multimodal Intelligent Patient Record Retrieval System")
    st.caption(
        "Unified cross-modal clinical search across Handwritten Prescriptions, Scanned Lab Reports, "
        "and Diagnostic Images (BiomedCLIP + FAISS + BM25 + RRF + Clinical Re-Ranker)"
    )

    engine = _get_engine()

    # Sidebar controls
    with st.sidebar:
        st.header("System Status & Controls")
        if engine.is_loaded:
            st.success(f"Indices Active: {engine.faiss_manager.count()} Records")
        else:
            st.warning("Indices not built yet.")

        st.write(f"**Compute Device:** `{DEVICE}`")
        st.write(f"**Embedding Dimension:** `{EMBEDDING_DIM}-d (L2-norm)`")
        st.write(f"**Index Path:** `{FAISS_INDEX_FILE.name}`")

        st.divider()
        st.subheader("Retrieval Filters")
        selected_modality = st.selectbox(
            "Modality Filter",
            options=list(MODALITY_LABELS.keys()),
            format_func=lambda k: MODALITY_LABELS[k],
        )
        top_k = st.slider("Top-K Results", min_value=1, max_value=12, value=5)
        use_rerank = st.checkbox("Enable Clinical Relevance Re-Ranking", value=True)

        st.divider()
        col_a, col_b = st.columns(2)
        if col_a.button("Reload Index", width="stretch"):
            ok = engine.reload_indices()
            if ok:
                st.success("Reloaded!")
            else:
                st.error("Load failed.")
        if col_b.button("Rebuild Index", width="stretch"):
            with st.spinner("Rebuilding multimodal FAISS & BM25 indices..."):
                build_multimodal_indices()
                engine.reload_indices()
            st.success("Rebuilt!")
            st.rerun()

    if not engine.is_loaded:
        st.warning("No built index detected on disk. Click **Rebuild Index** in the sidebar to initialize the dataset and indices.")
        st.stop()

    tab_search, tab_cohort, tab_upload, tab_bench = st.tabs(
        [
            "🔍 Unified Clinical Search",
            "👥 Patient Cohort Explorer",
            "📤 Upload & Live Index",
            "📊 Benchmarks & Ablations",
        ]
    )

    # ---- TAB 1: SEARCH ----
    with tab_search:
        st.markdown("#### Quick Clinical Preset Queries")
        preset_cols = st.columns(len(PRESET_QUERIES))
        if "active_query" not in st.session_state:
            st.session_state.active_query = PRESET_QUERIES[0]

        for idx, pq in enumerate(PRESET_QUERIES):
            short_label = pq.split()[:4]
            if preset_cols[idx].button(" ".join(short_label) + "...", key=f"preset_{idx}", width="stretch"):
                st.session_state.active_query = pq

        query_input = st.text_input(
            "Enter natural-language physician query (symptoms, lab analytes, drugs, imaging findings, or patient ID):",
            key="active_query",
        )

        if query_input and query_input.strip():
            try:
                response = engine.search(
                    query_text=query_input,
                    modality_filter=selected_modality,
                    top_k=top_k,
                    use_clinical_rerank=use_rerank,
                )
            except Exception as exc:
                st.error(f"Search execution failed: {exc}")
                response = {"results": [], "latency": {}, "total_results": 0}

            lat = response.get("latency", {})
            lcols = st.columns(5)
            lcols[0].metric("Returned Records", response.get("total_results", 0))
            lcols[1].metric("Total Latency", f"{lat.get('total_ms', 0.0):.2f} ms")
            lcols[2].metric("Encode Time", f"{lat.get('encode_ms', 0.0):.2f} ms")
            lcols[3].metric("Hybrid Fusion", f"{lat.get('retrieval_ms', 0.0):.2f} ms")
            lcols[4].metric("Clinical Re-Rank", f"{lat.get('rerank_ms', 0.0):.2f} ms")

            results = response.get("results", [])
            if results:
                for idx, doc in enumerate(results, 1):
                    _render_result_card(idx, doc)
            else:
                st.info("No matching clinical records found for the current query and filter.")

    # ---- TAB 2: COHORT EXPLORER ----
    with tab_cohort:
        st.subheader("Indexed Multimodal Patient Records")
        records = engine.faiss_manager.metadata
        patients = {}
        for rec in records:
            pid = rec.get("patient_id", "PID-UNKNOWN")
            patients.setdefault(pid, []).append(rec)

        for pid, precs in patients.items():
            pname = precs[0].get("patient_name", "Unknown")
            cat = str(precs[0].get("category", "general")).title()
            with st.expander(f"**{pname}** (`{pid}`) — {cat} ({len(precs)} modalities)", expanded=False):
                cols = st.columns(max(1, min(3, len(precs))))
                for idx, rec in enumerate(precs):
                    with cols[idx % len(cols)]:
                        st.markdown(f"**{MODALITY_BADGES.get(rec.get('modality', ''), rec.get('modality', ''))}**")
                        st.caption(f"ID: `{rec.get('record_id')}` | Date: {rec.get('record_date')}")
                        fpath = rec.get("file_path", "")
                        if fpath and Path(fpath).exists() and Path(fpath).suffix.lower() in {".png", ".jpg", ".jpeg"}:
                            st.image(Image.open(fpath), width="stretch")
                        st.write(rec.get("clinical_summary", ""))

    # ---- TAB 3: UPLOAD & LIVE INDEX ----
    with tab_upload:
        st.subheader("Ingest & Index New Patient Record in Real Time")
        with st.form("upload_record_form"):
            u_col1, u_col2 = st.columns(2)
            up_pid = u_col1.text_input("Patient ID", value="PID-NEW-201")
            up_name = u_col2.text_input("Patient Name", value="Aarav Mehta")
            up_cat = u_col1.selectbox("Clinical Specialty", ["nephrology", "pulmonology", "cardiology", "endocrinology", "general"])
            up_mod = u_col2.selectbox("Modality", MODALITIES, format_func=lambda m: MODALITY_LABELS.get(m, m))
            up_date = u_col1.date_input("Record Date", value=date.today())
            up_summary = u_col2.text_input("Clinical Summary", value="Follow-up clinical evaluation record.")
            uploaded_file = st.file_uploader("Upload Record Image or PDF", type=["png", "jpg", "jpeg", "pdf"])
            optional_notes = st.text_area(
                "Clinical Transcript / Impression Notes (recommended when Tesseract/TrOCR is unavailable locally):",
                placeholder="Example: Serum Creatinine: 2.1 mg/dL, Furosemide 40mg OD...",
            )
            submit_btn = st.form_submit_button("Process & Index Record")

        if submit_btn:
            if uploaded_file is None:
                st.error("Please select an image or PDF file to upload.")
            else:
                upload_dir = SYNTHETIC_DATA_DIR / "uploads"
                upload_dir.mkdir(parents=True, exist_ok=True)
                unique_id = f"{up_pid}_{up_mod}_{uuid.uuid4().hex[:6]}"
                ext = Path(uploaded_file.name).suffix.lower() or ".png"
                saved_path = upload_dir / f"{unique_id}{ext}"
                saved_path.write_bytes(uploaded_file.getbuffer())

                if optional_notes.strip():
                    sidecar_path = upload_dir / f"{unique_id}.txt"
                    sidecar_path.write_text(optional_notes.strip(), encoding="utf-8")

                raw_rec = {
                    "record_id": unique_id,
                    "patient_id": up_pid.strip() or "PID-NEW",
                    "patient_name": up_name.strip() or "New Patient",
                    "category": up_cat,
                    "modality": up_mod,
                    "record_date": up_date.isoformat(),
                    "file_path": str(saved_path),
                    "clinical_summary": up_summary.strip(),
                }
                with st.spinner("Running ingestion pipeline, BiomedCLIP encoding, and updating FAISS + BM25..."):
                    indexed_rec = engine.index_new_record(raw_rec, persist=True)
                st.success(f"Record `{unique_id}` indexed successfully! Total indexed records: {engine.faiss_manager.count()}")
                st.json({k: v for k, v in indexed_rec.items() if k != "full_text"})

    # ---- TAB 4: BENCHMARKS & ABLATIONS ----
    with tab_bench:
        st.subheader("1. Expanded 576-Record Scientific Benchmark (5 Seeds, Symmetric InfoNCE)")
        sci_file = DOCS_DIR / "scientific_benchmark_results.json"
        if sci_file.exists():
            with open(sci_file, "r", encoding="utf-8") as f:
                sci_data = json.load(f)
            main_res = sci_data.get("main_test_results_5_seeds", {})
            if main_res:
                sci_rows = []
                for cfg, metrics in main_res.items():
                    sci_rows.append({
                        "Configuration": cfg,
                        "P@1": metrics["P@1"]["mean"],
                        "P@3": metrics["P@3"]["mean"],
                        "R@5": metrics["R@5"]["mean"],
                        "MRR": metrics["MRR"]["mean"],
                        "MAP (Mean)": metrics["MAP"]["mean"],
                        "MAP (Std)": metrics["MAP"]["std"],
                        "NDCG@5": metrics["NDCG@5"]["mean"],
                        "Modality Div@3": metrics["Modality_Diversity@3"]["mean"],
                    })
                st.dataframe(pd.DataFrame(sci_rows), width="stretch", hide_index=True)

            cm_res = sci_data.get("cross_modal_pure_pixel_retrieval_5_seeds", {})
            if cm_res:
                st.markdown("**Zero-Caption Pure-Pixel Multimodal Alignment (48 Unseen Test Patients × 5 Seeds)**")
                cm_rows = []
                for enc_name, dirs in cm_res.items():
                    for d_name, vals in dirs.items():
                        cm_rows.append({
                            "Encoder": enc_name,
                            "Direction": d_name.replace("_", " "),
                            "R@1": vals["R@1"]["mean"],
                            "R@3": vals["R@3"]["mean"],
                            "R@5": vals["R@5"]["mean"],
                            "MRR": vals["MRR"]["mean"],
                        })
                st.dataframe(pd.DataFrame(cm_rows), width="stretch", hide_index=True)

        st.divider()
        st.subheader("2. Interactive Prototype Live Ablation Benchmark (12-Record Walkthrough)")
        bench_file = DOCS_DIR / "benchmark_evaluation_results.json"

        if st.button("Run Live Ablation Benchmark Suite"):
            with st.spinner("Evaluating Dense, Sparse, Hybrid, and Clinical Re-Ranked pipelines..."):
                results_dict = run_ablation_benchmarks()
            st.success("Benchmark completed and persisted!")
        elif bench_file.exists():
            with open(bench_file, "r", encoding="utf-8") as f:
                results_dict = json.load(f)
        else:
            results_dict = None

        if results_dict:
            df = pd.DataFrame.from_dict(results_dict, orient="index")
            st.dataframe(df.style.format("{:.4f}"), width="stretch")

            chart_cols = st.columns(2)
            with chart_cols[0]:
                st.markdown("**Retrieval Effectiveness (P@3, R@3, MAP, NDCG@5, Modality Diversity)**")
                metric_cols = [c for c in ["P@3", "R@3", "MAP", "NDCG@5", "Modality_Diversity@3"] if c in df.columns]
                st.bar_chart(df[metric_cols])
            with chart_cols[1]:
                st.markdown("**Average Query Latency (ms)**")
                if "Avg_Latency_ms" in df.columns:
                    st.bar_chart(df[["Avg_Latency_ms"]])
        else:
            st.info("No saved benchmark results found. Click **Run Live Ablation Benchmark Suite** above.")

        with st.expander("View Ground-Truth Clinical Benchmark Queries"):
            st.dataframe(pd.DataFrame(BENCHMARK_GROUND_TRUTH), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
