"""
Streamlit Web Interface for Multimodal Intelligent Patient Record Retrieval System.
Course: DSN5098 Master Thesis (Phase I & Phase 2)
Integrated M.Tech - School of Computing Science and Engineering
"""

import os
import sys
import time
import json
from pathlib import Path
from PIL import Image
import streamlit as st
import pandas as pd
import numpy as np

# Ensure project root in path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FAISS_INDEX_FILE, METADATA_STORE_FILE, BM25_STORE_FILE, SYNTHETIC_DATA_DIR, DOCS_DIR, THESIS_DIR
from src.retrieval.unified_search_engine import UnifiedMultimodalSearchEngine
from src.datasets.dataset_loader import MultimodalDatasetLoader
from src.evaluation.benchmark import BENCHMARK_GROUND_TRUTH

st.set_page_config(
    page_title="Multimodal Patient Record Retrieval | M.Tech Thesis",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1a365d;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4a5568;
        margin-bottom: 1.2rem;
    }
    .metric-badge {
        background-color: #ebf8ff;
        border: 1px solid #bee3f8;
        border-radius: 8px;
        padding: 8px 12px;
        display: inline-block;
        margin-right: 8px;
        font-weight: 600;
        color: #2b6cb0;
    }
    .rx-card {
        border-left: 5px solid #3182ce;
        background-color: #f7fafc;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 14px;
    }
    .lab-card {
        border-left: 5px solid #38a169;
        background-color: #f0fff4;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 14px;
    }
    .img-card {
        border-left: 5px solid #805ad5;
        background-color: #faf5ff;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 14px;
    }
    .badge-rx {
        background-color: #bee3f8;
        color: #2b6cb0;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.82rem;
        font-weight: bold;
    }
    .badge-lab {
        background-color: #c6f6d5;
        color: #22543d;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.82rem;
        font-weight: bold;
    }
    .badge-img {
        background-color: #e9d8fd;
        color: #553c9a;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.82rem;
        font-weight: bold;
    }
    .tag-abnormal {
        background-color: #fed7d7;
        color: #9b2c2c;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_search_engine():
    """Initializes and caches the search engine instance."""
    return UnifiedMultimodalSearchEngine()

engine = get_search_engine()

# Sidebar: Course & Project Details
with st.sidebar:
    st.image("https://img.icons8.com/color/96/medical-history.png", width=64)
    st.markdown("### Master Thesis Project")
    st.markdown("**Student:** Muskan Yadav")
    st.markdown("**Reg. No:** `22MIP10093`")
    st.markdown("**Supervisor:** Dr. Venkat Prasad Padhy")
    st.markdown("**Reviewer 1:** Dr. P. Saravana Kumar")
    st.markdown("**Reviewer 2:** Dr. Jitendra Pratap Singh Mathur")
    st.markdown("---")
    st.markdown("**Course Code:** DSN5098 (Credits: 40, Type PJ)")
    st.markdown("**Institution:** VIT Bhopal University")
    st.markdown("**School:** School of Computing Science & Engineering")
    st.markdown("**Domain:** Multimodal IR & Healthcare AI")
    st.markdown("---")

    st.markdown("#### System Diagnostics")
    doc_count = engine.faiss_manager.count() if engine.is_loaded else 0
    st.markdown(f"- **FAISS Index Status:** {'🟢 Active' if engine.is_loaded else '🔴 Unloaded'}")
    st.markdown(f"- **Indexed Records:** `{doc_count}`")
    st.markdown(f"- **Vector Space:** `512-dim L2 Hypersphere`")
    st.markdown(f"- **Dual Encoder:** `BiomedCLIP / PubMedBERT`")
    st.markdown(f"- **Supported Modalities:**")
    st.markdown("  * 📝 Handwritten Prescriptions")
    st.markdown("  * 📄 Scanned Lab Reports")
    st.markdown("  * 🩻 Diagnostic Radiographs & Scans")

    st.markdown("---")
    st.markdown("#### Assessment Alignment")
    st.markdown("✓ **CO1:** Societal & Healthcare Problem")
    st.markdown("✓ **CO2:** Technical ML Pipeline Design")
    st.markdown("✓ **CO3:** Prototype Validation & Metrics")
    st.markdown("✓ **CO4:** Professional Ethics & De-ID")
    st.markdown("✓ **CO5:** Research Paper Publication")

# Main Header
st.markdown('<div class="main-title">A Multimodal Intelligent Retrieval System for Unified Patient Medical Records</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Unified Natural-Language Search Across Handwritten Prescriptions, Scanned Lab Reports, and Diagnostic Images</div>', unsafe_allow_html=True)

# Tabs
tab_search, tab_upload, tab_benchmarks, tab_thesis = st.tabs([
    "🔍 Unified Clinical Search",
    "📤 Upload & Index Patient Record",
    "📊 Benchmarking & Ablation Studies",
    "🎓 Thesis Dossier & Academic Rubrics"
])

# ==========================================
# TAB 1: UNIFIED CLINICAL SEARCH
# ==========================================
with tab_search:
    st.markdown("#### Natural Language Cross-Modal Clinical Query")

    # Sample query selector pills
    sample_queries = [
        "Select a clinical query preset...",
        "kidney function related reports creatinine and renal ultrasound",
        "pulmonary lower lobe pneumonia infiltrate and azithromycin prescription",
        "cardiomegaly heart failure chest x-ray atorvastatin and cholesterol lab results",
        "type 2 diabetes fasting blood sugar HbA1c and metformin prescription",
        "furosemide dosage stage 4 chronic kidney disease",
        "right lower lobe consolidation air bronchograms and leukocytosis"
    ]

    selected_sample = st.selectbox("Quick Clinical Query Presets:", sample_queries)

    default_query = selected_sample if selected_sample != "Select a clinical query preset..." else "kidney function related reports creatinine and renal ultrasound"

    col_q1, col_q2, col_q3 = st.columns([5, 2, 1.5])
    with col_q1:
        query_input = st.text_input("Enter clinical query in plain English:", value=default_query)
    with col_q2:
        modality_filter = st.selectbox(
            "Filter Modality:",
            ["all", "handwritten_prescription", "scanned_lab_report", "diagnostic_image"],
            format_func=lambda x: {
                "all": "All Modalities (Unified)",
                "handwritten_prescription": "Prescriptions Only",
                "scanned_lab_report": "Lab Reports Only",
                "diagnostic_image": "Diagnostic Images Only"
            }[x]
        )
    with col_q3:
        use_reranker = st.checkbox("Clinical Re-ranking", value=True, help="Applies medical concept alignment, diversity bonus, and recency weighting.")

    col_btn, col_info = st.columns([1.5, 6])
    with col_btn:
        search_clicked = st.button("🔎 Execute Search", type="primary", use_container_width=True)

    if search_clicked or query_input:
        with st.spinner("Processing cross-modal query..."):
            res = engine.search(
                query_text=query_input,
                modality_filter=modality_filter,
                top_k=6,
                use_clinical_rerank=use_reranker
            )

        latency = res["latency"]
        st.markdown(
            f'<span class="metric-badge">⏱ Total Latency: {latency["total_ms"]} ms</span>'
            f'<span class="metric-badge">🔤 Query Encode: {latency["encode_ms"]} ms</span>'
            f'<span class="metric-badge">⚡ FAISS + BM25: {latency["retrieval_ms"]} ms</span>'
            f'<span class="metric-badge">🎯 Clinical Re-rank: {latency["rerank_ms"]} ms</span>'
            f'<span class="metric-badge">📄 Records Retrieved: {res["total_results"]}</span>',
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if not res["results"]:
            st.warning("No records matched the given query criteria.")
        else:
            for rank, doc in enumerate(res["results"], start=1):
                modality = doc.get("modality", "")
                card_class = "rx-card" if modality == "handwritten_prescription" else ("lab-card" if modality == "scanned_lab_report" else "img-card")
                badge_class = "badge-rx" if modality == "handwritten_prescription" else ("badge-lab" if modality == "scanned_lab_report" else "badge-img")
                badge_title = {
                    "handwritten_prescription": "Handwritten Prescription",
                    "scanned_lab_report": "Scanned Lab Report",
                    "diagnostic_image": "Diagnostic Radiograph / Scan"
                }.get(modality, modality.replace("_", " ").title())

                with st.container():
                    st.markdown(f"""
                    <div class="{card_class}">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <span style="font-size: 1.15rem; font-weight: bold; color: #2d3748;">
                                #{rank} — {doc.get('patient_name')} ({doc.get('patient_id')})
                            </span>
                            <span class="{badge_class}">{badge_title}</span>
                        </div>
                        <div style="font-size: 0.9rem; color: #4a5568; margin-bottom: 6px;">
                            <strong>Date:</strong> {doc.get('record_date')} &nbsp;|&nbsp; 
                            <strong>Specialty:</strong> {doc.get('category', '').title()} &nbsp;|&nbsp; 
                            <strong>Clinical Score:</strong> {doc.get('clinical_score', 'N/A')} &nbsp;|&nbsp; 
                            <strong>Hybrid Similarity:</strong> {doc.get('hybrid_score', 'N/A')}
                        </div>
                        <div style="font-size: 0.95rem; color: #1a202c; margin-bottom: 10px;">
                            <strong>Summary:</strong> {doc.get('clinical_summary', '')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    c_img, c_detail = st.columns([2, 5])
                    with c_img:
                        fpath = doc.get("file_path", "")
                        if fpath and os.path.exists(fpath):
                            try:
                                img = Image.open(fpath)
                                st.image(img, caption=f"Document Record: {doc.get('record_id')}", use_container_width=True)
                            except Exception:
                                st.info("Preview unavailable.")
                    with c_detail:
                        if modality == "handwritten_prescription":
                            st.markdown("**Detected Medications & Dosage:**")
                            meds = doc.get("detected_medications", [])
                            dosages = doc.get("detected_dosages", [])
                            if meds:
                                st.write("• Prescribed Agents:", ", ".join(f"`{m}`" for m in meds))
                            if dosages:
                                st.write("• Dosage Tokens:", ", ".join(f"`{d}`" for d in dosages[:6]))
                            with st.expander("View Full Transcribed Prescription Text"):
                                st.text(doc.get("extracted_text", ""))

                        elif modality == "scanned_lab_report":
                            st.markdown("**Extracted Biochemical Parameters:**")
                            tests = doc.get("structured_tests", {})
                            if tests:
                                t_data = []
                                for k, v in tests.items():
                                    t_data.append({
                                        "Parameter": k.replace("_", " ").title(),
                                        "Observed Value": f"{v['value']} {v['unit']}",
                                        "Reference Range": v['reference_range'],
                                        "Clinical Status": v['status']
                                    })
                                st.dataframe(pd.DataFrame(t_data), use_container_width=True, hide_index=True)
                            with st.expander("View Raw Scanned Report OCR"):
                                st.text(doc.get("extracted_text", ""))

                        elif modality == "diagnostic_image":
                            st.markdown("**Radiology Impression & Anatomical Findings:**")
                            st.info(doc.get("clinical_impression", doc.get("clinical_summary", "")))
                            st.write(f"- Image Quality Score: `{doc.get('quality_score', 0.92)} / 1.0`")
                            with st.expander("View Full Radiology Impression Note"):
                                st.text(doc.get("extracted_text", ""))

                    if "clinical_breakdown" in doc:
                        cb = doc["clinical_breakdown"]
                        st.caption(f"Score Breakdown — Dense Sim: {cb['base_similarity']} | Concept Match: {cb['concept_match']} | Modality Diversity Bonus: {cb['modality_diversity']} | Recency: {cb['recency']} | OCR Confidence: {cb['confidence']}")

                    st.markdown("---")

# ==========================================
# TAB 2: UPLOAD & INDEX PATIENT RECORD
# ==========================================
with tab_upload:
    st.markdown("#### Ingest & Index New Multimodal Patient Record")
    st.markdown("Upload a patient document to trigger the automated ingestion pipeline (Mask R-CNN + TrOCR / Tesseract / Vision Encoder), project into the 512-d BiomedCLIP vector space, and append to the FAISS index in real time.")

    with st.form("upload_record_form"):
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            u_patient_id = st.text_input("Patient ID (e.g. PID-NEW-201):", value="PID-NEW-201")
            u_patient_name = st.text_input("Patient Name:", value="Vikram Seth")
            u_category = st.selectbox("Clinical Department / Category:", ["nephrology", "pulmonology", "cardiology", "endocrinology", "general_medicine"])
        with u_col2:
            u_modality = st.selectbox("Record Modality:", [
                "handwritten_prescription",
                "scanned_lab_report",
                "diagnostic_image"
            ], format_func=lambda x: {
                "handwritten_prescription": "Handwritten Prescription",
                "scanned_lab_report": "Scanned Lab Report (Pathology)",
                "diagnostic_image": "Diagnostic Radiograph / Scan"
            }[x])
            u_date = st.date_input("Examination / Prescription Date")
            u_summary = st.text_area("Clinical Summary / Indications:", value="Patient presenting with persistent dry cough, pleuritic chest discomfort, and mild pyrexia.")

        uploaded_file = st.file_uploader("Upload Medical Image or Document (PNG / JPG / PDF):", type=["png", "jpg", "jpeg", "pdf"])
        u_submit = st.form_submit_button("⚡ Process & Index Record", type="primary")

    if u_submit:
        if uploaded_file is None:
            st.error("Please upload a document file to proceed.")
        else:
            with st.spinner("Executing Ingestion -> Embedding -> FAISS Indexing Pipeline..."):
                # Save file
                save_filename = f"{u_patient_id}_{uploaded_file.name}"
                save_path = SYNTHETIC_DATA_DIR / save_filename
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Also save accompanying sidecar text
                txt_path = SYNTHETIC_DATA_DIR / f"{Path(save_filename).stem}.txt"
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(f"CLINICAL RECORD: {u_modality}\nPatient: {u_patient_name} ({u_patient_id})\nDate: {u_date}\nCategory: {u_category}\nSummary: {u_summary}")

                # Process via loader
                raw_rec = {
                    "record_id": Path(save_filename).stem,
                    "patient_id": u_patient_id,
                    "patient_name": u_patient_name,
                    "category": u_category,
                    "modality": u_modality,
                    "record_date": str(u_date),
                    "file_path": str(save_path),
                    "text_path": str(txt_path),
                    "clinical_summary": u_summary,
                    "extracted_text": f"Patient: {u_patient_name}\nSummary: {u_summary}"
                }

                loader = MultimodalDatasetLoader()
                processed = loader.process_record(raw_rec)

                # Formulate search text
                text_repr = f"Patient: {u_patient_name} ({u_patient_id})\nCategory: {u_category}\nModality: {u_modality}\nSummary: {u_summary}\n"

                # Embed into 512-d shared space
                if u_modality == "diagnostic_image" and save_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                    vec = engine.encoder.encode_image(str(save_path), caption_hint=u_summary)[0]
                else:
                    vec = engine.encoder.encode_text(text_repr)[0]

                # Append to FAISS and BM25
                engine.faiss_manager.add_records(np.array([vec], dtype=np.float32), [processed])
                engine.faiss_manager.save()

                engine.bm25_index.add_records([text_repr], [processed])
                engine.bm25_index.save()

                # Reload engine
                engine.reload_indices()

                st.success(f"Successfully processed and indexed record `{raw_rec['record_id']}`! It is now immediately searchable across all modes.")
                st.balloons()

# ==========================================
# TAB 3: BENCHMARKING & ABLATION STUDIES
# ==========================================
with tab_benchmarks:
    st.markdown("#### Quantitative Benchmark Evaluation & Ablation Analysis")
    st.markdown("Experimental evaluation conducted on the benchmark cohort comparing dense semantic search, sparse lexical search, hybrid fusion, and the proposed clinical relevance re-ranking framework.")

    bench_json_path = DOCS_DIR / "benchmark_evaluation_results.json"
    if bench_json_path.exists():
        with open(bench_json_path, "r", encoding="utf-8") as f:
            bench_results = json.load(f)

        df_bench = pd.DataFrame(bench_results).T
        st.markdown("##### Core Information Retrieval Metrics Table")
        st.dataframe(df_bench.style.format("{:.4f}").highlight_max(axis=0, color="#d4edda"), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("##### Precision@k & MAP Across Ablation Models")
            chart_data_p = pd.DataFrame({
                "Configuration": list(bench_results.keys()),
                "Precision@3": [bench_results[k]["P@3"] for k in bench_results],
                "MAP": [bench_results[k]["MAP"] for k in bench_results],
                "NDCG@5": [bench_results[k]["NDCG@5"] for k in bench_results]
            }).set_index("Configuration")
            st.bar_chart(chart_data_p)

        with col_c2:
            st.markdown("##### Modality Diversity Ratio & Latency")
            chart_data_d = pd.DataFrame({
                "Configuration": list(bench_results.keys()),
                "Modality Diversity@3": [bench_results[k]["Modality_Diversity@3"] for k in bench_results],
                "Recall@3": [bench_results[k]["R@3"] for k in bench_results]
            }).set_index("Configuration")
            st.bar_chart(chart_data_d)

        st.markdown("##### Ground Truth Clinical Benchmark Test Queries")
        st.dataframe(pd.DataFrame(BENCHMARK_GROUND_TRUTH), use_container_width=True, hide_index=True)

    else:
        st.info("Run `python -m src.evaluation.benchmark` to generate benchmark results.")

# ==========================================
# TAB 4: THESIS DOSSIER & ACADEMIC RUBRICS
# ==========================================
with tab_thesis:
    st.markdown("#### Master Thesis (Phase I & Phase 2) — Academic Assessment Dossier")
    st.markdown("**Course Code:** DSN5098 | **Credits:** 40 | **Program:** Integrated M.Tech | **School:** School of Computing Science and Engineering")

    st.markdown("---")
    st.markdown("##### Correlation of Course Outcomes (CO) with Program Outcomes (PO) & PSOs")

    co_po_data = {
        "Course Outcome": [
            "CO1: Identify problem statement addressing societal/economic/environmental issues.",
            "CO2: Demonstrate technical skills to design, analyze and implement solution.",
            "CO3: Analyze and validate the developed prototype model or product.",
            "CO4: Apply principles of ethics and social values in carrying out research.",
            "CO5: Publish paper in a reputed Scopus / SCI Journal / International Conference."
        ],
        "PO1": [3, 3, 3, 3, 3],
        "PO2": [3, 3, 3, 3, 3],
        "PO3": [3, 3, 3, 3, 3],
        "PO4": [3, 3, 3, 3, 3],
        "PO5": [3, 3, 3, 3, 3],
        "PO6": [3, 3, 3, 3, 3],
        "PO7": [3, 3, 3, 3, 3],
        "PO8": [3, 2, 3, 3, 3],
        "PO9": [3, 3, 3, 3, 3],
        "PO10": [3, 3, 3, 3, 3],
        "PO11": [3, 3, 3, 3, 3],
        "PO12": [3, 3, 3, 3, 3],
        "PSO1": [3, 3, 3, 3, 3],
        "PSO2": [3, 3, 3, 3, 3]
    }
    st.dataframe(pd.DataFrame(co_po_data), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("##### Milestone Reviews & Weightage Distribution")
    rev_data = [
        {"Review": "Review 0", "Timeline": "Beginning of 9th Sem", "Max Marks": "Screening", "Weightage": "0%", "Key Deliverable": "Problem screening & title approval"},
        {"Review": "Review 1", "Timeline": "Middle of 9th Sem (23-25 Sep 2026)", "Max Marks": "50", "Weightage": "15%", "Key Deliverable": "Literature review, objectives, work plan, resource planning"},
        {"Review": "Review 2", "Timeline": "End of 9th Sem (18-20 Nov 2026)", "Max Marks": "50", "Weightage": "25%", "Key Deliverable": "Phase 1 Report, modern tool usage, ethics, initial prototype"},
        {"Review": "Review 3", "Timeline": "2nd week of 10th Sem (20-22 Jan 2027)", "Max Marks": "50", "Weightage": "25%", "Key Deliverable": "Modelling & analysis, novelty, project finance, self-learning"},
        {"Review": "Final Review", "Timeline": "End of 10th Sem (1-3 Mar 2027)", "Max Marks": "50", "Weightage": "35%", "Key Deliverable": "Master Thesis, full demonstration, Scopus/SCI publication"}
    ]
    st.dataframe(pd.DataFrame(rev_data), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("##### Key Thesis Documentation Artifacts Generated in Project")
    st.markdown(f"- 📘 **Full Master Thesis Report (Phase 1 & 2):** `{THESIS_DIR / 'MASTER_THESIS_REPORT.md'}`")
    st.markdown(f"- 📄 **Conference / Scopus Journal Paper Draft:** `{DOCS_DIR / 'RESEARCH_PAPER_DRAFT.md'}`")
    st.markdown(f"- 📋 **Review 1 Assessment Form Dossier:** `{DOCS_DIR / 'REVIEW_1_ASSESSMENT.md'}`")
    st.markdown(f"- 📋 **Review 2 Phase 1 Assessment Form Dossier:** `{DOCS_DIR / 'REVIEW_2_PHASE_1_REPORT.md'}`")
    st.markdown(f"- 📋 **Review 3 Assessment Form Dossier:** `{DOCS_DIR / 'REVIEW_3_PROGRESS_REPORT.md'}`")
    st.markdown(f"- 📋 **Final Review & Defense Form Dossier:** `{DOCS_DIR / 'FINAL_REVIEW_AND_THESIS_DOSSIER.md'}`")
