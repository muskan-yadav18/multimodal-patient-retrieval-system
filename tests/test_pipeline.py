"""
End-to-End Automated Test Suite for Multimodal Intelligent Patient Record Retrieval System.
Tests ingestion (OCR/Lab/CLAHE), BiomedCLIP encoder, FAISS & BM25 indexing,
hybrid RRF fusion, progressive clinical re-ranking, unified search, and Streamlit app compilation.
"""

import py_compile
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PROJECT_ROOT, SYNTHETIC_DATA_DIR, EMBEDDING_DIM
from src.ingestion.ocr_handwritten import HandwrittenPrescriptionExtractor
from src.ingestion.ocr_scanned_reports import ScannedLabReportExtractor
from src.ingestion.medical_image_processor import MedicalImageProcessor, apply_clahe_grayscale
from src.embeddings.biomed_clip_encoder import MultimodalBiomedCLIPEncoder
from src.embeddings.contemporary_baselines import (
    ColBERTLateInteractionEncoder,
    MMRRerankerBaseline,
    SPLADESparseExpansionEncoder,
)
from src.embeddings.contrastive_aligner import CrossModalContrastiveEncoder
from src.indexing.faiss_index import FAISSIndexManager
from src.indexing.keyword_index import BM25KeywordIndex
from src.retrieval.clinical_reranker import ClinicalRelevanceReranker
from src.retrieval.unified_search_engine import UnifiedMultimodalSearchEngine


class TestMultimodalPipeline(unittest.TestCase):
    def test_handwritten_prescription_extraction(self):
        extractor = HandwrittenPrescriptionExtractor(use_trocr=False)
        neph_rx = str(SYNTHETIC_DATA_DIR / "PID-NEPH-101_prescription.png")
        res = extractor.extract_text(neph_rx)
        self.assertIn("Furosemide", res["detected_medications"])
        self.assertIn("Sodium Bicarbonate", res["detected_medications"])
        self.assertIn("Calcium Acetate", res["detected_medications"])
        self.assertIn("TDS", res["detected_dosages"])
        self.assertGreaterEqual(res["segmented_line_regions"], 3)

    def test_scanned_lab_report_extraction_all_panels(self):
        extractor = ScannedLabReportExtractor(use_tesseract=False)

        neph = extractor.extract_text(str(SYNTHETIC_DATA_DIR / "PID-NEPH-101_lab_report.png"))
        self.assertIn("egfr", neph["structured_tests"])
        self.assertEqual(neph["structured_tests"]["egfr"]["status"], "LOW")
        self.assertIn("creatinine", neph["abnormal_flags"])

        pulm = extractor.extract_text(str(SYNTHETIC_DATA_DIR / "PID-PULM-102_lab_report.png"))
        self.assertIn("wbc_count", pulm["structured_tests"])
        self.assertIn("neutrophils", pulm["structured_tests"])
        self.assertIn("platelets", pulm["structured_tests"])
        self.assertIn("wbc_count", pulm["abnormal_flags"])

        card = extractor.extract_text(str(SYNTHETIC_DATA_DIR / "PID-CARD-103_lab_report.png"))
        self.assertIn("ldl_cholesterol", card["structured_tests"])
        self.assertIn("triglycerides", card["structured_tests"])

        endo = extractor.extract_text(str(SYNTHETIC_DATA_DIR / "PID-ENDO-104_lab_report.png"))
        self.assertIn("fasting_glucose", endo["structured_tests"])
        self.assertIn("hba1c", endo["structured_tests"])
        self.assertIn("fasting_glucose", endo["abnormal_flags"])
        self.assertIn("hba1c", endo["abnormal_flags"])

        extended = extractor._extract_biochemical_values(
            "ALT (SGPT): 114 U/L | AST (SGOT): 356 U/L | Total Bilirubin: 3.9 mg/dL | "
            "Uric Acid: 8.6 mg/dL | TSH: 14.8 mIU/L | Troponin I: 0.92 ng/mL"
        )
        for key in ("alt", "ast", "bilirubin", "uric_acid", "tsh", "troponin_i"):
            self.assertIn(key, extended)
            self.assertEqual(extended[key]["status"], "HIGH")

    def test_medical_image_clahe_and_processor(self):
        sample = np.linspace(40, 180, 64 * 64, dtype=np.uint8).reshape(64, 64)
        clahe_out = apply_clahe_grayscale(sample)
        self.assertEqual(clahe_out.shape, (64, 64))
        self.assertGreaterEqual(float(np.std(clahe_out)), float(np.std(sample)))

        proc = MedicalImageProcessor()
        res = proc.process(str(SYNTHETIC_DATA_DIR / "PID-PULM-102_chest_xray.png"))
        self.assertEqual(res["normalized_tensor_shape"], [224, 224, 3])
        self.assertGreaterEqual(res["quality_score"], 0.6)

        rich_feats = MedicalImageProcessor.extract_rich_visual_features(
            str(SYNTHETIC_DATA_DIR / "PID-PULM-102_chest_xray.png")
        )
        self.assertEqual(rich_feats.shape, (288,))
        self.assertTrue(np.all(np.isfinite(rich_feats)))

    def test_contrastive_cross_modal_encoder_fit_and_pure_pixel_encode(self):
        from src.datasets.expanded_cohort_generator import BENCHMARK_COHORT_DIR
        import json

        manifest_file = BENCHMARK_COHORT_DIR / "expanded_cohort_manifest.json"
        if not manifest_file.exists():
            from src.datasets.expanded_cohort_generator import generate_expanded_benchmark_cohort
            manifest = generate_expanded_benchmark_cohort(seed=42)
        else:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

        train_recs = [r for r in manifest["records"] if r["split"] == "train"]
        test_img = next(r for r in manifest["records"] if r["split"] == "test" and r["modality"] == "diagnostic_image")

        enc = CrossModalContrastiveEncoder(embedding_dim=EMBEDDING_DIM, seed=42)
        summary = enc.fit(train_recs, epochs=30)
        self.assertTrue(enc.is_trained)
        self.assertLess(summary["final_loss"], summary["initial_loss"])

        t_vec = enc.encode_text(["elevated creatinine furosemide renal ultrasound"])
        i_vec = enc.encode_image([test_img["file_path"]], alpha_vis=1.0)
        self.assertEqual(t_vec.shape, (1, EMBEDDING_DIM))
        self.assertEqual(i_vec.shape, (1, EMBEDDING_DIM))
        self.assertAlmostEqual(float(np.linalg.norm(t_vec[0])), 1.0, places=4)
        self.assertAlmostEqual(float(np.linalg.norm(i_vec[0])), 1.0, places=4)

        # Verify contemporary neural & MMR comparators on train split
        spl = SPLADESparseExpansionEncoder(vocab_dim=256, seed=42)
        spl.fit(train_recs[:30], epochs=10)
        self.assertTrue(spl.is_trained)
        self.assertEqual(spl.encode_image([test_img["file_path"]]).shape[0], 1)

        cb = ColBERTLateInteractionEncoder(token_dim=64, max_tokens=12, seed=42)
        cb.fit(train_recs[:30], epochs=10)
        self.assertTrue(cb.is_trained)
        cb_v, cb_m = cb.encode_corpus([test_img], [""])
        scores = cb.score_query("renal kidney creatinine", cb_v, cb_m)
        self.assertEqual(scores.shape, (1,))

        mmr = MMRRerankerBaseline(lam=0.70)
        cands = [
            {"record_id": "a", "hybrid_score": 0.9},
            {"record_id": "b", "hybrid_score": 0.85},
        ]
        mmr_out = mmr.rerank(cands, np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32), top_k=2)
        self.assertEqual(len(mmr_out), 2)

    def test_biomed_clip_encoder_normalization_and_visual_features(self):
        enc = MultimodalBiomedCLIPEncoder(embedding_dim=EMBEDDING_DIM, use_hf=False)
        t_vecs = enc.encode_text(["kidney creatinine renal", ""])
        self.assertEqual(t_vecs.shape, (2, EMBEDDING_DIM))
        self.assertAlmostEqual(float(np.linalg.norm(t_vecs[0])), 1.0, places=4)
        self.assertAlmostEqual(float(np.linalg.norm(t_vecs[1])), 1.0, places=4)

        img_vec = enc.encode_image(str(SYNTHETIC_DATA_DIR / "PID-NEPH-101_ultrasound.png"))[0]
        self.assertEqual(img_vec.shape, (EMBEDDING_DIM,))
        self.assertAlmostEqual(float(np.linalg.norm(img_vec)), 1.0, places=4)

    def test_bm25_compound_tokenization(self):
        idx = BM25KeywordIndex()
        idx.add_records(
            ["Prescription: Amoxicillin-Clavulanate 625mg PID-PULM-102"],
            [{"record_id": "rx1"}],
        )
        res = idx.search("amoxicillin", top_k=1)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0][1]["record_id"], "rx1")

    def test_clinical_reranker_diversity_and_word_boundaries(self):
        reranker = ClinicalRelevanceReranker()
        # "fasting" must NOT match "ast" (hepatic)
        concepts = reranker._detect_query_concepts("fasting glucose diabetes")
        self.assertIn("endocrine", concepts)
        self.assertNotIn("hepatic", concepts)

        # Verify progressive diversity promotes distinct modalities
        candidates = [
            {"record_id": "lab1", "modality": "scanned_lab_report", "hybrid_score": 0.90, "extracted_text": "creatinine renal", "record_date": "2026-10-14", "confidence_score": 0.9},
            {"record_id": "lab2", "modality": "scanned_lab_report", "hybrid_score": 0.89, "extracted_text": "creatinine renal", "record_date": "2026-10-14", "confidence_score": 0.9},
            {"record_id": "img1", "modality": "diagnostic_image", "hybrid_score": 0.88, "extracted_text": "renal ultrasound", "record_date": "2026-10-14", "confidence_score": 0.9},
        ]
        ranked = reranker.rerank("creatinine renal ultrasound", candidates, top_k=3)
        self.assertEqual([r["record_id"] for r in ranked[:2]], ["lab1", "img1"])

    def test_unified_search_engine_end_to_end(self):
        engine = UnifiedMultimodalSearchEngine()
        self.assertTrue(engine.is_loaded)

        empty_res = engine.search("   ", top_k=5)
        self.assertEqual(empty_res["total_results"], 0)

        renal_res = engine.search("kidney function related reports creatinine and renal ultrasound", top_k=3)
        top3_modalities = {r["modality"] for r in renal_res["results"]}
        self.assertEqual(top3_modalities, {"handwritten_prescription", "scanned_lab_report", "diagnostic_image"})

        filtered = engine.search("kidney", modality_filter="handwritten_prescription", top_k=2)
        self.assertTrue(all(r["modality"] == "handwritten_prescription" for r in filtered["results"]))
        self.assertEqual(filtered["results"][0]["record_id"], "PID-NEPH-101_prescription")

    def test_incremental_index_save_reload_isolated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "sample_lab.png"
            txt_path = tmp / "sample_lab.txt"
            Image.new("RGB", (120, 120), color=(255, 255, 255)).save(img_path)
            txt_path.write_text("Serum Creatinine: 3.1 mg/dL [HIGH]\nBUN: 52.0 mg/dL", encoding="utf-8")

            faiss_mgr = FAISSIndexManager(dimension=EMBEDDING_DIM, index_file=tmp / "f.index", metadata_file=tmp / "m.json")
            bm25 = BM25KeywordIndex(storage_file=tmp / "b.pkl")
            enc = MultimodalBiomedCLIPEncoder(embedding_dim=EMBEDDING_DIM)

            vec = enc.encode_text(["Serum Creatinine 3.1 BUN 52.0"])
            meta = [{"record_id": "TEMP-1", "modality": "scanned_lab_report", "file_path": str(img_path)}]
            faiss_mgr.add_records(vec, meta)
            bm25.add_records(["Serum Creatinine 3.1 BUN 52.0"], meta)
            faiss_mgr.save()
            bm25.save()

            faiss2 = FAISSIndexManager(dimension=EMBEDDING_DIM, index_file=tmp / "f.index", metadata_file=tmp / "m.json")
            bm25_2 = BM25KeywordIndex(storage_file=tmp / "b.pkl")
            self.assertTrue(faiss2.load())
            self.assertTrue(bm25_2.load())
            self.assertEqual(faiss2.count(), 1)
            self.assertEqual(bm25_2.count(), 1)

    def test_app_py_compiles_cleanly(self):
        app_path = PROJECT_ROOT / "app.py"
        py_compile.compile(str(app_path), doraise=True)


if __name__ == "__main__":
    unittest.main()
