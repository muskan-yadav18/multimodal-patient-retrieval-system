"""
Retrieval Stage: Clinical-Relevance Re-Ranking Module.
Re-orders hybrid candidate records using medical entity coverage,
progressive modality diversification, temporal recency, and OCR confidence.
"""

from typing import List, Dict, Any, Optional, FrozenSet
import datetime
import re


class ClinicalRelevanceReranker:
    """
    Ranks multimodal candidate records according to healthcare diagnostic criteria:
    - Clinical concept alignment (word-boundary-safe O(1) set intersection)
    - Progressive modality diversification (promotes balanced Rx + Lab + Imaging triads)
    - Temporal decay (recent vs historical records)
    - OCR / image transcription confidence
    """

    CONCEPT_CLUSTERS = {
        "renal": frozenset({
            "kidney", "renal", "creatinine", "egfr", "gfr", "bun", "urea",
            "nephrology", "dialysis", "nephrotic", "furosemide", "ultrasound",
            "cortical", "parenchymal", "hydronephrosis",
        }),
        "pulmonary": frozenset({
            "lung", "pulmonary", "pneumonia", "chest", "xray", "x-ray",
            "infiltrate", "opacity", "consolidation", "bronchograms",
            "cough", "sputum", "bronchitis", "azithromycin", "amoxicillin",
            "clavulanate", "levosalbutamol", "leukocytosis", "wbc", "neutrophils",
        }),
        "cardiovascular": frozenset({
            "heart", "cardiac", "cardiology", "cardiomegaly", "infarction",
            "troponin", "hypertension", "bp", "ecg", "stemi", "atorvastatin",
            "lisinopril", "aspirin", "cholesterol", "ldl", "triglycerides",
            "dyslipidemia", "coronary",
        }),
        "endocrine": frozenset({
            "diabetes", "diabetic", "glucose", "metformin", "empagliflozin",
            "hba1c", "glycated", "glycemic", "insulin", "pancreas", "sugar",
            "hyperglycemia", "endocrinology", "amlodipine", "steatosis",
        }),
        "hepatic": frozenset({
            "liver", "hepatic", "bilirubin", "alt", "ast", "jaundice",
            "cirrhosis", "hepatitis", "steatosis", "fatty", "gallstone", "cholelithiasis",
        }),
        "hematology": frozenset({
            "wbc", "leukocytosis", "neutrophils", "hemoglobin", "anemia", "platelets",
            "thrombocytopenia", "splenomegaly", "sepsis", "ferrous", "cefuroxime", "hydroxyurea",
        }),
        "neurology": frozenset({
            "brain", "stroke", "infarct", "hemorrhage", "seizure", "epilepsy", "migraine",
            "levetiracetam", "alteplase", "sumatriptan", "demyelination", "glioma",
            "mri", "ct", "intracranial", "neurology",
        }),
        "rheumatology": frozenset({
            "arthritis", "joint", "rheumatoid", "osteoarthritis", "gout", "urate",
            "sacroiliitis", "methotrexate", "allopurinol", "colchicine", "sulfasalazine",
            "erosion", "synovitis", "rf", "esr", "crp",
        }),
        "gastroenterology": frozenset({
            "gastroenterology", "pancreatitis", "pancreas", "lipase", "amylase",
            "appendicitis", "appendix", "bowel", "colitis", "diverticulitis",
            "crohn", "calprotectin", "mesalamine", "pantoprazole", "metronidazole",
            "ceftriaxone", "ileum", "sigmoid", "colon",
        }),
        "infectious": frozenset({
            "tuberculosis", "cavity", "rifampicin", "isoniazid", "artesunate",
            "malaria", "pyelonephritis", "abscess", "ciprofloxacin", "metronidazole",
            "fever", "chills", "infection",
        }),
        "urology": frozenset({
            "prostate", "bph", "bladder", "cyst", "polycystic", "vesical",
            "residual", "tamsulosin", "finasteride", "tolvaptan", "solifenacin",
            "urinary", "calculus", "urology",
        }),
        "orthopedics": frozenset({
            "fracture", "radius", "lumbar", "disc", "osteoporosis", "femoral",
            "clavicle", "pregabalin", "alendronate", "etoricoxib", "aceclofenac",
            "bone", "spine", "orthopedic",
        }),
    }

    TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or {
            "dense_similarity": 0.40,
            "clinical_concept_match": 0.25,
            "modality_diversity": 0.15,
            "temporal_recency": 0.10,
            "confidence_score": 0.10,
        }

    def _tokenize_set(self, text: str) -> FrozenSet[str]:
        raw_tokens = self.TOKEN_PATTERN.findall(text.lower())
        expanded = set(raw_tokens)
        for tok in raw_tokens:
            if "-" in tok:
                expanded.update(tok.split("-"))
        return frozenset(expanded)

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Performs progressive clinical-relevance re-ranking over candidate records.
        Each rank greedily selects the highest-scoring candidate while updating seen modalities
        so top results naturally cover complementary modalities when relevance is comparable.
        """
        if not candidates or top_k <= 0:
            return []

        query_tokens = self._tokenize_set(query)
        active_concepts = self._detect_query_concepts_tokens(query_tokens)
        w = self.weights

        pool: List[Dict[str, Any]] = []
        for candidate in candidates:
            base_sim = float(candidate.get("hybrid_score", candidate.get("dense_score", 0.5)))
            base_sim = max(0.0, min(1.0, base_sim))
            concept_score = self._compute_concept_score(candidate, active_concepts)
            temporal_score = self._compute_recency_score(candidate.get("record_date"))
            conf_score = max(0.0, min(1.0, float(candidate.get("confidence_score", 0.85))))

            static_score = (
                w["dense_similarity"] * base_sim
                + w["clinical_concept_match"] * concept_score
                + w["temporal_recency"] * temporal_score
                + w["confidence_score"] * conf_score
            )

            pool.append(
                {
                    "candidate": candidate.copy(),
                    "base_sim": base_sim,
                    "concept_score": concept_score,
                    "temporal_score": temporal_score,
                    "conf_score": conf_score,
                    "static_score": static_score,
                }
            )

        selected: List[Dict[str, Any]] = []
        seen_modality_counts: Dict[str, int] = {}
        remaining = pool

        limit = min(top_k, len(remaining))
        for _ in range(limit):
            best_idx = 0
            best_total = -1.0
            best_div = 0.0

            for idx, entry in enumerate(remaining):
                mod = entry["candidate"].get("modality", "unknown")
                prior_count = seen_modality_counts.get(mod, 0)
                diversity_score = 1.0 if prior_count == 0 else round(0.5 / prior_count, 4)
                total_score = entry["static_score"] + w["modality_diversity"] * diversity_score
                if total_score > best_total:
                    best_total = total_score
                    best_idx = idx
                    best_div = diversity_score

            chosen = remaining.pop(best_idx)
            mod = chosen["candidate"].get("modality", "unknown")
            seen_modality_counts[mod] = seen_modality_counts.get(mod, 0) + 1

            doc = chosen["candidate"]
            doc["clinical_score"] = round(float(best_total), 4)
            doc["clinical_breakdown"] = {
                "base_similarity": round(chosen["base_sim"], 3),
                "concept_match": round(chosen["concept_score"], 3),
                "modality_diversity": round(best_div, 3),
                "recency": round(chosen["temporal_score"], 3),
                "confidence": round(chosen["conf_score"], 3),
            }
            selected.append(doc)

        return selected

    def _detect_query_concepts_tokens(self, query_tokens: FrozenSet[str]) -> List[str]:
        """Identifies medical disease/organ categories via O(1) set intersection."""
        return [name for name, terms in self.CONCEPT_CLUSTERS.items() if terms & query_tokens]

    def _detect_query_concepts(self, query: str) -> List[str]:
        """Identifies medical disease/organ categories mentioned in query using word tokens."""
        return self._detect_query_concepts_tokens(self._tokenize_set(query))

    def _compute_concept_score(self, candidate: Dict[str, Any], active_concepts: List[str]) -> float:
        """Measures word-token-safe semantic alignment between query concepts and candidate text."""
        if not active_concepts:
            return 0.7

        candidate_text = " ".join(
            [
                str(candidate.get("extracted_text", "")),
                str(candidate.get("full_text", "")),
                str(candidate.get("clinical_summary", "")),
                str(candidate.get("category", "")),
            ]
        )
        cand_tokens = self._tokenize_set(candidate_text)
        match_count = sum(1 for c in active_concepts if self.CONCEPT_CLUSTERS[c] & cand_tokens)
        return min(1.0, match_count / len(active_concepts))

    def _compute_recency_score(self, date_str: Optional[str]) -> float:
        """Assigns higher score to recent medical records relative to current date."""
        if not date_str:
            return 0.8
        try:
            rec_date = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
            today = datetime.date.today()
            diff_days = max(0, (today - rec_date).days)
            if diff_days <= 90:
                return 1.0
            elif diff_days <= 365:
                return 0.9
            elif diff_days <= 730:
                return 0.75
            return 0.60
        except Exception:
            return 0.80
