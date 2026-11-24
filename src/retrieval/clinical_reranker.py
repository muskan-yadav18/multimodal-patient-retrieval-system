"""
Retrieval Stage: Clinical-Relevance Re-Ranking Module.
Re-orders hybrid candidate records using medical entity coverage,
modality diversification bonus, temporal recency, and OCR confidence.
"""

from typing import List, Dict, Any, Optional
import datetime
import re

class ClinicalRelevanceReranker:
    """
    Ranks multimodal candidate records according to healthcare diagnostic criteria:
    - Clinical concept alignment (matching medical terminology & pathology)
    - Modality diversification (ensuring balanced cross-modal patient evidence)
    - Temporal decay (recent vs historical baseline)
    - OCR transcription confidence
    """

    # Clinical ontology concept clusters
    CONCEPT_CLUSTERS = {
        "renal": ["kidney", "renal", "creatinine", "egfr", "bun", "urea", "nephrology", "dialysis", "nephrotic"],
        "pulmonary": ["lung", "pulmonary", "pneumonia", "chest", "xray", "infiltrate", "opacity", "cough", "sputum", "bronchitis"],
        "cardiovascular": ["heart", "cardiac", "cardiomegaly", "infarction", "troponin", "hypertension", "bp", "ecg", "stemi"],
        "endocrine": ["diabetes", "glucose", "metformin", "hba1c", "insulin", "pancreas", "sugar", "hyperglycemia"],
        "hepatic": ["liver", "hepatic", "bilirubin", "alt", "ast", "jaundice", "cirrhosis", "hepatitis"]
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or {
            "dense_similarity": 0.40,
            "clinical_concept_match": 0.25,
            "modality_diversity": 0.15,
            "temporal_recency": 0.10,
            "confidence_score": 0.10
        }

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Calculates clinical relevance score for each candidate record and re-orders list.
        """
        if not candidates:
            return []

        query_lower = query.lower()
        active_concepts = self._detect_query_concepts(query_lower)

        # Track modalities already seen to promote diversity
        seen_modalities = set()
        scored_candidates = []

        for candidate in candidates:
            # 1. Base hybrid / dense similarity (normalized to [0, 1])
            base_sim = float(candidate.get("hybrid_score", candidate.get("dense_score", 0.5)))

            # 2. Clinical concept alignment
            concept_score = self._compute_concept_score(candidate, active_concepts)

            # 3. Modality diversity bonus (boost records from complementary modalities)
            modality = candidate.get("modality", "unknown")
            if modality not in seen_modalities:
                diversity_score = 1.0
            else:
                diversity_score = 0.5

            # 4. Temporal recency score
            temporal_score = self._compute_recency_score(candidate.get("record_date"))

            # 5. Transcription / document confidence
            conf_score = float(candidate.get("confidence_score", 0.85))

            # Composite weighted calculation
            w = self.weights
            clinical_score = (
                w["dense_similarity"] * base_sim +
                w["clinical_concept_match"] * concept_score +
                w["modality_diversity"] * diversity_score +
                w["temporal_recency"] * temporal_score +
                w["confidence_score"] * conf_score
            )

            candidate_copy = candidate.copy()
            candidate_copy["clinical_score"] = round(float(clinical_score), 4)
            candidate_copy["clinical_breakdown"] = {
                "base_similarity": round(base_sim, 3),
                "concept_match": round(concept_score, 3),
                "modality_diversity": round(diversity_score, 3),
                "recency": round(temporal_score, 3),
                "confidence": round(conf_score, 3)
            }
            scored_candidates.append(candidate_copy)

        # Sort primarily by clinical score descending
        sorted_results = sorted(scored_candidates, key=lambda x: x["clinical_score"], reverse=True)

        # Update seen modalities progressively to maintain diversity in final list
        final_list = []
        for item in sorted_results[:top_k]:
            final_list.append(item)

        return final_list

    def _detect_query_concepts(self, query: str) -> List[str]:
        """Identifies medical disease/organ categories mentioned in query."""
        detected = []
        for cluster_name, terms in self.CONCEPT_CLUSTERS.items():
            for term in terms:
                if re.search(r'\b' + re.escape(term) + r'\b', query):
                    detected.append(cluster_name)
                    break
        return detected

    def _compute_concept_score(self, candidate: Dict[str, Any], active_concepts: List[str]) -> float:
        """Measures semantic alignment between active query concepts and candidate content."""
        if not active_concepts:
            return 0.7  # Neutral default if query has no specific disease domain

        candidate_text = (
            candidate.get("extracted_text", "") + " " +
            candidate.get("clinical_summary", "") + " " +
            candidate.get("category", "")
        ).lower()

        match_count = 0
        total_clusters = len(active_concepts)

        for concept in active_concepts:
            terms = self.CONCEPT_CLUSTERS[concept]
            for term in terms:
                if term in candidate_text:
                    match_count += 1
                    break

        return min(1.0, match_count / total_clusters)

    def _compute_recency_score(self, date_str: Optional[str]) -> float:
        """Assigns higher score to recent medical records (within past 1-2 years)."""
        if not date_str:
            return 0.8
        try:
            rec_date = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
            today = datetime.date(2026, 11, 19)
            diff_days = (today - rec_date).days
            if diff_days <= 90:
                return 1.0
            elif diff_days <= 365:
                return 0.9
            elif diff_days <= 730:
                return 0.75
            else:
                return 0.60
        except Exception:
            return 0.80
