from src.retrieval.unified_search_engine import UnifiedMultimodalSearchEngine

def main():
    se = UnifiedMultimodalSearchEngine()
    query = "kidney function related reports creatinine and renal ultrasound"
    print(f"Executing Query: '{query}'")
    res = se.search(query, top_k=5)
    print(f"Total Results: {res['total_results']}")
    print(f"Latency: {res['latency']}")
    print("-" * 60)
    for i, r in enumerate(res['results'], 1):
        print(f"Rank {i}: [{r['modality']}] {r['record_id']}")
        print(f"   Patient: {r['patient_name']} ({r['patient_id']})")
        print(f"   Clinical Score: {r.get('clinical_score')} | Hybrid Score: {r.get('hybrid_score')}")
        print(f"   Summary: {r['clinical_summary']}")
        print("-" * 60)

if __name__ == "__main__":
    main()
