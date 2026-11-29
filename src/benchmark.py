from rag_engine import run_rag_query
from cag_engine import run_cag_query
from kag_engine import run_kag_query

SCENARIOS = [
    "What is the maximum single-day wire transfer limit for a Tier-2 KYB business account?",
    "Was Merchant M-409 flagged for a chargeback spike in the last 10 minutes?",
    "Does Vendor V-91 share an indirect beneficial owner with OFAC-sanctioned Kestrel Holdings?",
    "What is Veltrix Clearing's annual employee gym reimbursement?"
]

if __name__ == "__main__":
    for idx, q in enumerate(SCENARIOS, 1):
        print(f"\n=== SCENARIO {idx}: {q} ===")
        print("[RAG]:", run_rag_query(q))
        print("[CAG]:", run_cag_query(q))
        print("[KAG]:", run_kag_query(q))
