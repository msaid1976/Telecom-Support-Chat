"""
Evaluate ticket retrieval quality with top-3 recall.
Run: python eval_retrieval.py
"""
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from retriever import build_retriever

TOP_K = 3

TEST_CASES = [
    ("My mobile data stopped working after I changed from 3G to 4G.", "TK-001"),
    ("My signal keeps dropping many times each day at home.", "TK-002"),
    ("I bought a data add-on but the app still shows the old balance.", "TK-003"),
    ("I had a roaming bundle in Spain but my bill has extra roaming charges.", "TK-004"),
    ("After an Android update my phone says SIM not provisioned.", "TK-005"),
    ("My bank statement shows two identical monthly plan charges.", "TK-006"),
    ("Incoming calls go straight to voicemail even with full signal.", "TK-007"),
    ("My 4G speed test is below 1 Mbps in the city centre.", "TK-008"),
    ("My iPhone eSIM activation QR code keeps failing.", "TK-009"),
    ("The itemised bill PDF download button spins forever.", "TK-010"),
]


def main() -> None:
    retriever = build_retriever()
    hits = 0

    print(f"Evaluating ticket retrieval top-{TOP_K} recall\n")
    for index, (question, expected_ticket_id) in enumerate(TEST_CASES, start=1):
        docs = retriever.search_collection("tickets", question, k=TOP_K)
        retrieved_ids = [doc.metadata.get("ticket_id", "unknown") for doc in docs]
        passed = expected_ticket_id in retrieved_ids
        hits += int(passed)
        status = "PASS" if passed else "FAIL"
        print(f"{index:02}. {status} expected={expected_ticket_id} retrieved={retrieved_ids}")

    recall = hits / len(TEST_CASES)
    print(f"\nTop-{TOP_K} recall: {hits}/{len(TEST_CASES)} = {recall:.0%}")


if __name__ == "__main__":
    main()
