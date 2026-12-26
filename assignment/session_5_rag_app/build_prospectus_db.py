"""Session 5 - Tasks 1 & 2: Chunk prospectus (~300 chars, 50 overlap), persist in ChromaDB, and run retrieval check."""

import csv
from pathlib import Path
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_shared import (
    CHROMA_DIR,
    COLLECTION_NAME,
    PROSPECTUS_PATH,
    embed_texts,
    retrieve_top_k,
)

BASE_DIR = Path(__file__).resolve().parent


def build_vector_store() -> tuple[list[str], list[str], chromadb.Collection]:
    text = PROSPECTUS_PATH.read_text(encoding="utf-8").strip()
    word_count = len(text.split())
    print(f"Prospectus word count: {word_count} words")
    assert 600 <= word_count <= 800, f"Expected 600-800 words, got {word_count}"

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_text(text)
    ids = [f"chunk_{i:03d}" for i in range(len(chunks))]
    embeddings = embed_texts(chunks)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(ids=ids, documents=chunks, embeddings=embeddings)
    print(f"Stored {collection.count()} chunks in '{COLLECTION_NAME}' at {CHROMA_DIR}")
    return ids, chunks, collection


def find_expected_chunk_id(ids: list[str], chunks: list[str], gold_phrase: str) -> str:
    """Locate the deterministic chunk_id containing the paragraph's gold answer phrase."""
    phrase_lower = gold_phrase.lower()
    for cid, doc in zip(ids, chunks):
        if phrase_lower in doc.lower():
            return cid
    raise ValueError(f"Gold phrase not found in any chunk: {gold_phrase}")


def run_retrieval_check(ids: list[str], chunks: list[str], collection) -> None:
    # 8 single-paragraph questions covering sections 1-7
    qa_pairs = [
        ("Where is Apex Horizon Academy located and what is the maximum classroom cohort cap?", "214 Vidya Bhavan Lane"),
        ("What is the one-time non-refundable admission and lab kit fee?", "Rs 1,250"),
        ("What combined discount applies for 3 months upfront with a sibling enrolled?", "15 percent"),
        ("What are the timings for the Evening Batch?", "6:30 PM to 8:30 PM"),
        ("How many minutes after batch start does biometric check-in close?", "12 minutes"),
        ("Where and when do the Wednesday and Friday Doubt Clinics take place?", "Lab 202"),
        ("What are the dates for the five-day Diwali break?", "19 October to 23 October"),
        ("What percentage tuition refund is given if a student withdraws between day 8 and day 14?", "45 percent"),
    ]

    rows = []
    hits = 0
    misses = []

    for question, gold_phrase in qa_pairs:
        expected_id = find_expected_chunk_id(ids, chunks, gold_phrase)
        res = retrieve_top_k(question, collection=collection, k=3)
        top_ids = res["ids"]
        hit = expected_id in top_ids
        if hit:
            hits += 1
        else:
            misses.append((question, expected_id, top_ids, res["distances"]))

        rows.append(
            {
                "question": question,
                "top_chunk_ids": ", ".join(top_ids),
                "expected_chunk_id": expected_id,
                "hit_in_top3": "Y" if hit else "N",
            }
        )

    out_csv = BASE_DIR / "retrieval_check.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["question", "top_chunk_ids", "expected_chunk_id", "hit_in_top3"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nRetrieval Check Hit Count: {hits} / {len(qa_pairs)}")
    if misses:
        print("Misses:")
        for q, exp_id, got_ids, dists in misses:
            print(f"  - Q: {q}\n    Expected: {exp_id} | Got: {got_ids} | Distances: {dists}")
    else:
        print("No misses — all 8 expected chunks retrieved in Top 3.")
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    chunk_ids, chunk_texts, col = build_vector_store()
    run_retrieval_check(chunk_ids, chunk_texts, col)
