"""Week 15 (Exp 15 Part A) - Index the chunk embeddings in Chroma.

MongoDB chunks -> sentence-transformers -> vectors -> Chroma (HNSW index)
Chroma stores only chunk id + vector + small metadata (doc_id, page).
Full text stays in MongoDB (the system of record).

Run:   python index_chroma.py      (needs Week 14 ingest.py done first)
"""
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
COMMON_DIR = next(
    (p for p in (EXP_DIR / "common", EXP_DIR.parent / "co-3" / "common") if p.exists()),
    EXP_DIR / "common",
)
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_COLLECTION, CHROMA_DIR, CHUNKS_COLLECTION, EMBED_MODEL, get_db, get_settings


def run_indexing(question: str = "How many sick days do I get per year?") -> dict:
    """Read chunks from MongoDB, embed them, persist to Chroma HNSW, and test a query."""
    top_k = get_settings()["k"]

    mongo = get_db()[CHUNKS_COLLECTION]
    chunks = list(mongo.find({}, {"text": 1, "doc_id": 1, "page": 1}).sort("_id", 1))
    if not chunks:
        raise SystemExit("No chunks in MongoDB. Run Week 14 (ingest.py) first.")
    print(f"STEP 1  Read {len(chunks)} chunks from MongoDB")

    model = SentenceTransformer(EMBED_MODEL)
    t0 = time.time()
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True)
    elapsed = time.time() - t0
    print(f"STEP 2  Embedded {vectors.shape[0]} chunks -> {vectors.shape[1]} numbers each ({elapsed:.1f} s)")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        name=CHROMA_COLLECTION,
        configuration={
            "hnsw": {"space": "cosine", "max_neighbors": 16, "ef_construction": 100, "ef_search": 50}
        },
    )
    collection.add(
        ids=[c["_id"] for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[{"doc_id": c["doc_id"], "page": c["page"]} for c in chunks],
    )
    count = collection.count()
    print(f"STEP 3  Chroma collection '{CHROMA_COLLECTION}' now holds {count} vectors (saved in {CHROMA_DIR})")

    q_vec = model.encode(question, normalize_embeddings=True)
    result = collection.query(query_embeddings=[q_vec.tolist()], n_results=top_k)

    print(f"\nSTEP 4  Test question: {question}")
    hits = []
    for rank, (cid, dist) in enumerate(zip(result["ids"][0], result["distances"][0]), start=1):
        doc = mongo.find_one({"_id": cid})
        similarity = round(1 - dist, 3)
        print(f"  {rank}. score {similarity:.3f} | {doc['title']}, page {doc['page']}")
        print(f"     {doc['text'][:110]}...")
        hits.append({"rank": rank, "chunk_id": cid, "score": similarity, "title": doc["title"], "page": doc["page"]})

    return {"indexed_vectors": count, "embedding_dim": int(vectors.shape[1]), "test_hits": hits}


if __name__ == "__main__":
    run_indexing()
