"""Week 14 (Exp 14) - Explore the system of record (run after ingest.py).

Demonstrates aggregation, metadata filtering, regex keyword search, and version updates.

Run:   python explore_mongo.py
"""
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
COMMON_DIR = next(
    (p for p in (EXP_DIR / "common", EXP_DIR.parent / "co-3" / "common") if p.exists()),
    EXP_DIR / "common",
)
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from config import CHUNKS_COLLECTION, get_db


def run_explore() -> dict:
    """Demonstrate aggregation, metadata filtering, regex search, and version updates."""
    col = get_db()[CHUNKS_COLLECTION]

    print("1. Chunks per document")
    doc_counts = list(col.aggregate([{"$group": {"_id": "$title", "chunks": {"$sum": 1}}}, {"$sort": {"_id": 1}}]))
    for row in doc_counts:
        print(f"   {row['chunks']:3}  {row['_id']}")

    print("\n2. Leave policy, page 2")
    leave_p2 = list(col.find({"doc_id": "doc07_leave", "page": 2}, {"text": 1}).limit(3))
    for c in leave_p2:
        print(f"   {c['_id']}: {c['text'][:80]}...")

    print("\n3. Chunks that mention 'parental'")
    parental_hits = list(col.find({"text": {"$regex": "parental", "$options": "i"}}, {"title": 1, "page": 1}))
    for c in parental_hits:
        print(f"   {c['_id']}  ({c['title']}, page {c['page']})")

    result = col.update_many({"doc_id": "doc07_leave"}, {"$set": {"version": 2}})
    versions = {
        r["_id"]: r["n"]
        for r in col.aggregate([
            {"$match": {"doc_id": "doc07_leave"}},
            {"$group": {"_id": "$version", "n": {"$sum": 1}}},
        ])
    }
    print(f"\n4. Policy update: {result.modified_count} Leave-policy chunks now have version 2")
    print("   Leave chunks by version:", versions)
    col.update_many({"doc_id": "doc07_leave"}, {"$set": {"version": 1}})

    return {
        "doc_count": len(doc_counts),
        "leave_p2_shown": len(leave_p2),
        "parental_hits": len(parental_hits),
        "leave_updated": result.modified_count,
    }


if __name__ == "__main__":
    run_explore()
