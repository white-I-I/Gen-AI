"""Week 14 (Exp 14) - Ingestion pipeline.

Load HR PDFs -> clean -> add metadata -> chunk with overlap -> store in MongoDB (or local JSON fallback).

Run:
    python ingest.py
    python explore_mongo.py
"""
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
COMMON_DIR = next(
    (p for p in (EXP_DIR / "common", EXP_DIR.parent / "co-3" / "common") if p.exists()),
    EXP_DIR / "common",
)
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from config import CHUNKS_COLLECTION, DOCS_DIR, get_db, get_settings
from text_utils import chunk_text, clean, load_pages


def run_ingestion() -> dict:
    """Load HR PDFs, clean, chunk with overlap, and upsert into MongoDB."""
    settings = get_settings()
    chunk_size = settings["chunk_size"]
    chunk_overlap = settings["chunk_overlap"]

    # STEP 1: LOAD - read every PDF page by page
    pages = load_pages(DOCS_DIR)
    n_files = len(set(p["file"] for p in pages))
    print(f"STEP 1  Loaded {len(pages)} pages from {n_files} PDF files")

    # STEP 2: CLEAN - show the difference on the first page
    first = pages[0]
    cleaned_first = clean(first["raw_text"])
    print("\nSTEP 2  Cleaning example (first page)")
    print("  RAW  :", repr(first["raw_text"][:90]), f"... ({len(first['raw_text'])} characters)")
    print("  CLEAN:", cleaned_first[:90], f"... ({len(cleaned_first)} characters)")

    # STEP 3 + 4: CHUNK WITH OVERLAP and ADD METADATA
    records = []
    for p in pages:
        text = clean(p["raw_text"])
        for i, chunk in enumerate(chunk_text(text, chunk_size, chunk_overlap)):
            records.append({
                "_id": f"{p['doc_id']}_p{p['page']}_c{i}",
                "doc_id": p["doc_id"],
                "title": p["title"],
                "source": p["file"],
                "page": p["page"],
                "chunk_index": i,
                "text": chunk,
                "n_chars": len(chunk),
                "hash": hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
                "version": 1,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "created_at": datetime.now(timezone.utc),
            })
    print(f"\nSTEP 3  Chunk size = {chunk_size} characters, overlap = {chunk_overlap}  ->  {len(records)} chunks")

    two = [r for r in records if r["chunk_index"] in (0, 1)][:2]
    if len(two) == 2 and two[0]["page"] == two[1]["page"]:
        print("  End of chunk 0  : ...", two[0]["text"][-80:])
        print("  Start of chunk 1:", two[1]["text"][:80], "...")

    # STEP 5: STORE IN MONGODB (system of record)
    db = get_db()
    col = db[CHUNKS_COLLECTION]
    col.create_index("doc_id")
    col.create_index("hash")

    added = updated = unchanged = 0
    for r in records:
        old = col.find_one({"_id": r["_id"]}, {"hash": 1})
        if old and old["hash"] == r["hash"]:
            unchanged += 1
            continue
        col.replace_one({"_id": r["_id"]}, r, upsert=True)
        if old:
            updated += 1
        else:
            added += 1

    removed = col.delete_many({"_id": {"$nin": [r["_id"] for r in records]}}).deleted_count
    total = col.count_documents({})

    print(
        f"\nSTEP 5  MongoDB '{db.name}.{CHUNKS_COLLECTION}':  added {added}, updated {updated}, "
        f"unchanged {unchanged}, removed {removed}"
    )
    print(f"        Total chunks stored: {total}")

    sample = col.find_one({}, {"text": 0})
    if sample:
        print("\nOne stored record (text hidden):")
        for key, value in sample.items():
            print(f"  {key:14}: {value}")

    return {
        "pages": len(pages),
        "files": n_files,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "added": added,
        "updated": updated,
        "unchanged": unchanged,
        "removed": removed,
        "total": total,
    }


if __name__ == "__main__":
    run_ingestion()
