# Week 14 · Ingestion Pipeline (MongoDB System of Record)

Loads the 10 HR PDFs from `../co-3/common/documents/`, cleans PDF extraction artifacts, chunks per page with overlap, hashes each chunk for idempotency, and stores them in MongoDB (or `../co-3/common/local_mongo_store.json` when `MONGO_BACKEND=auto` and MongoDB is offline).

## Run in Terminal
```powershell
cd "c:\College_Projects\Coursework\gen AI\week-14"
python ingest.py
python ingest.py          # second run confirms idempotency (added 0, unchanged N)
python explore_mongo.py
```
