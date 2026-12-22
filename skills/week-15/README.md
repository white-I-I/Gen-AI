# Week 15 · Chroma HNSW Index & Recall vs Latency Trade-off

Embeds chunks stored in Week 14 with `sentence-transformers/all-MiniLM-L6-v2`, indexes them in Chroma (`../co-3/common/chroma_db`), and measures HNSW `Recall@10` vs query latency across `ef_search = [10, 20, 40, 80, 160, 320]`.

## Run in Terminal
```powershell
cd "c:\College_Projects\Coursework\gen AI\week-15"
python index_chroma.py
python hnsw_tradeoff.py
```

## Outputs
- `hnsw_results.csv`
- `recall_vs_latency.png`
