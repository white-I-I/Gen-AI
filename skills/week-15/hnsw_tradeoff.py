"""Week 15 (Exp 15 Part B) - HNSW recall against latency in Chroma.

Part 1 benchmarks real HR chunk vectors from Chroma.
Part 2 benchmarks 20,000 synthetic 384-D vectors across ef_search values.

Run:   python hnsw_tradeoff.py      (Part 1 needs index_chroma.py done first)
Saves: hnsw_results.csv, recall_vs_latency.png
"""
import csv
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import CHROMA_COLLECTION, CHROMA_DIR

K = 10
EF_VALUES = [10, 20, 40, 80, 160, 320]


def exact_top_k(queries, vectors, k):
    """Exact search: dot product with every vector (vectors are normalised, so dot = cosine)."""
    scores = queries @ vectors.T
    return [set(np.argsort(-row)[:k]) for row in scores]


def measure(client, vectors, queries, ef, name):
    """Build a Chroma HNSW collection with this ef_search, then return (recall, ms per query)."""
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine", "max_neighbors": 16, "ef_construction": 100, "ef_search": ef}},
    )
    for start in range(0, len(vectors), 4000):
        block = vectors[start : start + 4000]
        col.add(ids=[str(i) for i in range(start, start + len(block))], embeddings=block.tolist())

    t0 = time.perf_counter()
    res = col.query(query_embeddings=queries.tolist(), n_results=K)
    ms_per_query = (time.perf_counter() - t0) * 1000 / len(queries)

    truth = exact_top_k(queries, vectors, K)
    found = [set(int(i) for i in ids) for ids in res["ids"]]
    recall = float(np.mean([len(f & t) / K for f, t in zip(found, truth)]))
    client.delete_collection(name)
    return recall, ms_per_query


def run_benchmark(client, title, vectors, queries):
    """Measure exact vs HNSW search across EF_VALUES and return summary rows."""
    print(f"\n{title}: {len(vectors)} vectors, {len(queries)} queries, Recall@{K}")
    t0 = time.perf_counter()
    exact_top_k(queries, vectors, K)
    exact_ms = (time.perf_counter() - t0) * 1000 / len(queries)
    print(f"  Exact search (numpy):  recall 1.000   {exact_ms:.3f} ms/query")
    rows = []
    for ef in EF_VALUES:
        recall, ms = measure(client, vectors, queries, ef, "tradeoff")
        rows.append({"ef_search": ef, "recall_at_10": round(recall, 3), "ms_per_query": round(ms, 3)})
        print(f"  HNSW ef_search={ef:<4}   recall {recall:.3f}   {ms:.3f} ms/query")
    return rows, exact_ms


def run_tradeoff(output_dir: Path = EXP_DIR) -> dict:
    """Run Part 1 (real HR chunks) and Part 2 (20k synthetic vectors), saving CSV and chart."""
    client = chromadb.EphemeralClient()

    hr = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(CHROMA_COLLECTION)
    hr_vectors = np.array(hr.get(include=["embeddings"])["embeddings"], dtype=np.float32)
    rng = np.random.default_rng(0)
    hr_queries = hr_vectors[rng.choice(len(hr_vectors), min(30, len(hr_vectors)), replace=False)]
    hr_queries = hr_queries + rng.normal(0, 0.05, hr_queries.shape).astype(np.float32)
    hr_queries /= np.linalg.norm(hr_queries, axis=1, keepdims=True)
    hr_rows, _ = run_benchmark(client, "PART 1  HR chunks", hr_vectors, hr_queries)
    print("  -> With only a few hundred vectors, HNSW finds everything: no trade-off yet.")

    big = rng.normal(size=(20000, 384)).astype(np.float32)
    big /= np.linalg.norm(big, axis=1, keepdims=True)
    big_queries = rng.normal(size=(200, 384)).astype(np.float32)
    big_queries /= np.linalg.norm(big_queries, axis=1, keepdims=True)
    rows, exact_ms = run_benchmark(client, "PART 2  Large synthetic index", big, big_queries)
    print(
        f"  -> Exact search time grows in direct proportion to the number of vectors:\n"
        f"     at 10 million vectors it would take about {exact_ms * 500:.0f} ms per query,\n"
        f"     while HNSW grows only slowly. That is why vector stores use HNSW / IVF."
    )

    csv_path = output_dir / "hnsw_results.csv"
    png_path = output_dir / "recall_vs_latency.png"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    x = [r["ms_per_query"] for r in rows]
    y = [r["recall_at_10"] for r in rows]
    plt.figure(figsize=(7, 4.5))
    plt.plot(x, y, "o-", color="#C00000", linewidth=2, label="Chroma HNSW")
    for r in rows:
        plt.annotate(
            f"ef={r['ef_search']}",
            (r["ms_per_query"], r["recall_at_10"]),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=9,
        )
    plt.axvline(exact_ms, linestyle="--", color="gray", label=f"Exact search ({exact_ms:.2f} ms)")
    plt.xlabel("Latency (ms per query)")
    plt.ylabel("Recall@10")
    plt.title("HNSW recall vs latency (20,000 vectors)")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()
    print(f"\nSaved {csv_path.name} and {png_path.name}")
    return {"hr_rows": hr_rows, "synthetic_rows": rows, "exact_ms": round(exact_ms, 3)}


if __name__ == "__main__":
    run_tradeoff()
