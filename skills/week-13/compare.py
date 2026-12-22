"""Week 13 (Exp 13) - Embeddings lab: TF-IDF vs BM25 vs Sentence-Transformers.

Compares sparse lexical matching (TF-IDF, BM25) against multilingual dense
embeddings across keyword, paraphrase, and multilingual DSA queries.

Run:   python compare.py
Reads: corpus.json, queries.json (in the same folder)
Saves: results.csv, accuracy.png
"""
import csv
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

EXP_DIR = Path(__file__).resolve().parent
_COMMON_DIR = next(
    (p for p in (EXP_DIR / "common", EXP_DIR.parent / "co-3" / "common") if p.exists()),
    None,
)
if _COMMON_DIR is not None and str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
try:
    from config import configure_hf_hub
    configure_hf_hub()
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DENSE_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
METHODS = ("TF-IDF", "BM25", "Dense")


def words(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words: 'Stack, LIFO!' -> ['stack', 'lifo']."""
    return re.findall(r"\w+", text.lower())


def best_note(scores, ids: list[str]) -> str:
    """Return the id of the highest-scoring note, or '(no match)' if all scores <= 0."""
    score_list = list(scores)
    if not score_list:
        return "(no match)"
    best_idx = max(range(len(score_list)), key=lambda i: score_list[i])
    return ids[best_idx] if score_list[best_idx] > 0 else "(no match)"


def top_k_notes(scores, ids: list[str], k: int = 3) -> list[str]:
    """Return up to k note ids ordered by descending score, excluding non-positive matches."""
    ranked = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    return [ids[i] for i in ranked[:k] if scores[i] > 0]


def evaluate_methods(notes, queries, score_fn, methods=METHODS, top_k: int = 3) -> dict:
    """Evaluate retrieval methods across queries and compute Top-1, Top-k, and per-type metrics."""
    ids = [n["id"] for n in notes]
    rows = []
    summary = {
        m: {"top1_correct": 0, "top3_correct": 0, "total": len(queries), "top1_acc": 0.0, "top3_acc": 0.0}
        for m in methods
    }
    by_type: dict[str, dict[str, dict[str, int]]] = {}

    for q in queries:
        q_type = q.get("type", "unknown")
        if q_type not in by_type:
            by_type[q_type] = {m: {"top1_correct": 0, "total": 0} for m in methods}

        row = {"query": q["query"], "answer": q["answer"], "type": q_type}
        for m in methods:
            scores = [float(s) for s in score_fn(m, q["query"])]
            top1 = best_note(scores, ids)
            topk = top_k_notes(scores, ids, k=top_k)
            top1_ok = top1 == q["answer"]
            top3_ok = q["answer"] in topk
            top1_score = round(max(scores), 4) if scores else 0.0

            row[f"{m}_top1"] = top1
            row[f"{m}_top3"] = "|".join(topk) if topk else "(no match)"
            row[f"{m}_top1_ok"] = top1_ok
            row[f"{m}_top3_ok"] = top3_ok
            row[f"{m}_top1_score"] = top1_score

            summary[m]["top1_correct"] += int(top1_ok)
            summary[m]["top3_correct"] += int(top3_ok)
            by_type[q_type][m]["top1_correct"] += int(top1_ok)
            by_type[q_type][m]["total"] += 1

        rows.append(row)

    n = len(queries) or 1
    for m in methods:
        summary[m]["top1_acc"] = round(summary[m]["top1_correct"] / n, 3)
        summary[m]["top3_acc"] = round(summary[m]["top3_correct"] / n, 3)

    return {"rows": rows, "summary": summary, "by_type": by_type}


def save_results_csv(rows: list[dict], methods, path: Path) -> None:
    """Write per-question comparison results to CSV."""
    if not rows:
        return
    fieldnames = ["query", "answer", "type"]
    for m in methods:
        fieldnames.extend([f"{m}_top1", f"{m}_top3", f"{m}_top1_ok", f"{m}_top3_ok", f"{m}_top1_score"])
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_accuracy_chart(summary: dict, by_type: dict, path: Path) -> None:
    """Plot Top-1 vs Top-3 accuracy and Top-1 breakdown by query type."""
    methods = list(summary.keys())
    top1_pct = [summary[m]["top1_acc"] * 100 for m in methods]
    top3_pct = [summary[m]["top3_acc"] * 100 for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    x = np.arange(len(methods))
    width = 0.35
    b1 = ax1.bar(x - width / 2, top1_pct, width, label="Top-1", color="#002060")
    b2 = ax1.bar(x + width / 2, top3_pct, width, label="Top-3", color="#C00000")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("Overall Retrieval Accuracy (Top-1 vs Top-3)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.0f}%",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )

    q_types = list(by_type.keys())
    xt = np.arange(len(q_types))
    bar_w = 0.25
    colors = ["#4472C4", "#ED7D31", "#2E75B6"]
    for idx, m in enumerate(methods):
        vals = [
            (by_type[qt][m]["top1_correct"] / by_type[qt][m]["total"] * 100)
            if by_type[qt][m]["total"] else 0.0
            for qt in q_types
        ]
        offset = (idx - (len(methods) - 1) / 2) * bar_w
        bars = ax2.bar(xt + offset, vals, bar_w, label=m, color=colors[idx % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.0f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=7,
            )

    ax2.set_xticks(xt)
    ax2.set_xticklabels(q_types)
    ax2.set_ylabel("Top-1 Accuracy (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title("Top-1 Accuracy by Question Type")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def build_scorers(notes: list[dict], model_name: str = DENSE_MODEL_NAME):
    """Prepare TF-IDF, BM25, and dense sentence-transformer scorers once."""
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    texts = [f"{n['title']}. {n['text']}" for n in notes]
    tfidf = TfidfVectorizer()
    note_tfidf = tfidf.fit_transform(texts)
    bm25 = BM25Okapi([words(t) for t in texts])

    model = SentenceTransformer(model_name)
    note_vecs = model.encode(texts, normalize_embeddings=True)

    def score_fn(method: str, question: str):
        if method == "TF-IDF":
            return cosine_similarity(tfidf.transform([question]), note_tfidf)[0]
        if method == "BM25":
            return bm25.get_scores(words(question))
        q_vec = model.encode(question, normalize_embeddings=True)
        return note_vecs @ q_vec

    return score_fn


def print_report(report: dict, methods=METHODS) -> None:
    """Print per-question results, overall score table, and per-type breakdown."""
    print("=== 1. Per-question Top-1 results ===")
    for r in report["rows"]:
        parts = []
        for m in methods:
            mark = "OK" if r[f"{m}_top1_ok"] else "--"
            parts.append(f"{m}: {r[f'{m}_top1']:<14} {mark}")
        print(f"[{r['type']:<12}] {r['query']} (ans: {r['answer']})")
        print("   " + " | ".join(parts))

    total = len(report["rows"])
    print(f"\n=== 2. Score table (out of {total}) ===")
    print(f"{'Method':<10} {'Top-1':>8} {'Top-3':>8}")
    for m in methods:
        s = report["summary"][m]
        print(f"{m:<10} {s['top1_correct']:>5}/{total:<2} {s['top3_correct']:>5}/{total:<2}")

    print("\n=== 3. Top-1 correct by question type ===")
    header = f"{'Type':<14} " + " ".join(f"{m:>10}" for m in methods)
    print(header)
    for qt, m_stats in report["by_type"].items():
        cols = [f"{m_stats[m]['top1_correct']}/{m_stats[m]['total']}" for m in methods]
        print(f"{qt:<14} " + " ".join(f"{c:>10}" for c in cols))


def run_experiment(output_dir: Path = EXP_DIR) -> dict:
    """Run Week 13 end-to-end and write results.csv and accuracy.png."""
    notes = json.loads((output_dir / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((output_dir / "queries.json").read_text(encoding="utf-8"))
    score_fn = build_scorers(notes)
    report = evaluate_methods(notes, queries, score_fn, methods=METHODS, top_k=3)
    print_report(report, methods=METHODS)

    csv_path = output_dir / "results.csv"
    png_path = output_dir / "accuracy.png"
    save_results_csv(report["rows"], METHODS, csv_path)
    save_accuracy_chart(report["summary"], report["by_type"], png_path)
    print(f"\nSaved {csv_path.name} and {png_path.name}")
    return report


if __name__ == "__main__":
    run_experiment()
