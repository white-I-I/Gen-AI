# Week 13 · Embeddings Lab: TF-IDF vs BM25 vs Sentence-Transformers

Three search methods answer the same 15 questions over 15 DSA notes.

## Files
| File | What it is |
| --- | --- |
| `corpus.json` | 15 short DSA notes (stacks, queues, heaps, hashing, ...) |
| `queries.json` | 15 test questions, each with its correct note and a type |
| `compare.py` | Runs TF-IDF, BM25 and a multilingual sentence-transformer |
| `requirements.txt` | Packages required |

## Run in Terminal
```powershell
cd "c:\College_Projects\Coursework\gen AI\week-13"
python compare.py
```

## Outputs
- Console breakdown of Top-1, Top-3, and per-type accuracy (`keyword`, `paraphrase`, `multilingual`)
- `results.csv`
- `accuracy.png`
