"""Compare retrieval settings on the sample test set. Needs no API key."""
import csv

import rag

model = rag.load_embedder()
with open("test_questions.csv") as f:
    tests = list(csv.DictReader(f))

print("size  k  page_hit_rate  lowest_answerable  highest_unanswerable")
for size in (300, 800):
    chunks = rag.make_chunks([("sample.pdf", "sample.pdf")], size, size // 5)
    index = rag.build_index(model, chunks)
    for k in (1, 3):
        hit, good, bad = [], [], []
        for t in tests:
            results = rag.search(model, index, chunks, t["question"], k)
            if t["page"]:
                hit.append(int(t["page"]) in [r["page"] for r in results])
                good.append(results[0]["score"])
            else:
                bad.append(results[0]["score"])
        print(f"{size:<5} {k:<2} {sum(hit) / len(hit):<14.0%} "
              f"{min(good):<18.2f} {max(bad):.2f}")
