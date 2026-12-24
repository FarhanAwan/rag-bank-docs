"""Day 12: rag_mini.py - a whole RAG in one file: chunk -> embed -> cosine -> top-k -> prompt."""
import re
from pathlib import Path
from zlib import crc32

import numpy as np

DOC = Path(__file__).resolve().parent.parent / "data" / "policies" / "card-disputes-policy.md"
QUESTION = "I was charged twice, when do I get my money back?"
K, MIN_SCORE, MAX_WORDS, OVERLAP = 3, 0.30, 40, 10


def chunks(text):                                    # (section, chunk text) - chunks never cross a section
    out = []
    for sec in re.split(r"\n## ", text)[1:]:
        head, *lines = [ln.strip("- ") for ln in sec.splitlines() if ln.strip() and "---" not in ln]
        cur = []
        for line in lines:
            if cur and len(" ".join(cur + [line]).split()) > MAX_WORDS:
                out.append((head, "\n".join(cur)))
                cur = [cur[-1]] if len(cur[-1].split()) <= OVERLAP else []   # overlap: the last line
            cur.append(line)
        out.append((head, "\n".join(cur)))
    return out


def embedder():                                      # the real model if it is in the cache, otherwise hashing
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
        return lambda texts: m.encode(texts, normalize_embeddings=True)
    except Exception:
        print("(model not found: using the hashing embedder, which only matches words)")

        def hashed(texts):
            v = np.zeros((len(texts), 512))
            for i, t in enumerate(texts):
                for w in re.findall(r"[a-z]+", t.lower()):
                    v[i, crc32(w.encode()) % 512] += 1    # hash() changes on every run
            return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)
        return hashed


parts = chunks(DOC.read_text(encoding="utf-8"))
embed = embedder()
vectors = embed([f"{head}: {text}" for head, text in parts])        # ingestion: done once
q = embed([QUESTION])[0]                                             # the question: same model
scores = vectors @ q                                                 # unit vectors: dot = cosine
top = [i for i in np.argsort(-scores)[:K] if scores[i] >= MIN_SCORE]
print(f"{len(parts)} chunks, {vectors.shape[1]} numbers each. Question: {QUESTION}\n")
for i in np.argsort(-scores):
    mark = "TOP" if i in top else "   "
    print(f"{mark} {scores[i]:.3f}  §{parts[i][0][:22]:22} {parts[i][1][:60]!r}")
sources = "\n\n".join(f"[S{n}] {parts[i][0]}\n{parts[i][1]}" for n, i in enumerate(top, 1))
print("\nPROMPT:\nAnswer only from the sources and cite them like [S1]. If they do not answer, "
      f"say 'Not found in the documents.'\n\n{sources}\n\nQuestion: {QUESTION}")
