"""Day 13: tune the context limits (threshold, max sources, token budget, MMR) on the 7 questions.

    python scripts/tune_context.py               # hashing + MiniLM (if cached) -> results/day13-tuning.md
    python scripts/tune_context.py --no-model    # hashing embedder only (fast, no model)

Questions: the 7 of Day 12 (one fact each; one has no answer) + 2 two-part questions whose
answer needs TWO sections (from different documents). For every setting and question we build
the context exactly as the pipeline would and check:
    correct   every part of the question has an expected section IN the context;
              "capital of France": the context is EMPTY (the bot will say "not found")
    top       the expected section is source rank 1
    sources   how many sources went into the prompt (fewer = less noise)
    tokens    source tokens and total input tokens per question (cost and latency)
Retrieval runs once per question (top 8 candidates); only the context step is repeated, so a
few hundred settings take seconds. Seven questions is a smoke test, not an evaluation: the
point is to SEE the trade-offs. Day 14 adds a proper evaluation set.
"""
import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_retrieval import QUESTIONS  # noqa: E402
from rag_bank_docs import load_documents  # noqa: E402
from rag_bank_docs.context_builder import ContextSettings, build_context, search_query  # noqa: E402
from rag_bank_docs.embedder import HashingEmbedder, make_embedder  # noqa: E402
from rag_bank_docs.retriever import Retriever  # noqa: E402
from rag_bank_docs.vector_store import MemoryStore  # noqa: E402

GRID = {
    "hash": {"min_score": [0.10, 0.15, 0.20, 0.25]},
    "st": {"min_score": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]},
}
MAX_SOURCES = [1, 2, 3, 5]
BUDGETS = [100, 200, 350, 600]
MMR = [None, 0.7, 0.5]

# (question, parts): each part is a list of sections that answer it; ALL parts must be covered
TWO_PART = [
    ("A customer's card dispute was rejected. Can they escalate it, and who handles it at Level 2?",
     [["POL-CARD-007 §6"], ["POL-CX-002 §4"]]),
    ("How much does a cheque book cost, and does a standard savings account get one?",
     [["SOC-RET-2026H2 §3"], ["PRO-KYC-003 §3"]]),
]
CASES = [(q, [exp] if exp else []) for q, exp in QUESTIONS] + TWO_PART
N = len(CASES)


class CachedEmbedder:
    """Same vectors, computed once: the tuning loop embeds the same texts many times."""

    def __init__(self, inner):
        self.inner, self.cache = inner, {}
        self.name, self.dim, self.kind = inner.name, inner.dim, inner.kind
        self.default_min_score = inner.default_min_score

    def embed(self, texts):
        missing = [t for t in texts if t not in self.cache]
        if missing:
            for t, v in zip(missing, self.inner.embed(missing)):
                self.cache[t] = v
        import numpy as np
        return np.vstack([self.cache[t] for t in texts])


def evaluate(embedder, candidates, settings):
    """Run the context builder for all questions with one setting; return the summary row."""
    correct = top = n_src = src_tok = total_tok = 0
    misses = []
    for (q, parts), hits in zip(CASES, candidates):
        pack = build_context(q, hits, embedder, settings)
        cites = [f"{s.doc_id} §{s.section}" for s in pack.sources]
        ranked = [f"{s.doc_id} §{s.section}" for s in sorted(pack.sources, key=lambda s: s.rank)]
        ok = (not cites) if not parts else all(any(c in part for c in cites) for part in parts)
        correct += ok
        top += (bool(parts) and bool(ranked) and any(ranked[0] in part for part in parts)
                or (not parts and not cites))
        if not ok:
            misses.append(q[:28] + "...")
        n_src += len(pack.sources)
        src_tok += pack.tokens["sources"]
        total_tok += pack.tokens["total_input"]
    n = N
    return {"correct": correct, "top": top, "sources": n_src / n, "src_tok": src_tok / n,
            "total_tok": total_tok / n, "misses": misses}


def fmt(s):
    return "off" if s is None else f"{s:g}"


def row(label, r):
    return (f"| {label} | {r['correct']}/{N} | {r['top']}/{N} | {r['sources']:.1f} | {r['src_tok']:.0f} | "
            f"{r['total_tok']:.0f} | {', '.join(r['misses']) or '-'} |")


HEAD = ["| Setting | Correct context | Expected at rank 1 | Sources / q | Source tokens / q | "
        "Input tokens / q | Misses |", "|---|---|---|---|---|---|---|"]


def tune(name, embedder, docs, kind):
    emb = CachedEmbedder(embedder)
    retriever = Retriever(emb, MemoryStore(), 40, 10)
    retriever.sync(docs)
    candidates = [retriever.retrieve(search_query(q), k=8, min_score=-1.0) for q, _ in CASES]
    default = ContextSettings()
    base = evaluate(emb, candidates, default)
    lines = [f"## {name}", "", f"Default: threshold {emb.default_min_score:g}, max_sources "
             f"{default.max_sources}, max_context_tokens {default.max_context_tokens}, MMR lambda "
             f"{default.mmr_lambda}, sections merged, edge ordering.", ""]
    lines += ["### One knob at a time (the rest at the default)", ""] + HEAD + [row("**default**", base)]
    sweeps = [("threshold", "min_score", GRID[kind]["min_score"]), ("max_sources", "max_sources", MAX_SOURCES),
              ("max_context_tokens", "max_context_tokens", BUDGETS), ("MMR lambda", "mmr_lambda", MMR)]
    for label, key, values in sweeps:
        for v in values:
            s = ContextSettings(**{key: v})
            lines.append(row(f"{label} {fmt(v)}", evaluate(emb, candidates, s)))
    lines.append(row("no merge, no MMR, rank order (Day 12 style)",
                     evaluate(emb, candidates, ContextSettings(merge_sections=False, mmr_lambda=None,
                                                               order="rank"))))
    results = []
    for ms, mx, bud, lam in itertools.product(GRID[kind]["min_score"], MAX_SOURCES, BUDGETS, MMR):
        s = ContextSettings(min_score=ms, max_sources=mx, max_context_tokens=bud, mmr_lambda=lam)
        results.append(((ms, mx, bud, lam), evaluate(emb, candidates, s)))
    results.sort(key=lambda x: (-x[1]["correct"], -x[1]["top"], x[1]["total_tok"]))
    lines += ["", f"### Grid search: {len(results)} settings, best 8 (most correct, then rank 1, "
              "then fewest tokens)", ""] + HEAD
    for (ms, mx, bud, lam), r in results[:8]:
        lines.append(row(f"threshold {ms:g}, sources {mx}, budget {bud}, MMR {fmt(lam)}", r))
    best = results[0]
    lines += ["", f"Best: threshold {best[0][0]:g}, max_sources {best[0][1]}, budget {best[0][2]}, "
              f"MMR {fmt(best[0][3])} -> {best[1]['correct']}/{N} correct with "
              f"{best[1]['total_tok']:.0f} input tokens per question (default: {base['correct']}/{N}, "
              f"{base['total_tok']:.0f}).", ""]
    return lines, base, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "day13-tuning.md"))
    args = ap.parse_args()
    docs = load_documents(ROOT / "data" / "policies")
    runs = [("Hashing embedder (offline fallback)", HashingEmbedder(), "hash")]
    if not args.no_model:
        emb = make_embedder("auto", verbose=False)
        if emb.kind == "st":
            runs.append((emb.name, emb, "st"))
    out = ["# Day 13: context tuning", "",
           f"Generated by `scripts/tune_context.py`. {N} questions (Day 12's 7: six one-fact, one with no "
           "answer; plus 2 two-part questions that need two sections), top 8 candidates "
           "per question, 40-word chunks with 10 words overlap. Tokens are estimates (4 characters = 1 "
           "token); the system prompt is ~150 tokens of every input. \"Correct context\" = every part "
           "of the question has an expected section in the prompt, or the prompt is empty for the "
           "question the documents cannot answer. It measures retrieval + context building, not the answer itself.", ""]
    for name, emb, kind in runs:
        lines, _, _ = tune(name, emb, docs, kind)
        out += lines
    text = "\n".join(out) + "\n"
    print(text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"written: {Path(args.out).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
