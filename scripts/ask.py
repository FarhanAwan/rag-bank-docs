"""Day 12-13: ask the policy documents a question and get an answer with its sources.

    python scripts/ask.py "How much is the SMS alert fee?"
    python scripts/ask.py "I was charged twice, when do I get my money back?" --show-prompt
    python scripts/ask.py "I was charged twice, when do I get my money back?" --agentic
    python scripts/ask.py "What is the fee for SMS alerts?" --public-only        # customer bot view
    python scripts/ask.py --sync-only                                            # (re)index only
    python scripts/ask.py "..." --embedder hash --store memory                   # no model, no disk
    python scripts/ask.py "..." --show-context --audit audit.json                # Day 13: steps + audit
    python scripts/ask.py "..." --max-sources 2 --max-context-tokens 200 --mmr 0.5

Pipeline: load -> (audience filter) -> chunk -> embed -> vector store (Chroma, persisted in
index/chroma) -> redact + embed question -> top candidates by cosine -> context builder (Day 13:
threshold, merge, MMR, token budget, ordering, <source> blocks) -> answer -> [1] [2] citations.
The index is synced on every run: changed or removed documents are re-indexed, the rest reused.

Embedder: the real model (all-MiniLM-L6-v2) when it is in the local Hugging Face cache, else
an offline hashing embedder. Generator: LLM_PROVIDER=ollama|claude (see src/rag_bank_docs/llm.py);
when none is reachable, an extractive answer (quoted lines + sources, no LLM).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rag_bank_docs import load_documents  # noqa: E402
from rag_bank_docs.agentic import AgenticRAG  # noqa: E402
from rag_bank_docs.context_builder import ContextSettings  # noqa: E402
from rag_bank_docs.embedder import make_embedder  # noqa: E402
from rag_bank_docs.llm import make_llm  # noqa: E402
from rag_bank_docs.pipeline import RagPipeline  # noqa: E402
from rag_bank_docs.retriever import Retriever  # noqa: E402
from rag_bank_docs.vector_store import make_store  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("question", nargs="*", help="the question (quotes optional)")
    ap.add_argument("--data", default=str(ROOT / "data" / "policies"))
    ap.add_argument("--embedder", default="auto", choices=["auto", "st", "hash"])
    ap.add_argument("--store", default="chroma", choices=["chroma", "memory", "faiss"])
    ap.add_argument("--index-dir", default=str(ROOT / "index" / "chroma"))
    ap.add_argument("--k", type=int, default=3, help="--agentic: chunks per search")
    ap.add_argument("--min-score", type=float, default=None, help="drop chunks below this cosine")
    ap.add_argument("--fetch-k", type=int, default=8, help="candidates fetched before context building")
    ap.add_argument("--max-sources", type=int, default=3, help="sources allowed into the prompt")
    ap.add_argument("--max-context-tokens", type=int, default=350, help="token budget for the sources")
    ap.add_argument("--mmr", type=float, default=0.7, help="MMR lambda (1 = relevance only, <0 = off)")
    ap.add_argument("--show-context", action="store_true", help="print the context-building steps")
    ap.add_argument("--audit", help="write the context manifest (audit record) to this JSON file")
    ap.add_argument("--chunk-words", type=int, default=40, help="max words per chunk (0 = one per section)")
    ap.add_argument("--overlap", type=int, default=10, help="words shared by neighbouring chunks")
    ap.add_argument("--public-only", action="store_true", help="customer-facing: Public documents only")
    ap.add_argument("--agentic", action="store_true", help="let the agent decide, rewrite and search again")
    ap.add_argument("--show-prompt", action="store_true", help="print the exact messages for the LLM")
    ap.add_argument("--sync-only", action="store_true")
    args = ap.parse_args()
    args.question = " ".join(args.question)           # the whole question works even without quotes
    if not args.question and not args.sync_only:
        ap.error("give a question, or --sync-only")
    if args.agentic and (args.audit or args.show_context):
        ap.error("--audit and --show-context need the normal path: --agentic keeps no context record")

    t0 = time.perf_counter()
    embedder = make_embedder(args.embedder)
    allowed = ["Public"] if args.public_only else None
    # one index per audience: the customer index never even contains Internal chunks
    index_dir = args.index_dir + ("-public" if allowed else "")
    store = make_store(args.store, embedder, path=index_dir if args.store == "chroma" else None)
    retriever = Retriever(embedder, store, args.chunk_words, args.overlap)
    docs = load_documents(args.data, allowed_classifications=allowed)
    try:
        report = retriever.sync(docs)
    except ValueError as err:                         # two files with one Document ID
        sys.exit(f"[index] stopped: {err}")
    print(f"[index] {embedder.name} ({embedder.dim} dims) in {store.name}: {store.count()} chunks | "
          f"added {len(report['added'])}, updated {len(report['updated'])}, removed "
          f"{len(report['removed'])}, unchanged {len(report['unchanged'])} "
          f"({time.perf_counter() - t0:.1f} s incl. model load)")
    if args.sync_only:
        return

    where = {"classification": allowed} if allowed else None       # filter again at query time
    llm = make_llm()
    t1 = time.perf_counter()
    if args.agentic:
        result = AgenticRAG(retriever, llm=llm, k=args.k, min_score=args.min_score,
                            base_where=where).run(args.question)
        print("\nAgent steps:")
        for i, s in enumerate(result.metadata.get("steps", []), 1):
            target = f" in {s.where['doc_id']}" if s.where.get("doc_id") else ""
            print(f"  {i}. {s.action:6} {s.query!r}{target}" if s.action == "search" else f"  {i}. {s.action}")
            print(f"       why: {s.note}")
            for f in s.found:
                print(f"       found: {f}")
        for f in result.metadata["injection_lines"]:
            print(f"  !! instruction-like line removed from {f['chunk']}: {f['line']!r}")
    else:                                       # Day 13: context builder + clean citations
        settings = ContextSettings(fetch_k=args.fetch_k, min_score=args.min_score,
                                   max_sources=args.max_sources,
                                   max_context_tokens=args.max_context_tokens,
                                   mmr_lambda=None if args.mmr < 0 else args.mmr)
        result = RagPipeline(retriever, settings, llm, where).ask(args.question)
        pack = result.pack
        print(f"\nContext: {len(pack.sources)} source(s), {pack.tokens['sources']} of "
              f"{pack.tokens['budget_sources']} source tokens, {pack.tokens['total_input']} input tokens")
        for src in pack.sources:
            print(f"  {src.label}  {src.score:.3f}  {src.citation}  [{' + '.join(src.chunk_ids)}]"
                  + ("  (cut to fit)" if src.truncated else ""))
        if not pack.sources:
            print("  (nothing above the threshold)")
        if args.show_context:
            print("\nContext steps:")
            for line in pack.trace:
                print(f"  - {line}")
            for d in pack.dropped:
                print(f"  dropped: {d['what']} ({d['score']}): {d['reason']}")
            for f in pack.flags["injection_lines"]:
                print(f"  !! instruction-like line removed from {f['chunk']}: {f['line']!r}")
        if args.audit:
            Path(args.audit).write_text(json.dumps(result.manifest(), indent=2, ensure_ascii=False),
                                        encoding="utf-8")
            print(f"\naudit record written: {args.audit}")
        if args.show_prompt:
            print("\nMessages for the LLM:")
            for m in pack.messages:
                print(f"--- {m['role']} ---\n{m['content']}")
        print(f"\nQ: {pack.question}\nA ({result.mode}):\n{result.markdown()}")
        if result.metadata.get("citation_warning"):
            print(f"\n!! {result.metadata['citation_warning']}")
        print(f"\n({time.perf_counter() - t1:.2f} s for retrieval + context + answer)")
        return
    if args.show_prompt:
        print("\nMessages for the LLM:")
        for m in result.messages:
            print(f"--- {m['role']} ---\n{m['content']}")
    print(f"\nQ: {result.question}\nA ({result.mode}): {result.text}")       # the masked question
    if result.hits:
        print("\nSources:")
        for line in result.sources:
            print(f"  {line}")
    if result.metadata.get("citation_warning"):
        print(f"\n!! {result.metadata['citation_warning']}")
    print(f"\n({time.perf_counter() - t1:.2f} s for retrieval + answer)")


if __name__ == "__main__":
    main()
