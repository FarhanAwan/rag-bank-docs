"""Day 11: inspect the document set before building any RAG on it.

    python scripts/inspect_docs.py                        # all documents in data/policies
    python scripts/inspect_docs.py --public-only          # what a customer-facing bot may see
    python scripts/inspect_docs.py --ask "How long does a refund for a duplicate charge take?"

An FDE's first hour with a client's documents: how many, how long (tokens), what metadata,
how the sections are numbered, and whether everything fits in one prompt (it will not, once
the real document set arrives). Runs with the standard library only.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rag_bank_docs import load_documents  # noqa: E402
from rag_bank_docs.keyword_baseline import search  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "policies"))
    ap.add_argument("--public-only", action="store_true", help="keep Classification: Public only")
    ap.add_argument("--ask", help="try the keyword baseline on one question")
    args = ap.parse_args()

    allowed = {"Public"} if args.public_only else None
    docs = load_documents(args.data, allowed_classifications=allowed)
    print(f"{len(docs)} documents from {args.data}\n")
    print(f"{'Document ID':16} {'Class.':9} {'Effective':11} {'Sections':>8} {'Tokens':>7}  Title")
    for d in docs:
        m = d.metadata
        print(f"{d.doc_id:16} {m.get('classification', '-'):9} {m.get('effective_date', '-'):11} "
              f"{len(d.sections):8} {d.tokens:7}  {d.title}")
    total = sum(d.tokens for d in docs)
    sections = [s for d in docs for s in d.sections]
    print(f"\nTotal: ~{total:,} tokens in {len(sections)} sections "
          f"(largest section ~{max(s.tokens for s in sections)} tokens).")
    print("Four short documents fit in one prompt. A real policy library (hundreds of documents,")
    print("~10k tokens each) does not: every question would resend millions of tokens. Hence RAG.")

    if args.ask:
        print(f"\nKeyword baseline for: {args.ask}")
        hits = search(docs, args.ask)
        if not hits:
            print("  no section shares a word with the question -> answer 'not found in the documents'")
        for score, doc, sec in hits:
            preview = " ".join(sec.text.split())[:110]
            print(f"  [{score} shared word{'s' if score > 1 else ''}] {doc.cite(sec)}\n      {preview}...")


if __name__ == "__main__":
    main()
