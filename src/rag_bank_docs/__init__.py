"""rag-bank-docs: ask questions about bank policy documents and get answers with sources.

Day 11: loader (documents + sections + metadata) and a keyword baseline.
Day 12: chunker, embedder, vector store, retriever, answers with sources, agentic RAG.
Day 13: context builder (budget, merge, MMR, ordering, redaction), pipeline, audit manifest.
Day 14: evaluation (stage-by-stage scoring on 10 questions), demo mode and deploy files.
"""
from .loader import Document, Section, estimate_tokens, load_documents  # noqa: F401

__version__ = "0.4.0"
