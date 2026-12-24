"""Ingestion (documents -> chunks -> vectors -> store) and retrieval (question -> top-k chunks).

The book's two RAG stages (p. 203-204): ingestion embeds the documents once and stores them;
inference embeds the question with the SAME model, compares it with every stored vector and
returns the most similar items. `sync()` adds freshness: a document whose text (or the chunking
settings) changed is deleted and indexed again; a removed file is removed from the index.
"""
from dataclasses import dataclass, field

from .chunker import chunk_document, document_hash


@dataclass
class Hit:
    score: float          # cosine similarity, higher = closer in meaning
    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self):
        m = self.metadata
        return f"{m.get('doc_id')} §{m.get('section')} {m.get('heading')}"


class Retriever:
    def __init__(self, embedder, store, max_words=40, overlap_words=10):
        self.embedder = embedder
        self.store = store
        self.max_words = max_words
        self.overlap_words = overlap_words

    # ------------------------------------------------------------ ingestion
    def sync(self, docs):
        """Make the index match `docs`. Returns what changed (an audit line for the ops log)."""
        files = {}
        for doc in docs:                                  # check everything before the first write
            if doc.doc_id in files:
                raise ValueError(f"Document ID {doc.doc_id} is in two files: {files[doc.doc_id]} and {doc.source}. "
                                 "Keep one version. Nothing was written to the index.")
            files[doc.doc_id] = doc.source
        indexed = self.store.doc_hashes()
        report = {"added": [], "updated": [], "removed": [], "unchanged": [], "chunks": 0}
        current = {}
        for doc in docs:
            h = document_hash(doc, self.max_words, self.overlap_words)
            current[doc.doc_id] = h
            if indexed.get(doc.doc_id) == h:
                report["unchanged"].append(doc.doc_id)
                continue
            if doc.doc_id in indexed:
                self.store.delete(doc.doc_id)          # old version out first: never two versions
                report["updated"].append(doc.doc_id)
            else:
                report["added"].append(doc.doc_id)
            chunks = chunk_document(doc, self.max_words, self.overlap_words)
            if not chunks:
                continue
            vectors = self.embedder.embed([c.embed_text() for c in chunks])
            metas = [{**c.metadata, "doc_id": c.doc_id, "section": c.section, "heading": c.heading,
                      "doc_hash": h} for c in chunks]
            self.store.add([c.chunk_id for c in chunks], vectors, metas, [c.text for c in chunks])
            report["chunks"] += len(chunks)
        for doc_id in indexed:
            if doc_id not in current:
                self.store.delete(doc_id)
                report["removed"].append(doc_id)
        return report

    # ------------------------------------------------------------ inference
    def retrieve(self, question, k=3, min_score=None, where=None):
        """Top-k chunks for the question. Chunks below `min_score` are dropped: the book's
        suggestion to require a minimum similarity instead of always taking the top 3 (p. 209)."""
        min_score = self.embedder.default_min_score if min_score is None else min_score
        vector = self.embedder.embed([question])[0]
        hits = [Hit(score, cid, text, meta)
                for score, cid, meta, text in self.store.query(vector, k=k, where=where)]
        return [h for h in hits if h.score >= min_score]
