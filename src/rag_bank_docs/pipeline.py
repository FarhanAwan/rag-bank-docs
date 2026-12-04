"""Day 13: one object that runs the whole question -> answer path with context engineering.

    pipe = RagPipeline.from_folder("data/policies", embedder_kind="hash")
    result = pipe.ask("I was charged twice, when do I get my money back?")
    print(result.markdown())           # answer with [1] [2] and a clean Sources list
    result.manifest()                  # audit record: what the model saw, and why

Used by scripts/ask.py, scripts/tune_context.py and the Streamlit app (app.py). No Streamlit
import here, so everything stays testable without it.
"""
import time
from dataclasses import dataclass, field

from .answer import NOT_FOUND, extractive_answer
from .context_builder import (ContextSettings, build_context, check_citations, render_citations,
                              search_query)
from .embedder import make_embedder
from .loader import load_documents
from .retriever import Hit, Retriever
from .vector_store import make_store


@dataclass
class RagResult:
    question: str
    text: str                    # raw answer, with [S1] labels
    mode: str                    # extractive | llm | not_found
    pack: object                 # ContextPack
    metadata: dict = field(default_factory=dict)

    @property
    def citations(self):
        return check_citations(self.text, self.pack)

    def rendered(self):
        """(answer with [1] [2], ["[1] POL-CARD-007 §4 Timelines (title, effective date)", ...])"""
        return render_citations(self.text, self.pack)

    def markdown(self):
        body, refs = self.rendered()
        if not refs:
            return body
        return body + "\n\nSources:\n" + "\n".join(f"- {r}" for r in refs)

    def manifest(self):
        c = self.citations
        return self.pack.manifest(answer_mode=self.mode, cited=c["cited"],
                                  invalid_citations=c["invalid"], **self.metadata)


class RagPipeline:
    def __init__(self, retriever, settings=None, llm=None, where=None):
        self.retriever = retriever
        self.settings = settings or ContextSettings()
        self.llm = llm
        self.where = where

    @classmethod
    def from_folder(cls, folder, embedder_kind="auto", store_kind="memory", public_only=False,
                    settings=None, llm=None, chunk_words=40, overlap=10, index_dir=None):
        embedder = make_embedder(embedder_kind, verbose=False)
        allowed = ["Public"] if public_only else None
        store = make_store(store_kind, embedder, path=index_dir if store_kind == "chroma" else None)
        retriever = Retriever(embedder, store, chunk_words, overlap)
        retriever.sync(load_documents(folder, allowed_classifications=allowed))
        return cls(retriever, settings, llm, {"classification": allowed} if allowed else None)

    def build(self, question, history=None, settings=None):
        s = settings or self.settings
        # PII minimisation: the embedder sees the question without identifiers
        hits = self.retriever.retrieve(search_query(question), k=s.fetch_k, min_score=-1.0,
                                       where=self.where)
        return build_context(question, hits, self.retriever.embedder, s, history)

    def ask(self, question, history=None, settings=None):
        t0 = time.perf_counter()
        pack = self.build(question, history, settings)
        meta = {"seconds_context": round(time.perf_counter() - t0, 3)}
        if not pack.sources:
            return RagResult(pack.question, NOT_FOUND, "not_found", pack, meta)
        llm = self.llm
        if llm is None or getattr(llm, "provider", "fake") == "fake":
            hits = [Hit(s.score, s.label, s.text, {"doc_id": s.doc_id, "heading": s.heading})
                    for s in pack.sources]                     # prompt order -> labels S1, S2 ...
            text = extractive_answer(pack.question, hits, self.retriever.embedder,
                                     focus=search_query(pack.question), prior_weight=1.0)
            return RagResult(pack.question, text, "extractive", pack, meta)
        resp = llm.generate(pack.messages)
        meta.update(resp.metadata or {})
        result = RagResult(pack.question, resp.content.strip(), "llm", pack, meta)
        c = result.citations
        if NOT_FOUND not in result.text and (not c["cited"] or c["invalid"]):
            result.metadata["citation_warning"] = "answer cites no valid source: check before use"
        return result
