"""Agentic RAG: the search is a TOOL the agent chooses to call, not a fixed step (book p. 213-216).

Vanilla RAG always runs one search with the user's exact words, then answers. Here the agent
decides, step by step (at most `max_steps` searches):
    1. Does this question need the documents at all? ("thanks!" does not.)
    2. Search, possibly with a rewritten query in the documents' own words.
    3. Look at what came back. Customer words the policies do not use -> rewrite and search
       again. A chunk points to another document ("... under the Complaint Handling Policy
       (POL-CX-002)") -> search THAT document (the book's "search based on what the first
       search found", Fig 4-20, p. 214-215).
    4. Answer from everything collected, with citations.

Two planners with the same tool:
    RulePlanner  offline and deterministic: a small glossary maps customer words to policy words.
    LLMPlanner   asks the LLM for one JSON action per step. Needs a real model (Ollama/Claude);
                 written for the course, not run on the course machine.
"""
import json
import re
from dataclasses import dataclass, field

from .answer import NOT_FOUND, RagAnswer, answer_question, build_messages, extractive_answer
from .context_builder import redact, remove_injection, search_query
from .embedder import STOPWORDS

SMALL_TALK = re.compile(r"^\s*(hi|hello|salam|thanks?|thank you|ok|okay|bye)\b[\s!.]*$", re.I)
DOC_REF = re.compile(r"\(([A-Z]{2,4}-[A-Z0-9]{2,6}-\d{3}|[A-Z]{3}-[A-Z]{3}-\d{4}H\d)\)")
FOLLOW_UP_WORDS = re.compile(r"\b(escalat\w*|reject\w*|complain\w*|unhappy|not satisfied|take it further)\b", re.I)

# customer words -> the words the policies actually use (an FDE builds this list with the client)
GLOSSARY = {
    r"charged twice|double charge|two debits|deducted twice": "duplicate charge",
    r"money back|refund": "provisional credit final resolution timelines",
    r"reject\w*": "dispute rejected outcome",
    r"take it further|not happy|unhappy": "escalate escalation",
    r"how (fast|quickly|long)": "timelines",
}


@dataclass
class Step:
    action: str              # search | answer | direct
    query: str = ""
    where: dict = field(default_factory=dict)
    found: list = field(default_factory=list)       # citations with scores
    note: str = ""


def rewrite(query):
    """A short search query in the policies' own words, like an LLM agent would write.
    Returns the query unchanged when the glossary knows none of its words."""
    extra, rest = [], query
    for pattern, words in GLOSSARY.items():
        if re.search(pattern, rest, re.I):
            extra.append(words)
            rest = re.sub(pattern, " ", rest, flags=re.I)        # customer phrase out ...
    if not extra:
        return query
    keep = [w for w in re.findall(r"[A-Za-z0-9-]+", rest) if w.lower() not in STOPWORDS]
    words = " ".join(keep + extra).split()                        # ... policy words in
    return " ".join(dict.fromkeys(words))                         # each word once


class RulePlanner:
    """Offline planner: decide -> search -> (rewrite | follow reference) -> answer."""

    def next_action(self, question, steps, collected, min_score):
        searches = [s for s in steps if s.action == "search"]
        if not searches:
            if SMALL_TALK.match(question):
                return Step("direct", note="small talk: no search needed")
            return Step("search", question, note="first search with the user's own words")
        best = max((h.score for h in collected), default=0.0)
        q = rewrite(question)
        if q != question and all(s.query != q for s in searches):
            return Step("search", q, note=f"best so far {best:.2f}; customer words -> policy words, search again")
        searched_docs = {s.where.get("doc_id") for s in searches}
        if FOLLOW_UP_WORDS.search(question):
            for h in sorted(collected, key=lambda h: -h.score):
                if h.metadata.get("doc_id") in searched_docs:
                    continue                     # a followed document: do not ping-pong back
                for ref in DOC_REF.findall(h.text):
                    if ref not in searched_docs and ref != h.metadata.get("doc_id"):
                        return Step("search", q, {"doc_id": ref},
                                    note=f"{h.chunk_id} points to {ref}: search inside it")
        return Step("answer", note="enough context" if collected else "nothing relevant found")


class LLMPlanner:
    """The LLM picks the next action as JSON. Untested here (no model on the course machine)."""

    PROMPT = """You decide how to answer a bank staff question from policy documents.
You can search the documents as often as needed (max 4 times). Reply with ONE JSON object:
{"action": "search", "query": "<words the policy would use>", "doc_id": "<optional document ID>"}
{"action": "answer"}   when the context below is enough (or nothing more can be found)
{"action": "direct"}   when the question needs no documents (greetings, thanks)"""

    def __init__(self, llm):
        self.llm = llm

    def next_action(self, question, steps, collected, min_score):
        seen = "\n".join(f"- {h.citation} (score {h.score:.2f}): {h.text[:160]}" for h in collected)
        tried = "\n".join(f"- {s.query}" for s in steps if s.action == "search") or "- (none)"
        msg = f"Question: {question}\nSearches so far:\n{tried}\nContext so far:\n{seen or '(none)'}"
        raw = self.llm.generate([{"role": "system", "content": self.PROMPT},
                                 {"role": "user", "content": msg}]).content
        try:
            data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        except ValueError:
            return Step("answer", note="planner reply was not JSON: answer with what we have")
        where = {"doc_id": data["doc_id"]} if data.get("doc_id") else {}
        return Step(data.get("action", "answer"), data.get("query") or question, where, note="LLM planner")


class AgenticRAG:
    def __init__(self, retriever, llm=None, planner=None, k=3, max_steps=4, min_score=None,
                 base_where=None):
        self.retriever = retriever
        self.llm = llm
        real_llm = llm is not None and llm.provider != "fake"
        self.planner = planner or (LLMPlanner(llm) if real_llm else RulePlanner())
        self.k = k
        self.max_steps = max_steps
        self.min_score = retriever.embedder.default_min_score if min_score is None else min_score
        self.base_where = base_where or {}           # access control, e.g. {"classification": [...]}

    def run(self, question):
        # Day 14 fix, found by the evaluation (q01): this path used to send the raw card number to
        # the embedder and into the prompt. Mask first (like the Day 13 pipeline); the planner and
        # the searches see the question WITHOUT identifiers, the prompt sees the masked question.
        raw = question
        question, _ = redact(raw)
        query = search_query(raw)
        steps, collected, removed = [], {}, []
        for _ in range(self.max_steps + 1):
            step = self.planner.next_action(query, steps, list(collected.values()), self.min_score)
            steps.append(step)
            if step.action != "search" or len([s for s in steps if s.action == "search"]) > self.max_steps:
                break
            hits = self.retriever.retrieve(step.query, k=self.k, min_score=self.min_score,
                                           where={**self.base_where, **step.where})
            scanned = [remove_injection(h) for h in hits]      # before the planner or the prompt sees the text
            removed += [line for _, bad in scanned for line in bad if line not in removed]
            hits = [h for h, _ in scanned if h.text.strip()]
            step.found = [f"{h.citation} ({h.score:.2f})" for h in hits]
            for h in hits:                           # keep the best score per chunk
                if h.chunk_id not in collected or h.score > collected[h.chunk_id].score:
                    collected[h.chunk_id] = h
        meta = {"steps": steps, "injection_lines": removed}
        if steps[-1].action == "direct":
            return RagAnswer(question, "You're welcome. Ask me about any Demo Bank policy.",
                             mode="direct", metadata=meta)
        hits = sorted(collected.values(), key=lambda h: -h.score)[: self.k + 2]
        if not hits:
            return RagAnswer(question, NOT_FOUND, mode="not_found", metadata=meta)
        if self.llm is None or self.llm.provider == "fake":
            text = extractive_answer(question, hits, self.retriever.embedder, max_lines=3,
                                     focus=f"{query} {rewrite(query)}", per_document=True)
            return RagAnswer(question, text, hits, build_messages(question, hits), "extractive",
                             meta)
        resp = self.llm.generate(build_messages(question, hits))
        return RagAnswer(question, resp.content.strip(), hits, build_messages(question, hits), "llm",
                         {**resp.metadata, **meta}).check_citations()


def vanilla(question, retriever, llm=None, k=3, where=None):
    """One fixed search with the user's words: the baseline the agent is compared with."""
    return answer_question(question, retriever, llm=llm, k=k, where=where)
