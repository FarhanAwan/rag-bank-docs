"""Day 14: a small, offline evaluation of the whole RAG path (retrieval -> context -> answer).

Ten questions in eval/questions.jsonl, each with the sections that hold the answer, the key
facts a correct answer must contain, and (for one question) a card number that must never reach
the prompt. For every question we run the system and score four things separately, so a failure
says WHERE it happened, not just that it happened:

    hit@1, hit@3   retrieval: is an expected section among the top 1 / 3 distinct sections?
    context        every part of the question has an expected section in the prompt
                   (refusal question: the prompt has no sources at all)
    citation       the answer cites at least one source, every cited source is an expected (or
                   "also_ok") section, and no label is invented; refusal: "Not found", no citation
    key facts      the facts appear in the answer text (word boundaries, case-insensitive)
    pii            the raw card number appears nowhere in the messages or the audit manifest

A question passes when context, citation, key facts and pii are all right. The failure stage is
the first broken link: retrieval -> context -> answer (facts or citation) -> privacy.

Everything is deterministic: the default answers are extractive (no LLM). With a real LLM the
same scorer works on its text (`run_eval.py --llm`); then run it more than once, because the
answers vary between runs.
"""
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .answer import NOT_FOUND
from .context_builder import message_tokens, search_query


@dataclass
class Run:
    """What one system produced for one question (the input of the scorer)."""
    ranked: list                    # distinct sections, best retrieval score first ("DOC §N")
    context: list                   # sections that went into the prompt
    answer: str                     # raw answer text (with [S1] labels)
    cited: list                     # sections the answer cites (valid labels only)
    invalid: list = field(default_factory=list)   # labels that point to no source
    audit_text: str = ""            # messages + manifest as text (for the PII check)
    tokens: int = 0                 # estimated input tokens
    seconds: float = 0.0
    mode: str = ""


def load_questions(path):
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            case = json.loads(line)
            case.setdefault("also_ok", [])
            case.setdefault("pii", [])
            cases.append(case)
    return cases


def section_key(meta):
    return f"{meta.get('doc_id')} §{meta.get('section')}"


def distinct_sections(hits):
    """Chunks -> sections, in order of each section's best score."""
    best = {}
    for h in hits:
        key = section_key(h.metadata)
        best[key] = max(best.get(key, -9.0), h.score)
    return sorted(best, key=lambda k: -best[k])


def _norm(text):
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def has_fact(answer, fact):
    """Whole-phrase match: '2 working days' does not match inside '12 working days', and
    'PKR 1,000' does not match inside 'PKR 1,000,000'."""
    pattern = r"(?<![0-9a-z])" + re.escape(_norm(fact)) + r"(?![0-9a-z])(?!,\d)"
    return re.search(pattern, _norm(answer)) is not None


def _digits(text):
    return re.sub(r"\D", "", text)


def score_case(case, run):
    parts = case["expected"]
    allowed = {s for part in parts for s in part} | set(case["also_ok"])
    primary = {s for part in parts for s in part}
    out = {"id": case["id"], "type": case["type"]}
    if not parts:                                        # the documents cannot answer this one
        out["hit@1"] = out["hit@3"] = None
        out["context"] = not run.context
        out["citation"] = NOT_FOUND.lower() in run.answer.lower() and not run.cited and not run.invalid
    else:
        out["hit@1"] = any(s in primary for s in run.ranked[:1])
        out["hit@3"] = any(s in primary for s in run.ranked[:3])
        out["context"] = all(any(s in part for s in run.context) for part in parts)
        out["citation"] = bool(run.cited) and not run.invalid and all(c in allowed for c in run.cited)
    found = [f for f in case["key_facts"] if has_fact(run.answer, f)]
    out["facts_found"], out["facts_total"] = len(found), len(case["key_facts"])
    out["facts"] = len(found) == len(case["key_facts"])
    audit_digits = _digits(run.audit_text)
    out["pii"] = all(raw not in run.audit_text and _digits(raw) not in audit_digits for raw in case["pii"])
    out["passed"] = out["context"] and out["citation"] and out["facts"] and out["pii"]
    if out["passed"]:
        out["stage"] = "-"
    elif parts and not out["hit@3"]:
        out["stage"] = "retrieval"
    elif not out["context"]:
        out["stage"] = "context" if parts else "refusal"
    elif not out["facts"] or not out["citation"]:
        out["stage"] = "answer"
    else:
        out["stage"] = "privacy"
    out["cited"], out["tokens"], out["seconds"] = run.cited, run.tokens, run.seconds
    return out


def summarize(scores):
    """One row of the summary table."""
    answerable = [s for s in scores if s["hit@1"] is not None]
    n = len(scores)
    return {
        "questions": n,
        "hit@1": sum(s["hit@1"] for s in answerable), "hit@3": sum(s["hit@3"] for s in answerable),
        "answerable": len(answerable),
        "context": sum(s["context"] for s in scores),
        "citation": sum(s["citation"] for s in scores),
        "facts": sum(s["facts"] for s in scores),
        "fact_rate": sum(s["facts_found"] for s in scores) / max(1, sum(s["facts_total"] for s in scores)),
        "pii_leaks": sum(not s["pii"] for s in scores),
        "passed": sum(s["passed"] for s in scores),
        "tokens": sum(s["tokens"] for s in scores) / max(1, n),
        "seconds": sum(s["seconds"] for s in scores) / max(1, n),
    }


# ------------------------------------------------------------------ the systems under test
def run_pipeline(pipe, question, settings=None):
    """RagPipeline (Day 13 default path): what the Streamlit app and ask.py run."""
    s = settings or pipe.settings
    hits = pipe.retriever.retrieve(search_query(question), k=max(5, s.fetch_k), min_score=-1.0,
                                   where=pipe.where)
    t0 = time.perf_counter()
    result = pipe.ask(question, settings=s)
    seconds = time.perf_counter() - t0
    pack = result.pack
    c = result.citations
    return Run(ranked=distinct_sections(hits),
               context=[f"{src.doc_id} §{src.section}" for src in pack.sources],
               answer=result.text,
               cited=[f"{pack.source(l).doc_id} §{pack.source(l).section}" for l in c["cited"]],
               invalid=c["invalid"],
               audit_text=json.dumps(pack.messages, ensure_ascii=False)
               + json.dumps(result.manifest(), ensure_ascii=False, default=str),
               tokens=pack.tokens["total_input"], seconds=seconds, mode=result.mode)


def run_agentic(agent, question):
    """AgenticRAG (Day 12): the agent decides, rewrites and follows references."""
    t0 = time.perf_counter()
    ans = agent.run(question)
    seconds = time.perf_counter() - t0
    hits = ans.hits
    labels = [int(n) for n in ans.cited_labels]
    steps = ans.metadata.get("steps", [])
    queries = " ".join(getattr(st, "query", "") or "" for st in steps)
    return Run(ranked=distinct_sections(hits),
               context=list(dict.fromkeys(section_key(h.metadata) for h in hits)),
               answer=ans.text,
               cited=list(dict.fromkeys(section_key(hits[n - 1].metadata) for n in labels if 0 < n <= len(hits))),
               invalid=[f"S{n}" for n in labels if not 0 < n <= len(hits)],
               audit_text=json.dumps(ans.messages, ensure_ascii=False) + " " + queries,
               tokens=message_tokens(ans.messages) if ans.messages else 0, seconds=seconds, mode=ans.mode)


__all__ = ["Run", "load_questions", "distinct_sections", "has_fact", "score_case", "summarize",
           "run_pipeline", "run_agentic"]
