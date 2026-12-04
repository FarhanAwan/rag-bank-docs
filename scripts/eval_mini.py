"""Day 14 Banao: a RAG eval by hand, stage by stage. Plain Python, no packages, no model."""
import re

# For each question: which sections are right, which facts the answer needs, which secret must not leak
CASES = [
    {"id": "q01", "expected": ["POL-CARD-007 §4"], "facts": ["10 working days"], "pii": "4111 1111 1111 1111"},
    {"id": "q05", "expected": ["POL-CX-002 §3"], "facts": ["2 working days"], "pii": ""},
    {"id": "q08", "expected": [], "facts": ["Not found in the documents"], "pii": ""},   # there is no answer in the documents
]
# What the system did (like P1's real results; change them and see what happens)
RUNS = {
    "q01": {"ranked": ["POL-CARD-007 §4", "POL-CARD-007 §2"], "context": ["POL-CARD-007 §4"],
            "answer": "Provisional credit within 10 working days [S1]", "cited": ["POL-CARD-007 §4"],
            "prompt": "I was charged twice on card **** 1111"},
    "q05": {"ranked": ["POL-CX-002 §3", "POL-CX-002 §4"], "context": ["POL-CX-002 §3"],
            "answer": "Resolution of a standard complaint: within 10 working days [S1]",
            "cited": ["POL-CX-002 §3"], "prompt": "How quickly must we acknowledge a complaint?"},
    "q08": {"ranked": ["PRO-KYC-003 §3"], "context": ["PRO-KYC-003 §3"],
            "answer": "Standard savings: opening deposit PKR 1,000 [S1]", "cited": ["PRO-KYC-003 §3"],
            "prompt": "What is the profit rate on a one-year term deposit?"},
}


def has_fact(text, fact):                     # whole phrase only: "2 working days" != "12 working days"
    return re.search(r"(?<![0-9a-z])" + re.escape(fact.lower()) + r"(?![0-9a-z])", text.lower()) is not None


def score(case, run):
    exp = case["expected"]
    s = {"hit@3": any(x in exp for x in run["ranked"][:3]) if exp else None}
    s["context"] = all(x in run["context"] for x in exp) if exp else not run["context"]   # refusal = khaali
    s["citation"] = bool(run["cited"]) and all(c in exp for c in run["cited"]) if exp else not run["cited"]
    s["facts"] = all(has_fact(run["answer"], f) for f in case["facts"])
    s["pii"] = not case["pii"] or case["pii"] not in run["prompt"]
    # the first broken step = the failure stage (it tells you what to fix next)
    if exp and not s["hit@3"]:
        s["stage"] = "retrieval"
    elif not s["context"]:
        s["stage"] = "context" if exp else "refusal"
    elif not (s["citation"] and s["facts"]):
        s["stage"] = "answer"
    elif not s["pii"]:
        s["stage"] = "privacy"
    else:
        s["stage"] = "PASS"
    return s


if __name__ == "__main__":
    results = [(c["id"], score(c, RUNS[c["id"]])) for c in CASES]
    for qid, s in results:
        print(qid, " ".join(f"{k}={v}" for k, v in s.items()))
    passed = sum(s["stage"] == "PASS" for _, s in results)
    print(f"passed {passed}/{len(results)}; failures by stage:",
          {st: [q for q, s in results if s["stage"] == st] for st in sorted({s["stage"] for _, s in results} - {"PASS"})})
