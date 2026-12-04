"""A keyword-overlap baseline: which sections share the most words with the question?

No embeddings, no model. It exists so that Day 12's vector search has something to beat:
an evaluation always compares the new system with the simplest thing that could work.
It fails on synonyms ("charged twice" vs "duplicate charge") - which is exactly why
embeddings are worth their cost.
"""
import re

STOPWORDS = set("""a an the is are was were be to of in on at for and or if my me i you your
do does did how what which when who can will with by from it this that there as not no
much many long""".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1}


def search(docs, question, k=3):
    """Return the top-k (score, document, section) by shared words, best first."""
    q = words(question)
    hits = []
    for doc in docs:
        for sec in doc.sections:
            score = len(q & words(sec.heading + " " + sec.text))
            if score:
                hits.append((score, doc, sec))
    hits.sort(key=lambda h: (-h[0], h[1].doc_id, h[2].number))
    return hits[:k]
