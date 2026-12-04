"""Day 13: context_mini.py - MMR + token budget + ordering, no model needed (plain Python)."""
# Question: "I was charged twice on card ****. When do I get my money back?"
# (section, relevance, tokens): real numbers from all-MiniLM-L6-v2 (the pipeline in src/)
SOURCES = [
    ("POL-CARD-007 §4 Timelines", 0.557, 153),
    ("POL-CARD-007 §1 Purpose", 0.483, 78),
    ("POL-CARD-007 §2 Reporting window", 0.480, 82),
    ("SOC-RET-2026H2 §2 Cards", 0.471, 91),
    ("POL-CARD-007 §6 Outcomes", 0.469, 72),
]
SIM = [  # redundancy matrix: cosine similarity between the sources (book Fig 4-34)
    [1.00, 0.43, 0.81, 0.48, 0.69],
    [0.43, 1.00, 0.32, 0.42, 0.35],
    [0.81, 0.32, 1.00, 0.30, 0.71],
    [0.48, 0.42, 0.30, 1.00, 0.23],
    [0.69, 0.35, 0.71, 0.23, 1.00],
]
SYSTEM, QUESTION, WINDOW, RESERVE = 150, 26, 8192, 512     # tokens
PRICE_IN = 2.00 / 1_000_000                                # $ per input token (example price)


def mmr(n, lam):
    chosen = [0]                                  # the most relevant one first (index 0)
    while len(chosen) < n:
        rest = [i for i in range(len(SOURCES)) if i not in chosen]
        best = max(rest, key=lambda i: lam * SOURCES[i][1] - (1 - lam) * max(SIM[i][j] for j in chosen))
        chosen.append(best)
    return chosen


def fit(chosen, budget):                          # over the budget = dropped (lowest rank first)
    kept, used = [], 0
    for i in chosen:
        if used + SOURCES[i][2] <= budget:
            kept.append(i)
            used += SOURCES[i][2]
    return kept, used


def edges(items):                                 # best one first, second best at the end
    return items[0::2] + items[1::2][::-1]


def plan(n, lam, budget):
    room = WINDOW - RESERVE - SYSTEM - QUESTION
    kept, used = fit(mmr(n, lam), min(budget, room))
    total = SYSTEM + used + QUESTION
    print(f"\nmax {n} sources, lambda {lam}, budget {budget}: {total} input tokens, "
          f"${total * PRICE_IN * 1000:.2f} per 1,000 questions")
    for label, i in enumerate(edges(kept), 1):
        print(f"  S{label}  {SOURCES[i][0]:34} rel {SOURCES[i][1]:.3f}  {SOURCES[i][2]} tok")
    dropped = [SOURCES[i][0] for i in range(len(SOURCES)) if i not in kept]
    print("  left out:", ", ".join(dropped))


plan(3, 1.0, 350)        # lambda 1 = relevance only (the Day 12 top-3)
plan(3, 0.7, 350)        # MMR: §2 (0.81 similar to §4) is swapped for a new document
plan(3, 0.7, 200)        # small budget: only what fits
