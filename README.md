# rag-bank-docs

Ask questions about a bank's policy documents and get a short answer **with its sources**
(document ID and section), or an honest "Not found in the documents". Local embeddings, a local
vector store, a context builder that masks card numbers and records what the model saw, an
agent that searches again when the first search is not enough, and a 10-question evaluation
that shows where it breaks. Built in four days (Days 11-14) as the second project of a 30-day
AI agents course.

Study companion: "An Illustrated Guide to AI Agents" by Maarten Grootendorst and Jay Alammar
(O'Reilly), chapter 4 (memory, RAG and context engineering). The code is my own; page
references point to the book.

**Sample data:** four short **fictional** policy documents in `data/policies/` (card disputes,
KYC, fees, complaint handling) for an imaginary "Demo Bank". They are written for this project;
they are not any real bank's policies and not regulatory guidance. Never commit real client
documents (`data/private/` is git-ignored).

## Demo

![Demo: a question, the answer with [1], the Sources list and the context inspector](docs/demo.gif)

> GIF made on 2026-11-22 from browser screenshots of a real run (demo mode, MiniLM, 39 chunks):
> a cited answer, the Sources list, the context steps, and "Not found in the documents". Still:
> [docs/screenshots/app-answer.png](docs/screenshots/app-answer.png). Local run:
> `streamlit run app.py --server.address localhost`; `.streamlit/config.toml` turns the file watcher off
> (otherwise it imports every `transformers` module and fills the log with `torchvision` tracebacks).
> Live demo, fictional documents only: *link added after deployment* (see [deploy/README.md](deploy/README.md)).

```
python scripts/ask.py "I was charged twice on card 5412 7534 0012 4421. When do I get my money back?"

Q: I was charged twice on card **** 4421. When do I get my money back?
A (extractive):
- Dispute type: Duplicate charge, same merchant and amount; Provisional credit: Within 10
  working days; Final resolution: Within 45 calendar days [1]
Sources:
- [1] POL-CARD-007 §4 Timelines (Card Transaction Disputes Policy, effective 2026-07-01)
```

## Quick start

Python 3.10 or newer. Commands run from the repository root.

```bash
git clone https://github.com/FarhanAwan/rag-bank-docs.git
cd rag-bank-docs
python -m venv .venv
.venv\Scripts\activate                # Windows; macOS / Linux: source .venv/bin/activate
pip install -r requirements-dev.txt   # app + CLI extras (Chroma, pypdf, FAISS)

# one-time download of the embedding model (~90 MB); after this everything runs offline
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

streamlit run app.py                                  # web UI on http://localhost:8501
python scripts/ask.py "How much is the SMS alert fee?"
python scripts/ask.py "My dispute was rejected. Can I take it further?" --agentic
python scripts/run_eval.py                            # -> results/day14-eval.md
python scripts/predeploy_check.py                     # before any public deploy
python -m unittest discover -s tests                  # 78 tests, offline (numpy is enough)
```

Without the model, add `--embedder hash --store memory` to `ask.py` (or set
`RAG_EMBEDDER=hash`): everything still runs, with a hashing embedder that matches words, not
meaning. Answers are **extractive** (the closest lines, quoted with their sources) with
`LLM_PROVIDER=fake` or when no model is reachable. The default provider is `ollama`: if Ollama is
installed and running, `ask.py` quietly uses a pulled local model (slow on a CPU), so set
`LLM_PROVIDER=fake` for the offline, reproducible path. `LLM_PROVIDER=claude` needs
`pip install anthropic` and `ANTHROPIC_API_KEY` (the retrieved policy text then leaves the machine).
PowerShell: `$env:LLM_PROVIDER = "fake"`.

## Architecture

```
ingestion (once per document version)
  data/policies/*.md -> load + metadata -> sections -> chunks (40 words, 10 overlap)
  -> all-MiniLM-L6-v2 (CPU, local cache) -> vector store (memory or Chroma, classification filter)

inference (every question)
  question -> mask card / CNIC / IBAN -> search query without identifiers -> embed -> top 8 chunks
  -> context builder: threshold 0.30 -> injection tripwire -> merge by section -> drop near duplicates
     -> MMR (lambda 0.7, at most 3 sources) -> 350-token budget -> edge order -> <source id="S1"> blocks
  -> answer: LLM (Ollama / Claude) or extractive quotes, citing [S1]
  -> citations checked, shown as [1] + a Sources list; a manifest (audit record) per answer

agentic path
  the agent decides whether to search, rewrites customer words into policy words, searches again,
  and follows "see POL-CX-002" into the other document (at most 4 searches)
```

Design decisions with options and trade-offs: [docs/architecture.md](docs/architecture.md)
(ADR-001 local RAG, ADR-002 chunks / embeddings / store, ADR-003 context builder, ADR-004
evaluation and public demo).

## Evaluation (Day 14)

Ten questions in [eval/questions.jsonl](eval/questions.jsonl): seven one-fact questions (one
with a card number), a two-part question across two documents, a multi-hop question, one that
the documents cannot answer, and one in Roman Urdu. Each has the expected sections and the key
facts a correct answer must contain. `scripts/run_eval.py` scores every stage separately, so a
failure says *where* it happened. Answers here are extractive (no LLM).

| System | hit@1 | hit@3 | Context | Citations | Key facts | PII leaks | Passed | Input tokens / q |
|---|---|---|---|---|---|---|---|---|
| hashing embedder + pipeline | 4/9 | 5/9 | 6/10 | 5/10 | 4/10 | 0 | **4/10** | 375 |
| all-MiniLM-L6-v2 + pipeline (the app) | 8/9 | **9/9** | 8/10 | 7/10 | 4/10 | 0 | **4/10** | 419 |
| all-MiniLM-L6-v2 + agentic | 8/9 | **9/9** | 9/10 | 8/10 | 5/10 | 0 (1 before the fix) | **5/10** | 396 |
| multilingual MiniLM-L12 + pipeline | 6/9 | 8/9 | 7/10 | 4/10 | 5/10 | 0 | **3/10** | 426 |

hit@k counts the 9 answerable questions; the other columns all 10. Passed = right context, right
citations, all key facts and no PII leak. Per-question tables and the failure stage of every miss:
[results/day14-eval.md](results/day14-eval.md).

What the numbers say:
- **Retrieval is solved for this set; the answer step is not.** MiniLM puts an expected section in
  the top 3 for 9/9 questions, but only 4/10 pass end to end. Four of the six failures are at the
  answer stage: the extractive answerer quotes the wrong row of the right table (q05 quotes the
  10-day resolution row instead of the 2-day acknowledgement) or the wrong section of the right
  context (q03).
- **A threshold is not a refusal policy.** "What is the profit rate on a one-year term deposit?"
  scores 0.35 against the account table (threshold 0.30), so the system quotes a table instead of
  refusing. An LLM told to say "Not found" may refuse here; that has to be measured, not assumed.
- **Multi-hop needs the agent.** The rejected-dispute question needs the complaint policy too;
  only the agentic path brings both sections into the context.
- **The privacy check found a real bug.** The agentic path sent the raw card number to the
  embedder and into the prompt (the pipeline masked it). Fixed in `AgenticRAG.run()`, and
  `tests/test_eval.py` keeps it fixed.
- **Roman Urdu:** MiniLM (English-only) still ranks the fee table first for "Card gum ho gaya,
  naya card banwane ki fees kitni hai?", but quotes the annual-fee row, not the replacement fee.
  The multilingual model is not better overall on this set (3/10), so I did not switch.

## Limits

- **Ten questions is a smoke test, not a benchmark.** It shows where the system breaks; it cannot
  separate two systems that differ by one question (4/10 vs 5/10). A client evaluation needs
  100+ questions written with the business, and a held-out half that is never used for tuning.
- **No LLM was evaluated here.** The course machine has no local model; `run_eval.py --llm` scores
  an LLM's answers with the same checks, but run it several times (answers vary) and read the
  failures by hand before trusting a text match.
- Key facts are matched as text: a correct paraphrase ("two working days") counts as a miss. An
  LLM-as-judge, calibrated against human labels, is the usual next step.
- Four short documents (~2,100 tokens). Real policy libraries bring versions, tables in PDFs,
  scanned pages and access rights per role; none of that is tested here.
- Tokens are estimates (4 characters = 1 token); timings come from one busy laptop.
- The injection check is a regex tripwire, not a defence.
- `--agentic` masks identifiers, removes injected lines and warns about an answer without a source, but it
  has no token budget and writes no audit record. Both are open design decisions.
- Two files with the same Document ID stop the sync with an error that names both. The person decides
  which version stays; the program never guesses by date.

## Troubleshooting (found while testing on a laptop, 2026-11-20)

| Symptom | Cause | Fix |
|---|---|---|
| `ask.py: error: unrecognized arguments` | the question was typed without quotes | fixed: `ask.py` now joins all words; quotes are still the clean way |
| A 5-second script takes 6–11 minutes | a local LLM (Ollama, ~3.5 GB RAM, 100% CPU) was loaded at the same time, and Hugging Face checked the internet on every model load | run the RAG scripts with the LLM unloaded (`ollama stop <model>`), and after the one-time model download set `HF_HUB_OFFLINE=1` (rag_mini: 469 s busy, 41 s free, 32 s offline) |
| `HTTP Error 404` with `LLM_PROVIDER=ollama` | the default tag `gemma4:e4b` is not pulled | fixed in `src/rag_bank_docs/llm.py`: it picks a pulled chat model and says which; or set `LLM_MODEL` |

## Roadmap

1. LLM answer step (a local Ollama model first), evaluated with `--llm` over several runs; then
   an LLM-as-judge for paraphrases.
2. Grow the eval to ~50 questions with a held-out split; tune the threshold and MMR on one half only.
3. Refusal: a calibrated threshold plus the LLM's "Not found" rule, measured on 10+ unanswerable
   questions.
4. A cross-encoder reranker for "right table, wrong row" failures, if the LLM step does not fix them.
5. Roman Urdu / Urdu: a multilingual embedding model or query translation, judged on a Roman Urdu
   question set, not on one question.
6. Production shape: per-role access filters, document versioning, the manifest written to an
   audit store, and monitoring of "Not found" rates.

## Deploy

[deploy/README.md](deploy/README.md): Hugging Face Spaces (Docker image with CPU-only torch and
the model baked in) or Streamlit Community Cloud (entrypoint in `deploy/streamlit-cloud/`).
Only the fictional `data/policies/` documents are ever deployed, the demo runs without an LLM
(`RAG_DEMO_MODE=1`), and `scripts/predeploy_check.py` runs before every push.

## Recording the demo GIF

On Windows, [ScreenToGif](https://www.screentogif.com/) (free) records a part of the screen:

1. `streamlit run app.py`; browser window ~1200 px wide, zoom 100%, a clean profile.
2. ScreenToGif -> Recorder -> drag the frame over the app only, 10-15 fps.
3. Record 15-20 seconds: click a sample question, wait for the answer with [1], open
   "Context: what went into the prompt", then ask "What is the capital of France?" (Not found).
4. Editor: cut the waiting frames, then Save as GIF with fewer colours; keep it under ~5 MB so
   GitHub shows it inline. Save it as `docs/demo.gif`.
5. Look at every frame before committing: only the fictional documents, no other tabs, no
   notifications, nothing from work.

## Project layout

```
rag-bank-docs/
├── app.py                      Streamlit UI: chat, sources, context inspector, audit JSON; demo mode
├── data/policies/              4 fictional policy documents (the only data that is ever deployed)
├── eval/questions.jsonl        10 evaluation questions with expected sections and key facts (Day 14)
├── deploy/
│   ├── README.md               step by step: Hugging Face Spaces (Docker), Streamlit Community Cloud
│   ├── huggingface/            Dockerfile (CPU torch, model baked in) + Space card (README.md)
│   └── streamlit-cloud/        entrypoint + CPU-torch requirements + secrets example
├── docs/
│   ├── architecture.md         ADR-001 ... ADR-004
│   └── linkedin-p1-launch.md   launch post draft
├── results/                    day12-retrieval.md, day13-tuning.md, day14-eval.md (generated)
├── scripts/
│   ├── ask.py                  question -> answer with sources; --agentic, --public-only, --audit
│   ├── run_eval.py             10-question evaluation -> results/day14-eval.md (Day 14)
│   ├── predeploy_check.py      sample data only, no secrets, slim requirements (Day 14)
│   ├── compare_retrieval.py    keyword vs hashing vs model vs agent rewrite (Day 12)
│   ├── tune_context.py         threshold / sources / budget / MMR grid (Day 13)
│   ├── inspect_docs.py         document inventory + keyword baseline (Day 11)
│   └── rag_mini.py, context_mini.py, eval_mini.py   short "build it yourself" versions
├── src/rag_bank_docs/
│   ├── loader.py, chunker.py, embedder.py, vector_store.py, retriever.py
│   ├── answer.py, agentic.py, context_builder.py, pipeline.py, llm.py
│   └── evaluation.py           Run, score_case, summarize, run_pipeline, run_agentic (Day 14)
├── tests/                      test_loader, test_rag, test_context, test_eval (78 tests, offline)
├── requirements.txt            the app only (what a cloud host installs)
└── requirements-dev.txt        + Chroma, pypdf, FAISS for the command-line scripts
```

## Daily log

### Day 11: Why this project exists

An LLM is stateless and its context window is limited (book p. 187, 196–197). Day 11 in
`agent-from-scratch` handled the conversation itself (short-term memory: trimming and a running
summary). Policy documents are a different kind of memory: **semantic memory**, knowledge
about the world that the agent should look up rather than carry in every prompt (p. 190).
Today's four sample documents are about 2,000 tokens and would fit in one prompt; a real
policy library of a few hundred documents would not, and resending it on every question would
be slow and expensive even where it fits. So the agent will retrieve only the few sections a
question needs and cite them. The document metadata is part of the design from day one: the
classification decides who may see a document (a customer bot gets only `Public`), the
effective date decides which version is current, and the document ID and section number are
what a compliance reviewer checks.

### Day 12: Retrieval-augmented generation, then agentic RAG

The book's RAG has two stages (ch. 4, p. 203-205): **ingestion** embeds the documents once and
stores the vectors in a database (the agent's long-term memory), and **inference** embeds the
question with the same model, compares it with every stored vector by cosine similarity,
puts the most similar items into the prompt and lets the LLM answer from them. The book embeds
whole one-line documents; real policies need **chunking** first (my addition): one vector for a
whole policy blurs every topic in it, and a whole policy in the prompt wastes the context window.

What I measured (all-MiniLM-L6-v2, CPU):
- "I was charged twice, when do I get my money back?" shares no words with "Duplicate charge,
  same merchant and amount". The keyword baseline returns the fee table; the hashing embedder
  refuses (nothing above its threshold); the embedding model finds POL-CARD-007 §4 Timelines at
  rank 1 with 40-word chunks (cosine 0.43), but only at rank 6 with 80-word chunks, where the
  duplicate-charge row shares a chunk with other dispute types. **Chunk size changes what the
  model can find.**
- Scores are relative, not probabilities: the right chunk scored 0.43 and an off-topic fee
  notice 0.38. A threshold (0.30 here) turns "nothing relevant" into "Not found in the
  documents" (the book suggests a minimum similarity on p. 209); Day 13 tunes it.
- **Agentic RAG** (p. 213-216) makes search a tool. For "My dispute was rejected. Can I take it
  further, and how long will that take?" the agent searched three times: the user's words
  (card policy only), a rewrite in policy words (found the complaint policy's Escalation section,
  0.55), and a search inside POL-CX-002 because the card policy's §6 points to it. The cost:
  three embeddings and searches instead of one, and with an LLM planner, extra model calls.
- Rewriting is not free either: on the KYC question the rewritten query alone ranked the right
  section second. The agent keeps the results of every search, so the first search's hit is
  not lost.

Design decision: ADR-002 (section-aware 40-word chunks with 10 words overlap, a local
sentence-transformers model, Chroma with metadata filters, one index per audience, sync by
document hash, a similarity threshold and numbered citations).

### Day 13: Context engineering (what goes into the prompt, in what order, in how many tokens)

The book closes chapter 4 with context engineering (p. 223-237): the model sees far more than the
user's question (system prompt, history, past experiences, retrieved text, tools), and the output
can be improved either by changing the model or by optimising that input. Bigger windows do not
remove the problem: needle-in-a-haystack tests looked fine, but harder long-context benchmarks
(RULER and others) showed quality dropping as the context grows, and every extra token costs
money, latency and memory. So the goal is the right information, in the right place and format.

What I built: `context_builder.py` + `pipeline.py` (see ADR-003), a tuning script, an audit
manifest per answer, cleaner citations and a Streamlit UI (`app.py`).

What I measured (all-MiniLM-L6-v2; `results/day13-tuning.md`, 9 questions incl. 2 two-part ones):

| Setting | Correct context | Input tokens / question |
|---|---|---|
| Default: threshold 0.30, 3 sources, 350-token budget, MMR 0.7 | 8 / 9 | ~369 |
| 1 source only | 7 / 9 (a two-part question loses a part) | ~249 |
| 100-token budget | 7 / 9 | ~246 |
| Threshold 0.45 | 7 / 9 (duplicate-charge section dropped) | ~302 |
| Grid best: threshold 0.40, 2 sources, 200 tokens, MMR 0.5 | 8 / 9 | ~296 |
| All four documents in every prompt (not built, for scale) | everything is there | ~2,140 |

- The duplicate-charge question with a card number: the number is masked to `**** 4421` in the
  prompt and removed from the search query; 8 candidates become 5 sources after merging (the
  three Timelines chunks become one source, 2 repeated lines removed), MMR keeps 3: 322 source
  tokens, 494 input tokens. The system prompt's hash is the same for every question, so a
  provider can cache that prefix.
- Limits cannot rescue a weak retriever: the hashing fallback stays at 5/9 for every setting.
- The one miss (a rejected dispute -> escalation in the complaint policy) is a multi-hop
  question: `--agentic` handles it with a second, targeted search, not with a bigger context.

Design decision: ADR-003 (a context builder with a token budget, MMR, edge ordering, redaction,
tagged sources and a manifest per answer). Run the UI after `pip install streamlit` with
`streamlit run app.py`.

### Day 14: Evaluation and launch

Three days of "it works on my questions" end with a test the system did not see while it was
built. `eval/questions.jsonl` holds 10 questions with the sections that answer them and the facts
a correct answer must contain, including a card number (privacy), a two-part question, a
multi-hop question, an unanswerable one and a Roman Urdu one. `src/rag_bank_docs/evaluation.py`
scores each stage on its own (retrieval hit@1 / hit@3, context, citations, key facts, PII) and
names the first broken link of every failure; `scripts/run_eval.py` runs four systems and writes
`results/day14-eval.md`.

What I learned from it (numbers in the Evaluation table above):
- Retrieval with MiniLM is no longer the problem (9/9 hit@3); the extractive answer step is. That
  changes the plan: the next work is the answer step, not a bigger embedding model.
- The eval caught a privacy bug that three days of manual testing missed: the agentic path did not
  mask the card number. A privacy check belongs in every eval of a bank system.
- I did not tune anything on these 10 questions after seeing the results. Tuning on the test set
  would make the next number meaningless.

Launch work: a slim `requirements.txt` (the app) plus `requirements-dev.txt`, demo mode and an
opt-in model download for a cloud host, a Dockerfile and Space card for Hugging Face, an
entrypoint for Streamlit Community Cloud, `scripts/predeploy_check.py`, `deploy/README.md`, a
LinkedIn draft and ADR-004. Deploying and posting are done by hand, after a final review.
