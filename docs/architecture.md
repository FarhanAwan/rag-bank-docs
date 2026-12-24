# Architecture notes: rag-bank-docs

Written the way a solution architect records decisions: context, options, decision,
trade-offs, risks. One entry per design change.

## Final summary (Day 30, 2026-11-21)

**The system in one paragraph.** A local retrieval-augmented assistant that answers questions about four
fictional bank policies and cites the document and section for every claim. Ingestion splits policies into
section-aware 40-word chunks (10 overlap), embeds them with a local all-MiniLM-L6-v2 model and stores them
in Chroma with metadata, one index per audience (a public-only index for public questions). At question
time a context builder masks card and ID numbers before search, applies a similarity threshold ("Not
found" below it), merges and de-duplicates sections, runs MMR under a token budget, orders sources and
writes a manifest with prefix and context hashes; an agentic mode re-searches for multi-hop questions. A
10-question eval scores every stage separately (hit@k, context, citations, key facts, PII).

| Decision | Choice | ADR |
|---|---|---|
| Approach | local RAG with cited sources, not fine-tuning or a hosted search | [ADR-001](#adr-001-day-11-answer-policy-questions-with-local-retrieval-augmented-generation-and-cited-sources) |
| Chunks, embeddings, store | section-aware 40-word chunks, local MiniLM, Chroma with metadata filters, one index per audience | [ADR-002](#adr-002-day-12-section-aware-40-word-chunks-a-local-minilm-embedding-model-chroma-with-metadata-filters-one-index-per-audience) |
| Context | builder with budget, MMR, edge ordering, redaction, tagged sources and a manifest per answer | [ADR-003](#adr-003-day-13-a-context-builder-with-a-token-budget-mmr-edge-ordering-redaction-tagged-sources-and-a-manifest-per-answer) |
| Evaluation and launch | stage-by-stage eval on a fixed set; public demo with fictional data and no LLM | [ADR-004](#adr-004-day-14-evaluate-every-stage-separately-on-a-fixed-question-set-and-launch-a-public-demo-that-holds-only-fictional-data-and-calls-no-llm) |

**Known limits.**
- Ten questions is a smoke test: retrieval hit@3 is 9/9, yet only 4/10 pass end to end (5/10 agentic)
  because the answer step is extractive; no LLM answer step was evaluated.
- Key facts are matched as text, so a correct paraphrase counts as a miss.
- Four short documents; no PDFs with tables, scans, versions or per-role access rights.
- Not deployed: the Docker / Streamlit Cloud files are ready but were never used. The UI runs locally
  (demo GIF of 2026-11-22 in `docs/demo.gif`).

**Next steps.**
1. Add the LLM answer step (local model first) and score it with `run_eval.py --llm` over several runs,
   then a calibrated LLM-as-judge for paraphrases.
2. Grow the eval to ~50 questions with a held-out half; tune threshold and MMR on one half only.
3. Hybrid search plus a cross-encoder reranker; refusal measured on 10+ unanswerable questions.
4. Production shape: per-role filters, document versions, manifests in an audit store.

## ADR-001 (Day 11): Answer policy questions with local retrieval-augmented generation and cited sources

**Context.** Branch and call-centre staff ask policy questions all day ("How long does a
duplicate-charge refund take?", "Which documents does a high-risk customer need?"). The answers
are in policy documents, procedures and fee schedules that change several times a year. The
answer must be correct for the current version, show where it came from (document ID and
section) so staff and auditors can check it, and say "not found" instead of guessing. The
documents are internal: they may not be sent to an outside service without approval, and some
are not for every audience (a customer-facing bot may see only public documents). A model's
context window is limited and long prompts cost money and attention (book p. 196–197), so
pasting the whole library into every prompt does not scale.

**Options.**
1. **Long context:** put all documents in the prompt on every question. Simple and fine for a
   handful of short documents (today's sample is ~2,000 tokens), but the cost and latency grow
   with the library, every question resends every document (including ones the user may not
   see), and citations are harder to enforce.
2. **Fine-tune a model on the documents** (parametric memory, p. 191). Knowledge goes into the
   weights, where it cannot be cited, updated on the day a policy changes, or removed for one
   audience; the book notes that what gets retained is not predictable.
3. **Retrieval-augmented generation, local:** split documents into chunks with metadata, embed
   them with a local model (sentence-transformers), store them in a local vector store (Chroma;
   FAISS for comparison), retrieve the top few chunks for each question, and let the LLM answer
   only from them, with citations.
4. **Managed cloud search / RAG service.** Fast to start and well operated, but documents and
   embeddings leave the bank's environment; needs a data-residency and vendor review first.

**Decision.** Option 3. The pipeline is: load (with metadata) → filter by classification for the
audience → chunk by section → embed locally → store with metadata → retrieve top-k → answer with
citations, or "not found in the documents" when nothing relevant is retrieved. The LLM is called
through the `agent-from-scratch` wrapper, so it can be a local model (Ollama) or an approved API
model by configuration. A keyword baseline is kept as the comparison point for every change.

**Trade-offs.**
- Plus: only a few hundred tokens of context per question; documents and embeddings stay on
  the machine; updating a policy means re-indexing one file; every answer is checkable; the
  audience filter happens before retrieval.
- Minus: more moving parts than option 1 (chunking, an index to keep in sync, an embedding
  model to choose); answers can only be as good as retrieval, so a wrong chunk gives a
  confident wrong answer; a local embedding model is weaker than the best hosted ones.

**Risks and next steps.**
- *Wrong or missing retrieval:* measured on Day 14 with a small evaluation set of questions
  and their expected sources; a similarity threshold produces "not found" instead of a guess.
- *Stale versions:* index the effective date and document ID; when a new version arrives,
  replace the old chunks rather than keeping both.
- *Access control:* filter by classification (and later by role) at load and query time, never
  by asking the model to hide things.
- *Prompt injection inside documents:* retrieved text is data, not instructions; the system
  prompt says so, and tools stay out of this project.
- *PII:* policy documents should not contain customer data; if a client's documents do, mask
  them before indexing and agree a retention rule for the index.

## ADR-002 (Day 12): Section-aware 40-word chunks, a local MiniLM embedding model, Chroma with metadata filters, one index per audience

**Context.** ADR-001 chose local RAG. Day 12 builds it, which forces four choices: how to cut
documents into chunks, which embedding model, which vector store, and how the index stays
correct when a policy changes or an audience may not see a document. The documents are short,
numbered policies with many tables; answers must cite "document ID §section"; the course
machine has no GPU and no internet access for the code (models only from the local cache).

**Options considered.**
1. *Chunking:* one chunk per document (the book's example, p. 207-208, uses one-line documents);
   one chunk per section; fixed-size windows of N tokens; **section-aware windows** (cut between
   lines and sentences, never across a section, overlap made of whole lines, table header
   repeated in every chunk that holds table rows).
2. *Embedding model:* a hosted embedding API (best quality, but policy text leaves the bank);
   **a small local sentence-transformers model** (`all-MiniLM-L6-v2`, 384 dimensions, CPU); a
   larger local or multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`, for Urdu / Roman
   Urdu questions); a word-hashing vectorizer (no model at all).
3. *Vector store:* numpy in memory; **Chroma** (embedded, persisted to a folder, metadata
   filters, approximate HNSW search); FAISS (fast exact or approximate search, but no metadata,
   filters must be built around it); a server database (pgvector, SQL Server 2025 vector type,
   Qdrant, Elasticsearch) for production scale and shared access.
4. *Access control:* filter in the prompt ("do not reveal internal documents"); a metadata
   filter at query time; **separate indexes per audience plus a query-time filter**.

**Decision.**
- Section-aware chunks, **max 40 words, 10 words overlap** (whole lines). Measured on seven
  questions with known answers (`results/day12-retrieval.md`): the model ranked the correct
  section first on 7/7 with 40-word chunks and 6/7 with 80-word chunks; 30 words also scored 7/7
  but creates 54 chunks instead of 39 for the same text. Each chunk is embedded with a short
  header ("Card Transaction Disputes Policy > Timelines") and table rows spelled out as
  "Column: value" sentences; the chunk text itself is what the LLM reads and what is cited.
- `all-MiniLM-L6-v2` on CPU, loaded only from the local cache (download once, then offline).
  The hashing embedder stays as an offline fallback and for fast tests, clearly labelled as
  word matching.
- Chroma, persisted in `index/` (git-ignored), with our own vectors (Chroma's default embedder is
  never used, so nothing is downloaded and the model choice stays ours). One collection per
  embedding model: vectors of different models must never be mixed. numpy and FAISS stores
  implement the same interface for tests and comparison.
- A customer-facing deployment gets its **own index built only from Public documents**
  (`--public-only` -> `index/chroma-public`), and every query also carries a classification
  filter. The prompt never does access control.
- `sync()` compares a hash of each document's text and the chunking settings with what is
  indexed: changed documents are deleted and re-indexed (never two versions side by side),
  removed documents are deleted, unchanged ones are reused. The report is an audit line.
  Two files with the same Document ID stop the sync with an error before anything is written.
- A similarity threshold (0.30 for MiniLM, 0.15 for hashing) below which the answer is "Not
  found in the documents"; numbered sources `[S1]` in the prompt; a check that the answer cites
  a source that exists.
- Agentic RAG (search as a tool, query rewrite, follow a reference to another document, at most
  4 searches) is available with `--agentic`; vanilla RAG stays the default because it is one
  search, cheaper and easier to audit.

**Trade-offs.**
- Small chunks find the exact table row but carry less context; the answer can miss a condition
  stated in the next paragraph. Overlap helps only at boundaries and duplicates text in the
  prompt (the extractive answerer removes repeated lines).
- MiniLM is small (384 numbers, ~90 MB) and English-only; scores are modest (0.43 for the right
  chunk vs 0.38 for an off-topic one), so the threshold has little margin. A larger or
  multilingual model costs memory and CPU time at indexing and query time.
- Chroma's HNSW search is approximate; at 39 chunks it returns the same top chunks as exact
  numpy search (unit test), but recall must be checked again at production size.
- The agent's query rewrite helped the duplicate-charge and the multi-hop questions and hurt the
  KYC question when used alone; agentic RAG costs 2-4 searches (and, with an LLM planner, extra
  model calls) per question.

**Risks and next steps.**
- *Threshold and chunk size tuned on seven questions:* Day 13 tunes top-k, chunk size and the
  threshold; Day 14 measures on a larger evaluation set with expected sources.
- *Embedding model changes* (new version, different model) require a full re-index into a new
  collection; the collection name includes the model name so this cannot happen silently.
- *Index contains document text:* it inherits the documents' classification; on a server it
  needs the same access control, encryption and retention as the documents.
- *Production scale:* hundreds of thousands of chunks and many users need a server vector store
  (pgvector or SQL Server's vector type keep it inside the bank's existing database estate),
  hybrid search (keywords + vectors, book p. 204) for IDs like "POL-CX-002", and re-ranking.

## ADR-003 (Day 13): A context builder with a token budget, MMR, edge ordering, redaction, tagged sources and a manifest per answer

**Context.** Day 12 pasted the top-3 chunks into the prompt as they came: overlapping chunks of
one section repeated the same lines, three chunks could say the same thing, a question with a
card number sent that number to the embedder and the prompt, and nothing recorded what the
model had actually seen. The book's chapter 4 ends on context engineering (p. 223-237): the
quality of the output depends on the whole input, not only the user's prompt; a bigger window
is not a reason to fill it (needle-in-a-haystack hides the drop that RULER and later work found,
"context rot", p. 226-228); cost, latency and memory grow with every token (p. 228); and the
context is the specification of what the agent did (p. 237). A bank adds three constraints:
personal data must be minimised, documents edited by many people may carry instructions, and
an auditor must be able to reconstruct any answer.

**Options considered.**
1. *How much context:* fill the window ("the model will find it"); a fixed top-k; **a token
   budget plus a maximum number of sources**, after a similarity threshold.
2. *Redundancy:* none; exact deduplication; **merge overlapping chunks of a section + drop near
   duplicates (cosine >= 0.95) + Maximal Marginal Relevance** (book p. 232-235); a cross-encoder
   reranker (better relevance, one more model to host: later).
3. *Order:* retrieval rank; **edge order** (best first, second best last, weakest in the middle:
   the "lost in the middle" effect, p. 236).
4. *Prompt format:* numbered plain text; **`<source id="S1" doc=... section=... effective=...>`
   blocks** that separate data from instructions, after a stable system prompt.
5. *Audit:* log the answer only; **log a manifest per answer**: redacted question, settings,
   document IDs, sections, chunk IDs, scores, effective dates, token counts, dropped candidates
   with the reason, flags, and hashes of the stable prefix and of the whole context.

**Decision.**
- `context_builder.build_context()` runs, in this order: redact (card numbers keep the last 4,
  CNIC, IBAN), threshold (0.30 MiniLM / 0.15 hashing), injection tripwire (instruction-like lines
  removed and flagged), merge by section, near-duplicate drop, MMR (lambda 0.7) to at most
  **3 sources**, a **350-token source budget** capped by the window room (window - output
  reserve - system - history - question), line-level cut of the last source when it does not fit
  (table header kept), edge ordering, then the messages: system prompt, last 2 chat turns
  (redacted), user message with `<source>` blocks and the question.
- The embedder never sees identifiers: retrieval uses the redacted question with the masked
  identifiers removed (`search_query()`).
- Citations: the model cites `[S1]`; the UI shows `[1]`, `[2]` numbered by first use and a Sources
  list of only the cited sources, with title and effective date; unknown labels become `[?]` and
  raise a warning.
- `RagPipeline` is the single path used by `scripts/ask.py`, `scripts/tune_context.py` and the
  Streamlit app; `result.manifest()` is the audit record (`ask.py --audit file.json`, the app's
  download button).

**Evidence (`results/day13-tuning.md`, 9 questions: 7 one-fact incl. one with no answer, 2
two-part).** With MiniLM the default reaches 8/9 correct contexts at ~369 input tokens per
question; one source or a 100-token budget drops a part of the two-part cheque-book question
(7/9); a threshold of 0.45 loses the duplicate-charge section. The grid's best (threshold 0.40,
2 sources, 200-token budget, MMR 0.5) also scores 8/9, at ~296 tokens. The remaining miss
(rejected dispute -> escalation in another document) needs the agentic multi-hop search of
ADR-002, not a bigger context. The hashing fallback scores 5/9 whatever the limits: limits
cannot fix a weak retriever.

**Trade-offs.**
- The defaults (0.30 / 3 sources / 350 tokens) are deliberately looser than the grid's best:
  nine questions are too few to tune a threshold to two decimals, and a missing section costs
  more (a wrong answer) than ~70 extra tokens. Day 14's evaluation set decides.
- Merging a section brings its sibling chunks along (more complete tables, ~30 more source
  tokens per question than Day 12's raw chunks).
- MMR adds a different document for diversity; on the duplicate-charge question it swapped the
  "Reporting window" section (0.81 similar to the Timelines section) for the fee table, which the
  question does not need. Lambda is a tuning knob, not a free win (MMR 0.5 lost a question).
- The injection tripwire is a regex and catches only obvious phrasing. The real controls are the
  tagged sources plus rule 4 of the system prompt, read-only tools, human approval for any
  action, and review of who can publish documents into the index.
- Edge ordering matters little at ~500 tokens; it is cheap insurance for longer contexts.

**Risks and next steps.**
- Token counts are estimates (4 characters = 1 token); use the provider's tokenizer or usage
  numbers before quoting costs to a client.
- The manifest holds the redacted question and document identifiers, not document text; a full
  replay needs the document versions (their hashes are in the index metadata) and must follow
  the bank's retention policy.
- A cross-encoder reranker and an LLM compressor of retrieved text (Search-o1 style, p. 232) are
  not built; both add latency and need an evaluation first.

## ADR-004 (Day 14): Evaluate every stage separately on a fixed question set, and launch a public demo that holds only fictional data and calls no LLM

**Context.** Days 11-13 were checked with the questions used while building (7, then 9), so the
numbers flattered the system. Before showing the project to anyone it needs a test it was not
tuned on, and a way to see *where* an answer goes wrong: a RAG answer can fail at retrieval
(wrong section), at context building (section retrieved but dropped by the threshold, MMR or the
budget), at the answer step (right context, wrong quote or wrong citation), or on privacy (an
identifier reaches the prompt). A public demo of a bank project adds its own risks: real data in
a public repo, an API key behind a public page, and a heavy image that a free host cannot build.

**Options considered.**
1. *What to score:* end-to-end "is the answer right" only; **stage by stage: hit@1 / hit@3,
   context coverage, citation correctness, key facts, PII**, plus the first broken stage.
2. *How to judge the answer:* human review only; an LLM-as-judge; **key facts matched as
   phrases** (deterministic, offline, but blind to paraphrases).
3. *Question set:* reuse the tuning questions; **a new fixed set of 10** covering the risky kinds
   (identifier, two-part, multi-hop, unanswerable, Roman Urdu); a large set written with the business.
4. *Demo:* screenshots only; a demo with an LLM and a key; **an extractive demo on the fictional
   documents** (Hugging Face Docker Space with the model baked in, or Streamlit Community Cloud
   with an opt-in first-start download).

**Decision.**
- `eval/questions.jsonl` (10 questions, expected sections per part, also-acceptable citations,
  key facts, PII strings) and `evaluation.py` (`score_case`, `summarize`, runners for the pipeline
  and the agent); `scripts/run_eval.py` compares hashing, MiniLM, MiniLM + agent and the
  multilingual model and writes `results/day14-eval.md`. A test checks that every key fact exists
  in its expected section, so the set itself cannot be wrong silently.
- No tuning on these 10 questions. They are the held-out check; changes are made for reasons
  found in the failures and then re-measured on new questions.
- Launch: `requirements.txt` is only the app (numpy, sentence-transformers, streamlit); CPU-only
  torch in both deploy recipes; `RAG_DEMO_MODE=1` removes the LLM switch; `RAG_ALLOW_DOWNLOAD=1`
  is the only way the code downloads a model; the Dockerfile copies an allow-list of paths;
  `scripts/predeploy_check.py` blocks a push with stray data, secrets or a heavy requirements file.

**Evidence (`results/day14-eval.md`, extractive answers).** MiniLM + pipeline: hit@3 9/9, context
8/10, citations 7/10, key facts 4/10, passed 4/10, ~419 input tokens. MiniLM + agent: context 9/10,
passed 5/10. Hashing: hit@3 5/9, passed 4/10 (its passes are the easy keyword questions).
Multilingual MiniLM: passed 3/10. Failure stages for the app's path: answer 4 (q03, q05, q06, q09),
context 1 (q07, multi-hop), refusal 1 (q08: a 0.35 match above the 0.30 threshold). The PII check
found that `AgenticRAG.run()` sent the raw card number to the embedder and the prompt; it now
masks first like the pipeline (1 leak -> 0), with a regression test.

**Trade-offs.**
- Phrase-matched key facts are cheap and repeatable but count a correct paraphrase as a miss and
  a quote that contains the fact plus a wrong statement as a hit. Fine for extractive answers;
  an LLM generator needs a judge (with its own calibration) or human review.
- Ten questions find failure modes, not small differences: 4/10 vs 5/10 is one question.
- The demo shows extractive answers, which look worse than an LLM's. That is deliberate: no key,
  no cost, no text sent anywhere, and the page shows exactly what retrieval found.
- Baking the model into the Docker image makes the image larger (roughly 1-2 GB with CPU torch) but the start fast and offline;
  the Community Cloud route downloads ~90 MB on first start and sleeps when idle.

**Risks and next steps.**
- The answer step is the bottleneck. Next: an LLM generator evaluated with `--llm` over several
  runs, then a judge for paraphrases; a reranker only if "right table, wrong row" remains.
- Refusal: the threshold alone let an unanswerable banking question through. Add more
  unanswerable questions and measure the LLM's "Not found" rule before trusting it.
- Before any client use, the question set must come from the client's real questions (masked),
  with acceptance thresholds agreed per stage (for example: hit@3 >= 95%, zero PII leaks,
  refusal on >= 90% of out-of-scope questions).
