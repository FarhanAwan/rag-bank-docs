# Architecture notes: rag-bank-docs

Written the way a solution architect records decisions: context, options, decision,
trade-offs, risks. One entry per design change.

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
