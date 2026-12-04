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
