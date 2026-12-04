# rag-bank-docs

Ask questions about a bank's policy documents and get a short answer **with its sources**
(document ID and section), or an honest "Not found in the documents".

Work in progress: Day 3 of 4. Design decisions: [docs/architecture.md](docs/architecture.md).

Study companion: "An Illustrated Guide to AI Agents" by Maarten Grootendorst and Jay Alammar
(O'Reilly), chapter 4 (memory, RAG and context engineering). The code is my own; page
references point to the book.

**Sample data:** four short **fictional** policy documents in `data/policies/` (card disputes,
KYC, fees, complaint handling) for an imaginary "Demo Bank". They are written for this project;
they are not any real bank's policies and not regulatory guidance. Never commit real client
documents (`data/private/` is git-ignored).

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
