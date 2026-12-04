# rag-bank-docs

Ask questions about a bank's policy documents and get a short answer **with its sources**
(document ID and section), or an honest "Not found in the documents".

Work in progress: Day 1 of 4. Design decisions: [docs/architecture.md](docs/architecture.md).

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
