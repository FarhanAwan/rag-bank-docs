# LinkedIn post #3: P1 launch (DRAFT, not posted)

Status: draft written on Day 14 of the course. Review it, change two or three lines into your
own words, add the links, attach the demo GIF, and post it yourself when the demo works.
Numbers come from `results/day14-eval.md` (10 questions, extractive answers, no LLM).

---

Week 2 of 4: I built a bank-policy assistant that cites its sources, and an evaluation that told me where it breaks.

rag-bank-docs answers staff questions about four fictional "Demo Bank" policies (card disputes, KYC, fees, complaints) with the document ID and section, or says "Not found in the documents". Everything runs locally: a small embedding model on CPU, a local vector store, no document leaves the machine.

What I built in four days:
- Section-aware chunking (40 words, 10 overlap). With 80-word chunks the right section dropped from rank 1 to rank 6.
- A context builder: card numbers masked before anything else, a similarity threshold, MMR for diverse sources, a 350-token budget, and an audit record of exactly what the model saw.
- Agentic RAG: the agent rewrites customer words into policy words and follows a reference from the card policy into the complaint policy.

Then a 10-question evaluation, scored at every stage (retrieval, context, citations, key facts, privacy):
- Retrieval with all-MiniLM-L6-v2: the right section in the top 3 for 9 of 9 answerable questions (the offline keyword-style fallback: 5 of 9).
- End to end, only 4 of 10 fully passed (5 of 10 with the agent). Most failures were at the answer step: my offline "quote the closest line" answerer picks the wrong row of a correct table. Retrieval is no longer the bottleneck.
- A banking-sounding question with no answer in the documents ("profit rate on a term deposit") got a confident wrong table instead of a refusal. A threshold is not a refusal policy.
- The best catch: the agentic path sent the raw card number into the prompt. The pipeline masked it; the agent did not. A one-line privacy check in the eval found it, and a test now keeps it fixed.

Lesson: an eval that only says "4/10" is useless; one that says where each failure happens tells you what to build next (an LLM answer step, measured on the same questions).

Demo (fictional documents only): [demo link]
Code, eval and design notes: [GitHub link]

Studying with "An Illustrated Guide to AI Agents" by Maarten Grootendorst and Jay Alammar.

#RAG #AIAgents #LLM #Python #LearningInPublic

---

Before posting:
- [ ] Demo link works in a private browser window; the banner says the documents are fictional.
- [ ] GIF attached (10-20 seconds: a question, the answer with [1], the Sources list, the context inspector).
- [ ] Numbers still match `results/day14-eval.md` if you re-ran the eval.
- [ ] No client name, no real document, no screenshot of anything from work.
