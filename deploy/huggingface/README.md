---
title: Demo Bank Policy Assistant
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
short_description: RAG over 4 fictional bank policies, with citations
---

# Demo Bank policy assistant (rag-bank-docs)

Ask a question about four **fictional** policy documents of an imaginary "Demo Bank" (card
disputes, KYC, fees, complaints) and get a short answer quoted from the documents, with the
document ID and section, or "Not found in the documents".

- Local embeddings (all-MiniLM-L6-v2, baked into the image), in-memory vector search, a context
  builder (threshold, MMR, token budget), citations and an audit record per answer.
- Answers are extractive (no LLM) in this demo: no API key, no cost, nothing sent elsewhere.
- The documents are written for a learning project; they are not any real bank's policies and
  not regulatory guidance. Do not type real customer data.

Source code and evaluation: https://github.com/FarhanAwan/rag-bank-docs
