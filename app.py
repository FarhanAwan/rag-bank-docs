"""Day 13: a small Streamlit UI for rag-bank-docs (policy Q&A with sources and a context inspector).

    pip install streamlit          # once (it is in requirements.txt)
    streamlit run app.py           # opens http://localhost:8501

The page: a chat box, the answer with [1] [2] citations and a Sources list, and three expanders
per answer: "Context" (what went into the prompt, token bar, what was dropped and why),
"Exact messages" (the prompt as sent) and "Audit record" (JSON manifest, downloadable).
The sidebar holds the limits tuned on Day 13: threshold, candidates, max sources, token budget,
MMR lambda, and the audience (staff = all documents, customer = Public documents only).

Streamlit is imported only inside main(), so the helpers below (build_pipeline, settings_from,
answer_view) import and test without Streamlit installed: see tests/test_context.py.

Day 14 (public demo): RAG_DEMO_MODE=1 hides the LLM switch (answers stay extractive, so no API
key, no cost, and no text leaves the host) and shows a "fictional documents only" banner.
RAG_ALLOW_DOWNLOAD=1 lets the embedding model download once on a host with an empty cache.
Deploy steps: deploy/README.md.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from rag_bank_docs.context_builder import ContextSettings  # noqa: E402
from rag_bank_docs.llm import make_llm  # noqa: E402
from rag_bank_docs.pipeline import RagPipeline  # noqa: E402

DATA = ROOT / "data" / "policies"
SAMPLES = [
    "I was charged twice, when do I get my money back?",
    "How much is the SMS alert fee?",
    "Can staff ask the customer for the CVV?",
    "How much does a cheque book cost, and does a standard savings account get one?",
    "What is the capital of France?",
]


def demo_mode():
    """Public demo switch (deploy/README.md): no LLM toggle, a privacy banner."""
    return os.environ.get("RAG_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")


DEMO_BANNER = ("Public demo with four FICTIONAL policy documents of an imaginary \"Demo Bank\". "
               "Answers are quoted from those documents (no LLM). Do not type real customer data.")


def build_pipeline(embedder_kind="auto", public_only=False, use_llm=False):
    """One pipeline per (embedder, audience). In-memory store: the 4 sample docs index in seconds.
    use_llm=False keeps answers extractive (no model needed, nothing leaves the machine)."""
    llm = make_llm() if use_llm else None
    return RagPipeline.from_folder(DATA, embedder_kind=embedder_kind, public_only=public_only, llm=llm)


def settings_from(values):
    """Sidebar values -> ContextSettings. MMR lambda 1.0 means 'off' in the UI (plain top-k)."""
    lam = values.get("mmr_lambda", 0.7)
    return ContextSettings(fetch_k=values.get("fetch_k", 8), min_score=values.get("min_score"),
                           max_sources=values.get("max_sources", 3),
                           max_context_tokens=values.get("max_context_tokens", 350),
                           mmr_lambda=None if lam is None or lam >= 1.0 else lam,
                           history_turns=values.get("history_turns", 2))


def answer_view(result):
    """Everything the page shows for one answer, as plain data (testable without Streamlit)."""
    pack = result.pack
    body, refs = result.rendered()
    t = pack.tokens
    return {
        "answer": body,
        "sources": refs,
        "mode": result.mode,
        "warning": result.metadata.get("citation_warning", ""),
        "context_rows": [{"id": s.label, "section": s.citation, "score": s.score, "rank": s.rank,
                          "tokens": s.tokens, "chunks": " + ".join(s.chunk_ids),
                          "cut": "yes" if s.truncated else ""} for s in pack.sources],
        "dropped_rows": pack.dropped,
        "token_rows": [{"part": k, "tokens": t[k]} for k in ("system", "history", "sources", "question")],
        "token_line": (f"input {t['total_input']} tokens (sources {t['sources']} of {t['budget_sources']} "
                       f"budget) + {t['reserve_output']} reserved for the answer, window {t['window']}"),
        "trace": pack.trace,
        "flags": pack.flags,
        "messages": pack.messages,
        "manifest_json": json.dumps(result.manifest(), indent=2, ensure_ascii=False),
        "prefix_hash": pack.prefix_hash,
    }


def main():
    import streamlit as st                      # only here: the rest of the file runs without it

    st.set_page_config(page_title="rag-bank-docs", layout="wide")
    st.title("Demo Bank policy assistant")
    demo = demo_mode()
    if demo:
        st.info(DEMO_BANNER)
    st.caption("Fictional policies, local embeddings. Answers quote the documents and cite them; "
               "\"Not found in the documents\" when nothing relevant is retrieved.")

    with st.sidebar:
        st.header("Settings")
        audience = st.radio("Audience", ["Staff (all documents)", "Customer (Public only)"])
        chat_key = f"chat: {audience}"           # one chat per audience: staff answers quote Internal text
        embedder_kind = st.selectbox("Embedder", ["auto", "st", "hash"],
                                     help="auto = MiniLM if cached, else the hashing fallback")
        use_llm = False if demo else st.toggle("Use an LLM (LLM_PROVIDER)", value=False,
                                               help="Off = extractive answers, nothing leaves the machine")
        get_pipeline = st.cache_resource(build_pipeline)
        pipe = get_pipeline(embedder_kind, audience.startswith("Customer"), use_llm)
        st.subheader("Context limits")
        values = {
            "min_score": st.slider("Threshold (min cosine)", 0.0, 0.6,          # MiniLM 0.30, hashing 0.15
                                   pipe.retriever.embedder.default_min_score, 0.05),
            "fetch_k": st.slider("Candidates fetched", 1, 15, 8),
            "max_sources": st.slider("Max sources in the prompt", 1, 6, 3),
            "max_context_tokens": st.slider("Token budget for sources", 50, 1000, 350, 50),
            "mmr_lambda": st.slider("MMR lambda (1.0 = off)", 0.0, 1.0, 0.7, 0.1),
            "history_turns": st.slider("Chat turns kept", 0, 5, 2),
        }
        if st.button("Clear chat"):
            st.session_state[chat_key] = []

    settings = settings_from(values)
    st.caption(f"Embedder: {pipe.retriever.embedder.name} · {pipe.retriever.store.count()} chunks indexed")

    chat = st.session_state.setdefault(chat_key, [])
    cols = st.columns(len(SAMPLES))
    picked = None
    for col, q in zip(cols, SAMPLES):
        if col.button(q[:38] + ("..." if len(q) > 38 else ""), help=q):
            picked = q
    question = st.chat_input("Ask about the policies") or picked

    for turn in chat:                            # earlier turns
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["view"]["answer"])

    if question:
        history = []
        for turn in chat:
            history += [{"role": "user", "content": turn["question"]},
                        {"role": "assistant", "content": turn["raw"]}]
        result = pipe.ask(question, history=history, settings=settings)
        view = answer_view(result)
        chat.append({"question": result.question, "raw": result.text, "view": view})
        with st.chat_message("user"):
            st.write(result.question)
        with st.chat_message("assistant"):
            st.markdown(view["answer"])
            if view["sources"]:
                st.markdown("**Sources**\n" + "\n".join(f"- {r}" for r in view["sources"]))
            if view["warning"]:
                st.warning(view["warning"])
            if view["flags"]["injection_lines"]:
                st.error(f"{len(view['flags']['injection_lines'])} instruction-like line(s) removed "
                         "from the retrieved text")
            st.caption(f"{view['mode']} · {view['token_line']}")
            with st.expander("Context: what went into the prompt"):
                st.dataframe(view["context_rows"], width="stretch")
                st.bar_chart({r["part"]: r["tokens"] for r in view["token_rows"]})
                st.write("Steps:")
                st.code("\n".join(view["trace"]) or "-", language=None)
                if view["dropped_rows"]:
                    st.write("Dropped:")
                    st.dataframe(view["dropped_rows"], width="stretch")
            with st.expander("Exact messages sent to the model"):
                for m in view["messages"]:
                    st.markdown(f"**{m['role']}**")
                    st.code(m["content"], language=None)
            with st.expander("Audit record (context manifest)"):
                st.caption(f"Stable prefix hash {view['prefix_hash']}: identical for every question, "
                           "so the provider can cache it.")
                st.code(view["manifest_json"], language="json")
                st.download_button("Download JSON", view["manifest_json"],
                                   file_name="context-manifest.json", mime="application/json")


if __name__ == "__main__":
    main()
