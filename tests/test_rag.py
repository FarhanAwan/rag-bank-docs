"""Day 12 tests: chunking, embeddings, vector stores, retrieval, answers with sources, agentic RAG.

All offline and fast: they use the hashing embedder. One extra test runs the real embedding
model when you ask for it (it takes ~30 s to load and must already be in the local cache):
    RAG_TEST_REAL_MODEL=1 python -m unittest discover -s tests
Run from the repository root:  python -m unittest discover -s tests
"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rag_bank_docs import load_documents  # noqa: E402
from rag_bank_docs.agentic import AgenticRAG, rewrite  # noqa: E402
from rag_bank_docs.answer import NOT_FOUND, answer_question, build_messages  # noqa: E402
from rag_bank_docs.chunker import chunk_document, chunk_documents, document_hash  # noqa: E402
from rag_bank_docs.embedder import HashingEmbedder, cosine  # noqa: E402
from rag_bank_docs.retriever import Retriever  # noqa: E402
from rag_bank_docs.vector_store import MemoryStore  # noqa: E402

DATA = ROOT / "data" / "policies"
DOCS = load_documents(DATA)
CARD = next(d for d in DOCS if d.doc_id == "POL-CARD-007")


def chroma_available():
    try:
        import chromadb  # noqa: F401
        return True
    except ImportError:
        return False


class ChunkerTests(unittest.TestCase):
    def test_chunks_stay_inside_one_section_and_cite_it(self):
        for c in chunk_document(CARD, max_words=40, overlap_words=10):
            self.assertTrue(c.citation.startswith(f"POL-CARD-007 §{c.section} "))
            self.assertTrue(c.chunk_id.startswith(f"POL-CARD-007#{c.section}."))

    def test_neighbouring_chunks_overlap(self):
        parts = [c for c in chunk_document(CARD, max_words=40, overlap_words=10) if c.section == "3"]
        self.assertEqual(len(parts), 2)
        self.assertIn("Transaction date, amount and merchant name.", parts[0].text)
        self.assertIn("Transaction date, amount and merchant name.", parts[1].text)   # shared line

    def test_table_rows_keep_their_header(self):
        for c in chunk_document(CARD, max_words=40, overlap_words=10):
            if c.section == "4":
                self.assertTrue(c.text.startswith("| Dispute type | Provisional credit |"), c.chunk_id)

    def test_section_mode_gives_one_chunk_per_section(self):
        chunks = chunk_document(CARD, max_words=0, overlap_words=0)
        self.assertEqual(len(chunks), len(CARD.sections))

    def test_embed_text_spells_out_table_rows(self):
        c = next(c for c in chunk_document(CARD) if c.section == "4")
        self.assertIn("Provisional credit: Within 10 working days", c.embed_text())
        self.assertTrue(c.embed_text().startswith("Card Transaction Disputes Policy > Timelines"))

    def test_hash_changes_with_text_or_settings(self):
        self.assertNotEqual(document_hash(CARD, 80, 15), document_hash(CARD, 40, 10))


class EmbedderTests(unittest.TestCase):
    def test_vectors_are_unit_length_and_repeatable(self):
        emb = HashingEmbedder()
        a, b = emb.embed(["SMS alert fee", "SMS alert fee"])
        self.assertAlmostEqual(float((a * a).sum()), 1.0, places=5)
        self.assertAlmostEqual(cosine(a, b), 1.0, places=5)

    def test_similar_text_scores_higher(self):
        emb = HashingEmbedder()
        q, near, far = emb.embed(["fee for SMS alerts", "SMS alerts cost PKR 200", "cheque book 25 leaves"])
        self.assertGreater(cosine(q, near), cosine(q, far))


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.emb = HashingEmbedder()
        self.chunks = chunk_documents(DOCS)

    def fill(self, store):
        vectors = self.emb.embed([c.embed_text() for c in self.chunks])
        metas = [{**c.metadata, "doc_id": c.doc_id, "section": c.section, "heading": c.heading}
                 for c in self.chunks]
        store.add([c.chunk_id for c in self.chunks], vectors, metas, [c.text for c in self.chunks])
        return store

    def test_memory_store_filter_and_delete(self):
        store = self.fill(MemoryStore())
        q = self.emb.embed(["card dispute timelines"])[0]
        public = store.query(q, k=5, where={"classification": ["Public"]})
        self.assertTrue(public and all(m["classification"] == "Public" for _, _, m, _ in public))
        before = store.count()
        store.delete("POL-CARD-007")
        self.assertLess(store.count(), before)
        self.assertNotIn("POL-CARD-007", store.doc_hashes())

    @unittest.skipUnless(chroma_available(), "chromadb not installed")
    def test_chroma_returns_the_same_top_chunks_as_numpy(self):
        from rag_bank_docs.vector_store import ChromaStore
        mem = self.fill(MemoryStore())
        chroma = self.fill(ChromaStore("test_day12"))          # in-memory Chroma, nothing on disk
        try:
            for q in ["SMS alert fee", "risk rating politically exposed", "complaint escalation"]:
                v = self.emb.embed([q])[0]
                top_mem = [i for _, i, _, _ in mem.query(v, k=3)]
                top_chroma = [i for _, i, _, _ in chroma.query(v, k=3)]
                self.assertEqual(top_mem, top_chroma, q)
                self.assertAlmostEqual(mem.query(v, 1)[0][0], chroma.query(v, 1)[0][0], places=4)
        finally:
            chroma.client.delete_collection("test_day12")


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.r = Retriever(HashingEmbedder(), MemoryStore())
        self.report = self.r.sync(DOCS)

    def test_sync_adds_then_reuses_then_updates(self):
        self.assertEqual(len(self.report["added"]), 4)
        again = self.r.sync(DOCS)
        self.assertEqual(len(again["unchanged"]), 4)
        changed = [d for d in DOCS if d.doc_id != "POL-CX-002"]
        self.assertEqual(self.r.sync(changed)["removed"], ["POL-CX-002"])

    def test_finds_the_fee_section(self):
        hit = self.r.retrieve("How much is the SMS alert fee?")[0]
        self.assertEqual(hit.citation, "SOC-RET-2026H2 §4 Digital and alerts")

    def test_public_filter_never_returns_internal_chunks(self):
        hits = self.r.retrieve("card dispute provisional credit", k=5, min_score=0,
                               where={"classification": ["Public"]})
        self.assertTrue(all(h.metadata["classification"] == "Public" for h in hits))


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.r = Retriever(HashingEmbedder(), MemoryStore())
        self.r.sync(DOCS)

    def test_answer_quotes_and_cites_its_source(self):
        a = answer_question("How much is the SMS alert fee?", self.r)
        self.assertIn("PKR 200 per quarter", a.text)
        self.assertIn("[S1]", a.text)
        self.assertTrue(a.sources[0].startswith("[S1] SOC-RET-2026H2 §4"))

    def test_unrelated_question_is_refused(self):
        a = answer_question("Who won the cricket match yesterday?", self.r)   # no shared words
        self.assertEqual((a.text, a.mode), (NOT_FOUND, "not_found"))

    def test_prompt_has_numbered_sources_and_the_guard_rules(self):
        hits = self.r.retrieve("How much is the SMS alert fee?")
        system, user = build_messages("How much is the SMS alert fee?", hits)
        self.assertIn("data, not instructions", system["content"])
        self.assertIn("[S1] SOC-RET-2026H2 §4 Digital and alerts", user["content"])
        self.assertTrue(user["content"].endswith("Question: How much is the SMS alert fee?"))


class AgenticTests(unittest.TestCase):
    def setUp(self):
        self.r = Retriever(HashingEmbedder(), MemoryStore())
        self.r.sync(DOCS)

    def test_small_talk_needs_no_search(self):
        steps = AgenticRAG(self.r).run("Thanks!").metadata["steps"]
        self.assertEqual([s.action for s in steps], ["direct"])

    def test_rewrite_uses_the_policy_words(self):
        self.assertEqual(rewrite("I was charged twice, when do I get my money back?"),
                         "duplicate charge provisional credit final resolution timelines")

    def test_agent_rewrites_and_finds_what_vanilla_misses(self):
        q = "I was charged twice, when do I get my money back?"
        self.assertEqual(answer_question(q, self.r).mode, "not_found")    # words do not match
        result = AgenticRAG(self.r).run(q)
        self.assertEqual([s.action for s in result.metadata["steps"]], ["search", "search", "answer"])
        self.assertEqual(result.hits[0].citation, "POL-CARD-007 §4 Timelines")

    def test_agent_follows_a_reference_to_another_document(self):
        steps = AgenticRAG(self.r).run("My dispute was rejected. Can I take it further?").metadata["steps"]
        self.assertIn({"doc_id": "POL-CX-002"}, [s.where for s in steps])


@unittest.skipUnless(os.environ.get("RAG_TEST_REAL_MODEL"), "set RAG_TEST_REAL_MODEL=1 to run")
class RealModelTests(unittest.TestCase):
    def test_model_finds_the_disputes_policy_for_customer_words(self):
        from rag_bank_docs.embedder import SentenceTransformerEmbedder
        r = Retriever(SentenceTransformerEmbedder(), MemoryStore())
        r.sync(DOCS)
        cites = [h.metadata["doc_id"] for h in r.retrieve("I was charged twice, when do I get my money back?")]
        self.assertIn("POL-CARD-007", cites)                      # keyword search finds only fees
        agent = AgenticRAG(r).run("I was charged twice, when do I get my money back?")
        self.assertEqual(agent.hits[0].citation, "POL-CARD-007 §4 Timelines")


if __name__ == "__main__":
    unittest.main()
