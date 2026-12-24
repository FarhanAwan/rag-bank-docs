"""Run from the repository root:  python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rag_bank_docs import load_documents  # noqa: E402
from rag_bank_docs.keyword_baseline import search  # noqa: E402

DATA = ROOT / "data" / "policies"


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.docs = load_documents(DATA)
        self.by_id = {d.doc_id: d for d in self.docs}

    def test_all_sample_documents_load_with_metadata(self):
        self.assertEqual(len(self.docs), 4)
        for d in self.docs:
            self.assertIn("classification", d.metadata, d.doc_id)
            self.assertIn("effective_date", d.metadata, d.doc_id)
            self.assertGreaterEqual(len(d.sections), 5, d.doc_id)

    def test_sections_keep_their_numbers_for_citations(self):
        doc = self.by_id["POL-CARD-007"]
        timelines = next(s for s in doc.sections if s.heading == "Timelines")
        self.assertEqual(doc.cite(timelines), "POL-CARD-007 §4 Timelines")
        self.assertIn("45 calendar days", timelines.text)

    def test_public_only_filter_drops_internal_documents(self):
        public = load_documents(DATA, allowed_classifications={"Public"})
        self.assertEqual([d.doc_id for d in public], ["SOC-RET-2026H2"])

    def test_an_empty_allow_list_allows_nothing(self):
        self.assertEqual(load_documents(DATA, allowed_classifications=set()), [])

    def test_keyword_baseline_finds_the_fee_table(self):
        score, doc, sec = search(self.docs, "What is the fee for SMS alerts?")[0]
        self.assertEqual((doc.doc_id, sec.number), ("SOC-RET-2026H2", "4"))


if __name__ == "__main__":
    unittest.main()
