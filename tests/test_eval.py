"""Day 14 tests: the evaluation set, the scorer, the eval script, the agentic PII fix, the
deploy switches and the pre-deploy check. Offline (hashing embedder), no Streamlit needed.
Run from the repository root:  python -m unittest discover -s tests
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rag_bank_docs import load_documents  # noqa: E402
from rag_bank_docs.agentic import AgenticRAG  # noqa: E402
from rag_bank_docs.answer import NOT_FOUND  # noqa: E402
from rag_bank_docs.embedder import HashingEmbedder, allow_download  # noqa: E402
from rag_bank_docs.evaluation import (Run, distinct_sections, has_fact, load_questions,  # noqa: E402
                                      run_agentic, run_pipeline, score_case, summarize)
from rag_bank_docs.pipeline import RagPipeline  # noqa: E402
from rag_bank_docs.retriever import Hit, Retriever  # noqa: E402
from rag_bank_docs.vector_store import MemoryStore  # noqa: E402

DOCS = load_documents(ROOT / "data" / "policies")
CASES = load_questions(ROOT / "eval" / "questions.jsonl")
SECTIONS = {f"{d.doc_id} §{s.number}": s.text for d in DOCS for s in d.sections}


def load_script(name, path=None):
    spec = importlib.util.spec_from_file_location(name, path or ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class QuestionSetTests(unittest.TestCase):
    def test_ten_questions_with_unique_ids_and_the_required_kinds(self):
        self.assertEqual(len(CASES), 10)
        self.assertEqual(len({c["id"] for c in CASES}), 10)
        self.assertEqual(sum(1 for c in CASES if not c["expected"]), 1)          # one refusal
        self.assertTrue(any(c["lang"] == "roman-ur" for c in CASES))
        self.assertTrue(any(c["pii"] for c in CASES))
        self.assertTrue(any(len(c["expected"]) == 2 for c in CASES))             # two-part / multi-hop

    def test_every_expected_section_exists(self):
        for c in CASES:
            for sec in [s for part in c["expected"] for s in part] + c["also_ok"]:
                self.assertIn(sec, SECTIONS, f"{c['id']}: {sec}")

    def test_every_key_fact_is_in_the_expected_sections(self):
        """A key fact that the documents do not contain would make the question unanswerable."""
        for c in CASES:
            if not c["expected"]:
                self.assertEqual(c["key_facts"], [NOT_FOUND.rstrip(".")])
                continue
            text = " ".join(SECTIONS[s] for part in c["expected"] for s in part)
            for fact in c["key_facts"]:
                self.assertTrue(has_fact(text, fact), f"{c['id']}: {fact!r}")


class ScorerTests(unittest.TestCase):
    CASE = {"id": "t1", "type": "two-part", "expected": [["A §1"], ["B §2"]], "also_ok": ["A §3"],
            "key_facts": ["2 working days", "PKR 1,000"], "pii": ["4111 1111 1111 1111"]}

    def run_(self, **kw):
        base = dict(ranked=["A §1", "C §9", "B §2"], context=["A §1", "B §2"],
                    answer="Within 2 working days [S1]; fee PKR 1,000 [S2].", cited=["A §1", "B §2"],
                    audit_text="card **** 1111")
        base.update(kw)
        return Run(**base)

    def test_a_perfect_run_passes(self):
        s = score_case(self.CASE, self.run_())
        self.assertTrue(s["passed"])
        self.assertEqual((s["hit@1"], s["hit@3"], s["stage"]), (True, True, "-"))

    def test_fact_match_respects_word_boundaries(self):
        self.assertFalse(has_fact("Within 12 working days", "2 working days"))
        self.assertFalse(has_fact("PKR 1,000,000", "PKR 1,000"))
        self.assertTrue(has_fact("fee:  pkr 1,000.", "PKR 1,000"))
        self.assertTrue(has_fact("Staff must\nnever ask for it", "must never ask"))

    def test_failure_stage_is_the_first_broken_link(self):
        miss = score_case(self.CASE, self.run_(ranked=["C §9", "D §1", "E §1"], context=["C §9"]))
        self.assertEqual(miss["stage"], "retrieval")
        part = score_case(self.CASE, self.run_(context=["A §1"]))
        self.assertEqual(part["stage"], "context")                          # second part missing
        answer = score_case(self.CASE, self.run_(answer="Within 2 working days [S1]."))
        self.assertEqual((answer["stage"], answer["facts_found"]), ("answer", 1))
        leak = score_case(self.CASE, self.run_(audit_text="card 4111111111111111"))
        self.assertEqual((leak["pii"], leak["stage"]), (False, "privacy"))

    def test_citations_must_be_expected_or_also_ok_and_real(self):
        self.assertTrue(score_case(self.CASE, self.run_(cited=["A §3"]))["citation"])
        self.assertFalse(score_case(self.CASE, self.run_(cited=["C §9"]))["citation"])
        self.assertFalse(score_case(self.CASE, self.run_(cited=[]))["citation"])
        self.assertFalse(score_case(self.CASE, self.run_(invalid=["S7"]))["citation"])

    def test_refusal_is_right_only_with_no_sources_and_not_found(self):
        case = {"id": "r", "type": "refusal", "expected": [], "also_ok": [], "key_facts": ["Not found in the documents"],
                "pii": []}
        good = score_case(case, Run(ranked=["A §1"], context=[], answer=NOT_FOUND, cited=[]))
        self.assertTrue(good["passed"])
        self.assertIsNone(good["hit@1"])
        bad = score_case(case, Run(ranked=["A §1"], context=["A §1"], answer="Rates: 5% [S1]", cited=["A §1"]))
        self.assertEqual((bad["passed"], bad["stage"]), (False, "refusal"))

    def test_summary_counts_hits_only_on_answerable_questions(self):
        refusal = {"id": "r", "type": "refusal", "expected": [], "also_ok": [], "key_facts": ["Not found in the documents"],
                   "pii": []}
        scores = [score_case(self.CASE, self.run_()),
                  score_case(refusal, Run(ranked=[], context=[], answer=NOT_FOUND, cited=[]))]
        s = summarize(scores)
        self.assertEqual((s["answerable"], s["hit@1"], s["passed"], s["pii_leaks"]), (1, 1, 2, 0))

    def test_distinct_sections_keep_the_best_score_order(self):
        hits = [Hit(0.5, "a", "", {"doc_id": "A", "section": "1"}), Hit(0.7, "b", "", {"doc_id": "B", "section": "2"}),
                Hit(0.6, "c", "", {"doc_id": "A", "section": "1"})]
        self.assertEqual(distinct_sections(hits), ["B §2", "A §1"])


class SystemsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Retriever(HashingEmbedder(), MemoryStore(), 40, 10)
        cls.r.sync(DOCS)

    def test_pipeline_masks_the_card_number(self):
        q01 = next(c for c in CASES if c["pii"])
        s = score_case(q01, run_pipeline(RagPipeline(self.r), q01["question"]))
        self.assertTrue(s["pii"])

    def test_agentic_masks_the_card_number_day14_fix(self):
        """The evaluation found that the agentic path sent the raw card number to the embedder
        and into the prompt. Fixed in AgenticRAG.run(); this test keeps it fixed."""
        q01 = next(c for c in CASES if c["pii"])
        run = run_agentic(AgenticRAG(self.r), q01["question"])
        self.assertTrue(score_case(q01, run)["pii"])
        self.assertIn("**** 1111", run.audit_text)

    def test_the_eval_script_writes_a_report(self):
        mod = load_script("run_eval")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval.md"
            with mock.patch.object(sys, "argv", ["run_eval.py", "--no-model", "--out", str(out)]):
                mod.main()
            text = out.read_text(encoding="utf-8")
        self.assertIn("| hashing + pipeline |", text)
        self.assertEqual(text.count("| q"), 10)                       # one row per question
        self.assertIn("Where the failures are", text)


class DeployTests(unittest.TestCase):
    def test_download_is_opt_in(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RAG_ALLOW_DOWNLOAD", None)
            self.assertFalse(allow_download())
        with mock.patch.dict(os.environ, {"RAG_ALLOW_DOWNLOAD": "1"}):
            self.assertTrue(allow_download())

    def test_demo_mode_switch(self):
        mod = load_script("app", ROOT / "app.py")
        with mock.patch.dict(os.environ, {"RAG_DEMO_MODE": "1"}):
            self.assertTrue(mod.demo_mode())
        with mock.patch.dict(os.environ, {"RAG_DEMO_MODE": "0"}):
            self.assertFalse(mod.demo_mode())
        self.assertIn("FICTIONAL", mod.DEMO_BANNER)

    def test_predeploy_check_passes_on_this_repo(self):
        results = load_script("predeploy_check").check_repo(ROOT)
        self.assertTrue(all(ok for _, ok, _ in results), [r for r in results if not r[1]])

    def test_predeploy_check_catches_real_data_and_secrets(self):
        mod = load_script("predeploy_check")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data" / "policies").mkdir(parents=True)
            (root / "data" / "policies" / "p.md").write_text("# P\nCard 4111 1111 1111 1111\n", encoding="utf-8")
            (root / "data" / "customers.csv").write_text("name,cnic\n", encoding="utf-8")
            (root / ".env").write_text("X=1\n", encoding="utf-8")
            (root / "requirements.txt").write_text("streamlit\nchromadb\n", encoding="utf-8")
            failed = {name for name, ok, _ in mod.check_repo(root) if not ok}
        self.assertEqual(failed, {"only sample policies under data/", "every policy is marked fictional",
                                  "no card-like numbers in the policies", "no secret files",
                                  "requirements.txt is the slim app list", "deploy files present"})


if __name__ == "__main__":
    unittest.main()
