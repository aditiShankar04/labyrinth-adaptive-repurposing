import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evidence_extraction.passage_retrieve import PassageRetrievalError, retrieve_passages


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file)


def make_paper(pmid, pmcid, title, passages):
    return {
        "pmid": pmid,
        "pmcid": pmcid,
        "title": title,
        "publication_date": "2026-Jan",
        "passages": passages,
    }


class PassageRetrieveTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.corpus_dir = Path(self.temp_dir.name) / "corpus"
        write_json(self.corpus_dir / "papers" / "PMID111.json", make_paper("111", "PMC111", "Paper 111", [
            {
                "passage_id": "PMC111:p1",
                "section": "results",
                "section_title": "Results",
                "kind": "paragraph",
                "text": "Propranolol decreased cAMP in HemSCs.",
            },
            {
                "passage_id": "PMC111:p2",
                "section": "methods",
                "section_title": "Methods",
                "kind": "paragraph",
                "text": "HemSCs were cultured for a cAMP assay.",
            },
        ]))
        write_json(self.corpus_dir / "papers" / "PMID222.json", make_paper("222", "PMC222", "Paper 222", [
            {
                "passage_id": "PMC222:p1",
                "section": "results",
                "section_title": "Results",
                "kind": "paragraph",
                "text": "Isoprenaline increased cAMP in HemSCs before propranolol treatment.",
            },
            {
                "passage_id": "PMC222:p2",
                "section": "abstract",
                "section_title": "ABSTRACT",
                "kind": "abstract",
                "text": "Background about vascular tumors.",
            },
        ]))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_corpus_loading_and_provenance_text_preservation(self):
        result = retrieve_passages(self.corpus_dir, "propranolol decreased", top_k=1)
        passage = result["results"][0]

        self.assertEqual(passage["pmid"], "111")
        self.assertEqual(passage["pmcid"], "PMC111")
        self.assertEqual(passage["title"], "Paper 111")
        self.assertEqual(passage["publication_date"], "2026-Jan")
        self.assertEqual(passage["passage_id"], "PMC111:p1")
        self.assertEqual(passage["section"], "results")
        self.assertEqual(passage["section_title"], "Results")
        self.assertEqual(passage["kind"], "paragraph")
        self.assertEqual(passage["text"], "Propranolol decreased cAMP in HemSCs.")

    def test_higher_query_term_coverage_ranks_above_lower_coverage(self):
        result = retrieve_passages(self.corpus_dir, "propranolol decreased camp", top_k=3)

        self.assertEqual(result["results"][0]["passage_id"], "PMC111:p1")
        self.assertEqual(result["results"][0]["score"], 1.0)
        self.assertLess(result["results"][1]["score"], result["results"][0]["score"])

    def test_exact_mode_remains_default_baseline(self):
        result = retrieve_passages(self.corpus_dir, "HemSC", top_k=4)

        self.assertEqual(result["normalization"], "exact")
        self.assertEqual(result["query_terms"], ["hemsc"])
        self.assertEqual([passage["passage_id"] for passage in result["results"]], [])

    def test_biomedical_normalization_matches_hemsc_plural(self):
        result = retrieve_passages(self.corpus_dir, "HemSC", top_k=4, normalization="biomedical")

        self.assertEqual(result["normalization"], "biomedical")
        self.assertEqual(result["query_terms"], ["hemsc"])
        self.assertEqual([passage["passage_id"] for passage in result["results"]], [
            "PMC111:p1",
            "PMC111:p2",
            "PMC222:p1",
        ])
        self.assertTrue(all(passage["matched_terms"] == ["hemsc"] for passage in result["results"]))

    def test_biomedical_normalization_does_not_strip_trailing_s_generally(self):
        result = retrieve_passages(self.corpus_dir, "tumor", top_k=4, normalization="biomedical")

        self.assertEqual(result["results"], [])

    def test_normalization_preserves_original_source_text(self):
        result = retrieve_passages(self.corpus_dir, "HemSC", top_k=1, normalization="biomedical")

        self.assertEqual(result["results"][0]["text"], "Propranolol decreased cAMP in HemSCs.")

    def test_repeated_terms_do_not_inflate_unique_term_coverage(self):
        result = retrieve_passages(self.corpus_dir, "propranolol propranolol camp", top_k=1)

        self.assertEqual(result["query_terms"], ["camp", "propranolol"])
        self.assertEqual(result["results"][0]["score"], 1.0)

    def test_pmid_filter(self):
        result = retrieve_passages(self.corpus_dir, "camp", pmid_filter={"222"})

        self.assertTrue(result["results"])
        self.assertTrue(all(passage["pmid"] == "222" for passage in result["results"]))
        self.assertEqual(result["filters"]["pmid"], ["222"])

    def test_section_filter_matches_saved_section(self):
        result = retrieve_passages(self.corpus_dir, "camp", section_filter={"methods"})

        self.assertEqual([passage["passage_id"] for passage in result["results"]], ["PMC111:p2"])
        self.assertEqual(result["filters"]["section"], ["methods"])

    def test_deterministic_ties_by_pmid_and_passage_id(self):
        result = retrieve_passages(self.corpus_dir, "camp", top_k=4)
        ids = [(passage["pmid"], passage["passage_id"]) for passage in result["results"]]

        self.assertEqual(ids, sorted(ids))

    def test_empty_or_stopword_only_query_errors(self):
        with self.assertRaisesRegex(PassageRetrievalError, "non-stopword"):
            retrieve_passages(self.corpus_dir, "the and of")

    def test_no_match_query_returns_empty_results(self):
        result = retrieve_passages(self.corpus_dir, "xylophone", top_k=10)

        self.assertEqual(result["results"], [])
        self.assertEqual(result["result_count"], 0)
        self.assertEqual(result["passages_searched"], 4)

    def test_invalid_top_k_errors(self):
        with self.assertRaisesRegex(PassageRetrievalError, "top-k"):
            retrieve_passages(self.corpus_dir, "camp", top_k=0)

    def test_missing_corpus_errors(self):
        with self.assertRaisesRegex(PassageRetrievalError, "does not exist"):
            retrieve_passages(Path(self.temp_dir.name) / "missing", "camp")

    def test_malformed_paper_json_errors(self):
        bad_corpus = Path(self.temp_dir.name) / "bad_corpus"
        bad_path = bad_corpus / "papers" / "PMID999.json"
        bad_path.parent.mkdir(parents=True, exist_ok=True)
        with open(bad_path, "w", encoding="utf-8") as file:
            file.write("not json")

        with self.assertRaisesRegex(PassageRetrievalError, "malformed paper JSON"):
            retrieve_passages(bad_corpus, "camp")

    def test_cli_output_and_metadata(self):
        out_path = Path(self.temp_dir.name) / "selected_passages.json"
        completed = subprocess.run(
            [
                sys.executable,
                "evidence_extraction/passage_retrieve.py",
                "--corpus",
                str(self.corpus_dir),
                "--query",
                "propranolol camp",
                "--top-k",
                "2",
                "--out",
                str(out_path),
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
        )
        output = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertIn("searched", completed.stdout)
        self.assertEqual(output["query"], "propranolol camp")
        self.assertEqual(output["scoring_method"], "unique_non_stopword_query_term_coverage_v1")
        self.assertEqual(output["ranking_mode"], "lexical")
        self.assertEqual(output["normalization"], "exact")
        self.assertEqual(output["top_k"], 2)
        self.assertEqual(output["result_count"], 2)
        self.assertEqual(len(output["results"]), 2)
        self.assertIn("local corpus", output["corpus_note"])
        self.assertIn("not probabilities", output["score_note"])

    def test_cli_biomedical_normalization_metadata(self):
        out_path = Path(self.temp_dir.name) / "selected_passages_biomedical.json"
        subprocess.run(
            [
                sys.executable,
                "evidence_extraction/passage_retrieve.py",
                "--corpus",
                str(self.corpus_dir),
                "--query",
                "HemSC",
                "--normalization",
                "biomedical",
                "--top-k",
                "1",
                "--out",
                str(out_path),
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
        )
        output = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertEqual(output["normalization"], "biomedical")
        self.assertIn("does not generally strip", output["normalization_note"])


if __name__ == "__main__":
    unittest.main()
