import json
import tempfile
import unittest
from pathlib import Path

from evidence_extraction.streamlit_demo import (
    DemoConfig,
    build_passage_query,
    build_pubmed_query,
    combine_run_outputs,
    extraction_coverage,
    load_saved_development_run,
    make_selected_corpus,
    presentation_cards,
    presentation_overview,
    prepare_recovery_run,
    readable_conditions,
    readable_validation_messages,
    readable_warning_summary,
    run_demo_pipeline,
    write_json,
)


class FakeNcbiClient:
    request_count = 0

    def search_pubmed(self, query, max_results):
        return {"count": 1, "pmids": ["111"]}

    def fetch_pubmed_xml(self, pmids):
        return """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article><Journal><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue><Title>J</Title></Journal><ArticleTitle>Drug disease paper</ArticleTitle><Abstract><AbstractText Label="RESULTS">Drug reduced lesion size in disease.</AbstractText></Abstract><PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList></Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="pmc">PMC111</ArticleId></ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>"""

    def fetch_pmc_xml(self, pmcid):
        return """<pmc-articleset><article><body><sec><title>Results</title><p>Drug reduced lesion size in disease.</p></sec></body></article></pmc-articleset>"""


class FakeExtractClient:
    def extract_passage(self, context):
        return json.dumps({
            "records": [
                {
                    "experiment": "assay",
                    "outcome_label": "supportive",
                    "supporting_text": context["text"],
                    "endpoint": "lesion size",
                    "biological_model": "disease",
                    "intervention": "Drug",
                    "finding": "Drug reduced lesion size in disease.",
                }
            ]
        })


def fake_extract_factory(api_key, model):
    return FakeExtractClient()


class StreamlitDemoHelperTests(unittest.TestCase):
    def test_query_builders(self):
        self.assertEqual(build_pubmed_query("drug", "disease"), "(drug) AND (disease)")
        self.assertNotIn("question", build_pubmed_query("drug", "disease"))
        self.assertEqual(build_passage_query("drug", "disease", "question"), "drug disease question")

    def test_pubmed_topic_keywords_are_optional(self):
        self.assertEqual(build_pubmed_query("drug", "disease", topic_keywords=""), "(drug) AND (disease)")
        self.assertEqual(build_pubmed_query("drug", "disease", topic_keywords="cAMP OR MAPK"), "(drug) AND (disease) AND (cAMP OR MAPK)")
        self.assertNotIn("natural language question", build_pubmed_query("drug", "disease", topic_keywords="cAMP"))
        self.assertIn("natural language question", build_passage_query("drug", "disease", "natural language question"))

    def test_pubmed_pmc_filter_is_optional(self):
        self.assertNotIn('"pubmed pmc"[sb]', build_pubmed_query("drug", "disease"))
        self.assertEqual(build_pubmed_query("drug", "disease", require_full_text=True), '(drug) AND (disease) AND ("pubmed pmc"[sb])')
        self.assertEqual(
            build_pubmed_query("drug", "disease", topic_keywords="cAMP", require_full_text=True),
            '(drug) AND (disease) AND (cAMP) AND ("pubmed pmc"[sb])',
        )

    def test_make_selected_corpus_keeps_only_selected_passages(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus = Path(temp_dir) / "corpus"
            paper_path = corpus / "papers" / "PMID111.json"
            paper_path.parent.mkdir(parents=True)
            paper_path.write_text(json.dumps({
                "pmid": "111",
                "pmcid": "PMC111",
                "title": "Paper",
                "passages": [
                    {"passage_id": "PMC111:p1", "section": "results", "section_title": "Results", "kind": "paragraph", "text": "keep me"},
                    {"passage_id": "PMC111:p2", "section": "results", "section_title": "Results", "kind": "paragraph", "text": "drop me"},
                ],
            }))
            out = Path(temp_dir) / "selected"
            manifest = make_selected_corpus(corpus, [{"pmid": "111", "passage_id": "PMC111:p1", "text": "keep me"}], out)
            selected = json.loads((out / "papers" / "PMID111.json").read_text())

            self.assertEqual(manifest["passage_count"], 1)
            self.assertEqual([p["passage_id"] for p in selected["passages"]], ["PMC111:p1"])

    def test_pipeline_runs_with_mocked_clients(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = DemoConfig(drug="Drug", disease="disease", question="lesion size", max_papers=1, max_passages=1)
            old_key = __import__("os").environ.get("GROQ_API_KEY")
            __import__("os").environ["GROQ_API_KEY"] = "test-key"
            try:
                result = run_demo_pipeline(
                    config,
                    Path(temp_dir) / "run",
                    ncbi_client=FakeNcbiClient(),
                    groq_client_factory=fake_extract_factory,
                )
            finally:
                if old_key is None:
                    __import__("os").environ.pop("GROQ_API_KEY", None)
                else:
                    __import__("os").environ["GROQ_API_KEY"] = old_key

            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["counts"]["candidate_records"], 1)
            self.assertTrue(result["markdown_report"].exists())

    def test_extraction_coverage_distinguishes_empty_and_failure(self):
        coverage = extraction_coverage({"passages": [
            {"pmid": "1", "passage_id": "p1", "status": "ok", "candidate_count": 0},
            {"pmid": "2", "passage_id": "p2", "status": "error", "candidate_count": 0, "error_code": "API_ERROR", "message": "429"},
        ]})

        self.assertTrue(coverage["partial"])
        self.assertEqual(coverage["successfully_processed_passages"], 1)
        self.assertEqual(coverage["successful_empty_extractions"], 1)
        self.assertEqual(coverage["failed_passages"], 1)

    def test_prepare_recovery_run_uses_only_failed_passages(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run = Path(temp_dir) / "run"
            write_json(run / "run_config.json", {"model": "qwen/qwen3.8-27b"})
            write_json(run / "extraction_report.json", {"passages": [
                {"pmid": "111", "passage_id": "PMC111:p1", "status": "ok", "candidate_count": 1},
                {"pmid": "111", "passage_id": "PMC111:p2", "status": "error", "candidate_count": 0, "error_code": "API_ERROR", "message": "429"},
            ]})
            write_json(run / "selected_corpus" / "papers" / "PMID111.json", {
                "pmid": "111",
                "pmcid": "PMC111",
                "title": "Paper",
                "passages": [
                    {"passage_id": "PMC111:p1", "section": "results", "section_title": "Results", "kind": "paragraph", "text": "success"},
                    {"passage_id": "PMC111:p2", "section": "results", "section_title": "Results", "kind": "paragraph", "text": "failed"},
                ],
            })

            recovery = prepare_recovery_run(run, base_dir=Path(temp_dir))
            recovered_paper = json.loads((recovery["recovery_dir"] / "selected_corpus_failed" / "papers" / "PMID111.json").read_text())

            self.assertEqual(recovery["status"], "prepared")
            self.assertEqual([p["passage_id"] for p in recovered_paper["passages"]], ["PMC111:p2"])

    def test_combine_run_outputs_uses_original_success_and_recovery_success(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            original = root / "original"
            recovery = root / "recovery"
            combined = root / "combined"
            write_json(original / "extraction_report.json", {"passages": [
                {"pmid": "111", "passage_id": "PMC111:p1", "status": "ok", "candidate_count": 0},
                {"pmid": "111", "passage_id": "PMC111:p2", "status": "error", "candidate_count": 0, "error_code": "API_ERROR", "message": "429"},
            ]})
            write_json(original / "candidate_records.json", {"model": "m", "prompt_version": "p", "prompt_sha256": "h", "records": []})
            write_json(original / "selected_corpus" / "papers" / "PMID111.json", {
                "pmid": "111",
                "pmcid": "PMC111",
                "title": "Paper",
                "passages": [
                    {"passage_id": "PMC111:p1", "section": "results", "section_title": "Results", "kind": "paragraph", "text": "empty"},
                    {"passage_id": "PMC111:p2", "section": "results", "section_title": "Results", "kind": "paragraph", "text": "recovered finding"},
                ],
            })
            write_json(recovery / "recovery_extraction_report.json", {"passages": [
                {"pmid": "111", "passage_id": "PMC111:p2", "status": "ok", "candidate_count": 1},
            ]})
            write_json(recovery / "recovery_candidate_records.json", {"records": [{
                "record_id": "r1",
                "pmid": "111",
                "passage_id": "PMC111:p2",
                "experiment": "exp",
                "outcome_label": "supportive",
                "supporting_text": "recovered finding",
            }]})

            result = combine_run_outputs(original, recovery, combined)
            provenance = json.loads((combined / "combined_passage_provenance.json").read_text())
            records = json.loads((combined / "combined_candidate_records.json").read_text())

            self.assertEqual(result["records"], 1)
            self.assertEqual(len(provenance["passages"]), 2)
            self.assertEqual(records["records"][0]["record_id"], "r1")

    def test_load_saved_development_run_reads_report_and_original_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            original = root / "original"
            saved = root / "saved"
            write_json(original / "run_config.json", {"research_question": "saved question", "drug": "drug"})
            write_json(saved / "combined_passage_provenance.json", {
                "inputs": {"original_run": str(original)},
                "coverage": {"selected_successful_passages": 1, "candidate_records": 1, "duplicate_record_ids": []},
                "passages": [{"source_run": "original"}],
            })
            (saved / "combined_draft_evidence_report.md").parent.mkdir(parents=True, exist_ok=True)
            (saved / "combined_draft_evidence_report.md").write_text("# Saved report\n", encoding="utf-8")
            write_json(saved / "combined_candidate_records.json", {"records": [{"record_id": "r1"}]})
            write_json(saved / "combined_validation_report.json", {"counts": {"records": 1}, "records": []})

            loaded = load_saved_development_run(saved)

            self.assertEqual(loaded["run_config"]["research_question"], "saved question")
            self.assertIn("Saved report", loaded["report_text"])
            self.assertEqual(loaded["candidate_count"], 1)

    def test_presentation_overview_derives_counts_from_records_and_validation(self):
        records = {"records": [
            {"record_id": "r1", "pmid": "111"},
            {"record_id": "r2", "pmid": "222"},
            {"record_id": "r3", "pmid": "222"},
        ]}
        validation = {"records": [
            {"record_id": "r1", "source_grounding_passed": True},
            {"record_id": "r2", "source_grounding_passed": False},
        ]}

        overview = presentation_overview(records, validation)

        self.assertEqual(overview["candidate_findings"], 3)
        self.assertEqual(overview["source_papers_represented"], 2)
        self.assertEqual(overview["quote_checks"], {"passed": 1, "failed": 1, "not_evaluated": 1})

    def test_presentation_cards_preserve_records_and_mark_missing_review_not_evaluated(self):
        quote = "Exact supporting quote with *markdown-like* characters."
        records = {"records": [{
            "record_id": "r1",
            "pmid": "111",
            "intervention": "Rapamycin",
            "supporting_text": quote,
        }]}

        cards = presentation_cards(records)

        self.assertEqual(cards[0]["record"]["intervention"], "Rapamycin")
        self.assertEqual(cards[0]["record"]["supporting_text"], quote)
        self.assertEqual(cards[0]["validation"]["status"], "Not evaluated")
        self.assertEqual(cards[0]["judge"]["status"], "Not evaluated")

    def test_presentation_cards_keep_failed_grounding_and_judge_errors_visible(self):
        records = {"records": [{"record_id": "r1", "pmid": "111", "supporting_text": "q"}]}
        validation = {"records": [{
            "record_id": "r1",
            "source_grounding_passed": False,
            "errors": [{"code": "QUOTE_NOT_FOUND", "message": "missing quote"}],
            "warnings": [{"code": "MISSING_OPTIONAL_FIELD", "message": "endpoint is not reported"}],
        }]}
        judge = {"records": [{
            "record_id": "r1",
            "status": "error",
            "error_code": "API_ERROR",
            "message": "rate limited",
            "field_judgments": {},
        }]}

        card = presentation_cards(records, validation, judge)[0]

        self.assertEqual(card["validation"]["status"], "Failed")
        self.assertEqual(card["validation"]["errors"][0]["code"], "QUOTE_NOT_FOUND")
        self.assertEqual(card["judge"]["status"], "Error: API_ERROR")
        self.assertIn("rate limited", card["judge"]["issues"])

    def test_presentation_cards_surface_judge_field_issues(self):
        records = {"records": [{"record_id": "r1", "pmid": "111"}]}
        judge = {"records": [{
            "record_id": "r1",
            "status": "issues_flagged",
            "field_judgments": {
                "intervention": {"judgment": "unsupported_by_passage", "explanation": "not in quote"},
            },
        }]}

        card = presentation_cards(records, judge_document=judge)[0]

        self.assertEqual(card["judge"]["status"], "issues_flagged")
        self.assertEqual(card["judge"]["issues"], ["intervention: unsupported_by_passage — not in quote"])

    def test_readable_conditions_handles_empty_and_values(self):
        self.assertEqual(readable_conditions({}), [])
        self.assertEqual(readable_conditions(None), [])
        self.assertEqual(readable_conditions({"follow_up_time": "3 months"}), [("follow up time", "3 months")])

    def test_readable_validation_messages_and_warning_summary(self):
        self.assertEqual(readable_validation_messages([], "No quote-validation errors."), ["No quote-validation errors."])
        self.assertEqual(
            readable_validation_messages([{"code": "QUOTE_NOT_FOUND", "message": "missing quote"}], "none"),
            ["QUOTE_NOT_FOUND: missing quote"],
        )
        summary = readable_warning_summary({"records": [
            {"warnings": [{"code": "MISSING_OPTIONAL_FIELD", "message": "publication_date is not reported"}]},
            {"warnings": [{"code": "MISSING_OPTIONAL_FIELD", "message": "publication_date is not reported"}]},
        ]})

        self.assertEqual(summary, ["Publication date is missing from 2 extracted records."])


if __name__ == "__main__":
    unittest.main()
