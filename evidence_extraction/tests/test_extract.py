import json
import tempfile
import unittest
from pathlib import Path

from evidence_extraction.extract import ExtractionError, extract_records


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file)


def make_paper():
    return {
        "pmid": "111",
        "pmcid": "PMC111",
        "title": "Synthetic real-like paper",
        "publication_date": "2026",
        "passages": [
            {
                "passage_id": "PMC111:p1",
                "section": "results",
                "section_title": "Results",
                "kind": "paragraph",
                "text": "Propranolol decreased cAMP in HemSCs. Propranolol increased ERK activation in HemSCs.",
            },
            {
                "passage_id": "PMC111:p2",
                "section": "introduction",
                "section_title": "Introduction",
                "kind": "paragraph",
                "text": "Infantile hemangiomas are common vascular tumors.",
            },
        ],
    }


class FakeClient:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def extract_passage(self, passage_context):
        self.calls.append(passage_context)

        if self.error:
            raise self.error

        return self.responses.pop(0)


def model_response(records):
    return json.dumps({"records": records})


def valid_raw_record(**overrides):
    record = {
        "experiment": "cAMP assay in HemSCs treated with propranolol",
        "outcome_label": "supportive",
        "supporting_text": "Propranolol decreased cAMP in HemSCs.",
        "endpoint": "cAMP",
        "biological_model": "HemSCs",
        "intervention": "propranolol",
        "finding": "Propranolol decreased cAMP.",
        "conditions": {"treatment": "propranolol"},
    }
    record.update(overrides)
    return record


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.corpus_dir = Path(self.temp_dir.name) / "corpus"
        write_json(self.corpus_dir / "papers" / "PMID111.json", make_paper())

    def tearDown(self):
        self.temp_dir.cleanup()

    def run_extract(self, responses=None, error=None, **kwargs):
        return extract_records(
            self.corpus_dir,
            "test-model",
            FakeClient(responses=responses, error=error),
            generated_at="test-time",
            **kwargs,
        )

    def test_valid_record_with_exact_quote(self):
        candidates, report = self.run_extract(
            [model_response([valid_raw_record()])],
            max_passages=1,
        )
        record = candidates["records"][0]

        self.assertEqual(report["counts"]["candidates"], 1)
        self.assertEqual(report["counts"]["source_grounding_passed"], 1)
        self.assertEqual(candidates["prompt_version"], "passage_grounded_extraction_v2_contiguous_quote")
        self.assertEqual(report["prompt_version"], "passage_grounded_extraction_v2_contiguous_quote")
        self.assertIn("prompt_sha256", report)
        self.assertEqual(report["configuration"]["llm_request"]["temperature"], 0)
        self.assertEqual(record["supporting_text"], "Propranolol decreased cAMP in HemSCs.")
        self.assertEqual(record["intervention"], "propranolol")

    def test_no_experimental_finding_returns_empty_records(self):
        candidates, report = self.run_extract(
            [model_response([])],
            pmid_filter={"111"},
            passage_id_filter={"PMC111:p2"},
        )

        self.assertEqual(candidates["records"], [])
        self.assertEqual(report["counts"]["empty_extractions"], 1)
        self.assertEqual(report["counts"]["candidates"], 0)

    def test_fabricated_quote_is_saved_and_fails_grounding(self):
        candidates, report = self.run_extract(
            [model_response([valid_raw_record(supporting_text="This quote is not in the passage.")])],
            max_passages=1,
        )
        validation_record = report["validation_report"]["records"][0]

        self.assertEqual(len(candidates["records"]), 1)
        self.assertFalse(validation_record["source_grounding_passed"])
        self.assertEqual(validation_record["errors"][0]["code"], "QUOTE_NOT_FOUND")

    def test_malformed_model_json_produces_no_candidates(self):
        candidates, report = self.run_extract(["not json"], max_passages=1)

        self.assertEqual(candidates["records"], [])
        self.assertEqual(report["counts"]["malformed_responses"], 1)
        self.assertEqual(report["passages"][0]["error_code"], "MALFORMED_MODEL_JSON")

    def test_missing_required_scientific_fields_are_not_filled_in(self):
        candidates, report = self.run_extract(
            [model_response([{"outcome_label": "supportive", "supporting_text": "Propranolol decreased cAMP in HemSCs."}])],
            max_passages=1,
        )
        record = candidates["records"][0]
        validation_record = report["validation_report"]["records"][0]
        codes = [item["code"] for item in validation_record["errors"]]

        self.assertNotIn("experiment", record)
        self.assertIn("INVALID_FIELD_TYPE", codes)

    def test_missing_intervention_stays_missing(self):
        raw_record = valid_raw_record()
        del raw_record["intervention"]
        candidates, report = self.run_extract([model_response([raw_record])], max_passages=1)
        record = candidates["records"][0]

        self.assertNotIn("intervention", record)
        self.assertEqual(report["counts"]["source_grounding_passed"], 1)

    def test_multiple_findings_from_one_passage(self):
        candidates, report = self.run_extract(
            [model_response([
                valid_raw_record(),
                valid_raw_record(
                    experiment="ERK activation assay in HemSCs treated with propranolol",
                    supporting_text="Propranolol increased ERK activation in HemSCs.",
                    endpoint="ERK activation",
                    finding="Propranolol increased ERK activation.",
                ),
            ])],
            max_passages=1,
        )

        self.assertEqual(len(candidates["records"]), 2)
        self.assertEqual(report["counts"]["source_grounding_passed"], 2)
        self.assertTrue(candidates["records"][0]["record_id"].endswith("-01"))
        self.assertTrue(candidates["records"][1]["record_id"].endswith("-02"))

    def test_provenance_is_assigned_programmatically(self):
        raw = valid_raw_record(record_id="model-id", pmid="999", passage_id="fake", review_status="approved")
        candidates, _ = self.run_extract([model_response([raw])], max_passages=1)
        record = candidates["records"][0]

        self.assertNotEqual(record["record_id"], "model-id")
        self.assertEqual(record["pmid"], "111")
        self.assertEqual(record["pmcid"], "PMC111")
        self.assertEqual(record["passage_id"], "PMC111:p1")
        self.assertEqual(record["review_status"], "unreviewed")

    def test_api_failure_has_no_fallback_output(self):
        candidates, report = self.run_extract(error=ExtractionError("API_ERROR", "offline"), max_passages=1)

        self.assertEqual(candidates["records"], [])
        self.assertEqual(report["counts"]["api_errors"], 1)
        self.assertEqual(report["passages"][0]["error_code"], "API_ERROR")

    def test_human_review_remains_pending(self):
        candidates, report = self.run_extract([model_response([valid_raw_record()])], max_passages=1)
        record = candidates["records"][0]

        self.assertEqual(record["review_status"], "unreviewed")
        self.assertIn("pending human review", report["note"])


if __name__ == "__main__":
    unittest.main()
