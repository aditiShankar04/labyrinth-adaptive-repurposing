import copy
import json
import tempfile
import unittest
from pathlib import Path

from evidence_extraction.judge import JudgeError, review_records


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file)


def make_paper():
    return {
        "pmid": "111",
        "pmcid": "PMC111",
        "title": "Synthetic development paper",
        "passages": [
            {
                "passage_id": "PMC111:p1",
                "section": "results",
                "section_title": "Results",
                "kind": "paragraph",
                "text": "HemSCs treated with propranolol showed decreased cAMP after 30 minutes at 10 uM.",
            }
        ],
    }


def record(**overrides):
    item = {
        "record_id": "rec-1",
        "pmid": "111",
        "pmcid": "PMC111",
        "passage_id": "PMC111:p1",
        "experiment": "cAMP assay",
        "intervention": "propranolol",
        "biological_model": "HemSCs",
        "endpoint": "cAMP",
        "conditions": {"duration": "30 minutes", "concentration": "10 uM"},
        "finding": "Propranolol decreased cAMP.",
        "outcome_label": "supportive",
        "supporting_text": "HemSCs treated with propranolol showed decreased cAMP after 30 minutes at 10 uM.",
    }
    item.update(overrides)
    return item


def judgment(**overrides):
    fields = {
        "intervention": {"judgment": "supported_by_passage", "explanation": ""},
        "biological_model": {"judgment": "supported_by_passage", "explanation": ""},
        "endpoint": {"judgment": "supported_by_passage", "explanation": ""},
        "conditions": {"judgment": "supported_by_passage", "explanation": ""},
        "finding": {"judgment": "supported_by_passage", "explanation": ""},
        "outcome_label": {"judgment": "supported_by_passage", "explanation": ""},
    }
    for key, value in overrides.items():
        fields[key] = value
    return json.dumps({"field_judgments": fields})


class FakeJudgeClient:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def judge_record(self, context):
        self.calls.append(context)
        if self.error:
            raise self.error
        return self.responses.pop(0)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.corpus_dir = Path(self.temp_dir.name) / "corpus"
        write_json(self.corpus_dir / "papers" / "PMID111.json", make_paper())

    def tearDown(self):
        self.temp_dir.cleanup()

    def run_review(self, records, responses=None, error=None):
        return review_records({"records": records}, self.corpus_dir, "test-model", FakeJudgeClient(responses, error))

    def test_correctly_supported_record(self):
        report = self.run_review([record()], [judgment()])
        result = report["records"][0]

        self.assertEqual(result["status"], "no_issue_flagged")
        self.assertEqual(result["field_judgments"]["intervention"]["judgment"], "supported_by_passage")
        self.assertEqual(report["counts"]["no_issue_flagged"], 1)

    def test_wrong_intervention_despite_real_quote(self):
        report = self.run_review([
            record(intervention="isoprenaline")
        ], [judgment(intervention={"judgment": "unsupported_by_passage", "explanation": "The passage names propranolol, not isoprenaline."})])

        self.assertEqual(report["records"][0]["status"], "issues_flagged")
        self.assertIn("propranolol", report["records"][0]["field_judgments"]["intervention"]["explanation"])

    def test_unsupported_condition(self):
        report = self.run_review([
            record(conditions={"duration": "72 hours"})
        ], [judgment(conditions={"judgment": "unsupported_by_passage", "explanation": "The passage reports 30 minutes, not 72 hours."})])

        self.assertEqual(report["records"][0]["status"], "issues_flagged")

    def test_overstated_causal_or_clinical_conclusion(self):
        report = self.run_review([
            record(finding="Propranolol proves clinical efficacy in infantile hemangioma.")
        ], [judgment(finding={"judgment": "unsupported_by_passage", "explanation": "The passage reports cellular cAMP change, not clinical efficacy."})])

        self.assertEqual(report["records"][0]["status"], "issues_flagged")

    def test_ambiguous_outcome_label_without_hypothesis(self):
        report = self.run_review([
            record(outcome_label="supportive")
        ], [judgment(outcome_label={"judgment": "insufficient_context", "explanation": "No explicit hypothesis is supplied for the supportive label."})])

        self.assertEqual(report["records"][0]["status"], "insufficient_context")

    def test_failed_quote_grounding_skips_model_call(self):
        client = FakeJudgeClient([judgment()])
        report = review_records(
            {"records": [record(supporting_text="not in passage")]},
            self.corpus_dir,
            "test-model",
            client,
        )

        self.assertEqual(report["records"][0]["status"], "skipped_source_grounding_failed")
        self.assertEqual(client.calls, [])

    def test_missing_passage_skips_model_call(self):
        client = FakeJudgeClient([judgment()])
        report = review_records(
            {"records": [record(passage_id="PMC111:missing")]},
            self.corpus_dir,
            "test-model",
            client,
        )

        self.assertEqual(report["records"][0]["status"], "skipped_source_grounding_failed")
        self.assertEqual(client.calls, [])

    def test_api_error(self):
        report = self.run_review([record()], error=JudgeError("API_ERROR", "offline"))

        self.assertEqual(report["records"][0]["status"], "error")
        self.assertEqual(report["records"][0]["error_code"], "API_ERROR")

    def test_malformed_response(self):
        report = self.run_review([record()], ["not json"])

        self.assertEqual(report["records"][0]["status"], "error")
        self.assertEqual(report["records"][0]["error_code"], "MALFORMED_MODEL_JSON")

    def test_original_records_remain_unchanged(self):
        records = {"records": [record()]}
        before = copy.deepcopy(records)

        review_records(records, self.corpus_dir, "test-model", FakeJudgeClient([judgment()]))

        self.assertEqual(records, before)


if __name__ == "__main__":
    unittest.main()
