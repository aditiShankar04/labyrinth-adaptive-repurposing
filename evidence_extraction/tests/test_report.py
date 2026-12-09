import unittest

from evidence_extraction.report import ReportError, build_report


def record(record_id="rec-1", **overrides):
    item = {
        "record_id": record_id,
        "pmid": "111",
        "pmcid": "PMC111",
        "passage_id": "PMC111:p1",
        "intervention": "propranolol",
        "biological_model": "HemSCs",
        "experiment": "cAMP assay",
        "endpoint": "cAMP levels",
        "conditions": {"duration": "30 minutes"},
        "finding": "Propranolol decreased cAMP.",
        "outcome_label": "supportive",
        "supporting_text": "Propranolol decreased cAMP in HemSCs.",
    }
    item.update(overrides)
    return item


def validation(record_id="rec-1", passed=True, errors=None):
    return {
        "record_id": record_id,
        "source_grounding_passed": passed,
        "errors": errors or [],
    }


def judge(record_id="rec-1", status="no_issue_flagged", field_judgments=None, **overrides):
    item = {
        "record_id": record_id,
        "status": status,
        "field_judgments": field_judgments or {
            "intervention": {"judgment": "supported_by_passage", "explanation": ""}
        },
    }
    item.update(overrides)
    return item


class ReportTests(unittest.TestCase):
    def render(self, records, validations=None, judges=None):
        return build_report(
            {"records": records},
            {"records": validations or []},
            {"records": judges or []} if judges is not None else None,
            generated_at="test-time",
        )

    def test_source_grounded_record_with_no_judge_issue(self):
        md = self.render([record()], [validation()], [judge()])

        self.assertIn("Draft evidence report for scientist review", md)
        self.assertIn("Quote grounding and automated review do not establish scientific correctness", md)
        self.assertIn("Source grounding status: passed quote-grounding checks", md)
        self.assertIn("Automated interpretation review: no_issue_flagged", md)
        self.assertIn("intervention: supported_by_passage", md)
        self.assertIn("Propranolol decreased cAMP in HemSCs.", md)

    def test_genuine_quote_but_incorrect_intervention_flagged(self):
        md = self.render(
            [record(intervention="atenolol")],
            [validation()],
            [judge(field_judgments={
                "intervention": {
                    "judgment": "unsupported_by_passage",
                    "explanation": "The passage says propranolol, not atenolol."
                }
            }, status="issues_flagged")],
        )

        self.assertIn("Automated interpretation review: issues_flagged", md)
        self.assertIn("intervention: unsupported_by_passage — The passage says propranolol, not atenolol.", md)

    def test_insufficient_context_outcome_label(self):
        md = self.render(
            [record()],
            [validation()],
            [judge(field_judgments={
                "outcome_label": {
                    "judgment": "insufficient_context",
                    "explanation": "No explicit hypothesis is supplied."
                }
            }, status="insufficient_context")],
        )

        self.assertIn("Automated interpretation review: insufficient_context", md)
        self.assertIn("outcome_label: insufficient_context — No explicit hypothesis is supplied.", md)

    def test_failed_quote_grounding(self):
        md = self.render(
            [record()],
            [validation(passed=False, errors=[{"code": "QUOTE_NOT_FOUND", "message": "quote missing"}])],
            [],
        )

        self.assertIn("Source grounding status: failed quote-grounding checks", md)
        self.assertIn("Validation errors: QUOTE_NOT_FOUND: quote missing", md)

    def test_missing_judge_entry_is_not_evaluated(self):
        md = self.render([record()], [validation()], [])

        self.assertIn("Automated interpretation review: not evaluated", md)
        self.assertNotIn("Automated interpretation review: no_issue_flagged", md)

    def test_api_error_judge_entry(self):
        md = self.render(
            [record()],
            [validation()],
            [judge(status="error", field_judgments={}, error_code="API_ERROR", message="offline")],
        )

        self.assertIn("Automated interpretation review: error: API_ERROR - offline", md)
        self.assertIn("Judge error shown for review", md)

    def test_missing_validation_entry_is_not_evaluated(self):
        md = self.render([record()], [], [])

        self.assertIn("Source grounding status: not evaluated", md)
        self.assertIn("Validation errors: not evaluated", md)

    def test_duplicate_record_ids_error(self):
        with self.assertRaisesRegex(ReportError, "duplicate record_id"):
            self.render([record("dup"), record("dup")], [], [])

    def test_unknown_validation_or_judge_ids_error(self):
        with self.assertRaisesRegex(ReportError, "validation report contains unknown"):
            self.render([record("rec-1")], [validation("missing")], [])

        with self.assertRaisesRegex(ReportError, "judge report contains unknown"):
            self.render([record("rec-1")], [], [judge("missing")])


if __name__ == "__main__":
    unittest.main()
