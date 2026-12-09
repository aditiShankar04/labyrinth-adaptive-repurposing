import copy
import json
import tempfile
import unittest
from pathlib import Path

from evidence_extraction.validate import validate_records


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file)


def make_paper(pmid, passages):
    return {
        "pmid": pmid,
        "pmcid": None,
        "doi": None,
        "title": "Synthetic paper " + pmid,
        "journal": "Synthetic Journal",
        "publication_date": "2026",
        "publication_types": ["Journal Article"],
        "license": None,
        "full_text_available": False,
        "passages": passages,
    }


def make_record(**overrides):
    record = {
        "record_id": "rec-01",
        "pmid": "111",
        "passage_id": "PMID111:abstract1",
        "experiment": "Cell viability assay",
        "endpoint": "cell viability",
        "biological_model": "synthetic cells",
        "intervention": "treatment",
        "finding": "Treatment changed viability.",
        "conditions": {"dose": "reported in passage"},
        "publication_date": "2026",
        "outcome_label": "supportive",
        "supporting_text": "Treatment changed viability in synthetic cells.",
    }
    record.update(overrides)
    return record


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.corpus_dir = Path(self.temp_dir.name) / "corpus"
        write_json(self.corpus_dir / "papers" / "PMID111.json", make_paper("111", [
            {
                "passage_id": "PMID111:abstract1",
                "section": "abstract",
                "section_title": "RESULTS",
                "kind": "abstract",
                "text": "Treatment changed viability in synthetic cells.",
            },
            {
                "passage_id": "PMID111:abstract2",
                "section": "abstract",
                "section_title": "RESULTS",
                "kind": "abstract",
                "text": "Line one\n   Line two with irregular spacing.",
            },
        ]))
        write_json(self.corpus_dir / "papers" / "PMID222.json", make_paper("222", [
            {
                "passage_id": "PMID222:abstract1",
                "section": "abstract",
                "section_title": "RESULTS",
                "kind": "abstract",
                "text": "Different paper passage.",
            },
        ]))
        write_json(self.corpus_dir / "papers" / "PMID333.json", make_paper("333", [
            {
                "passage_id": "PMC333:p1",
                "section": "results",
                "section_title": "Figure 1",
                "kind": "figure_caption",
                "text": "Summary sentence. (A): Panel A reports cAMP levels. Intervening statistics are shown. (B): Panel B reports ERK activation at 30 minutes.",
            },
        ]))

    def tearDown(self):
        self.temp_dir.cleanup()

    def run_validation(self, records):
        return validate_records({"records": records}, self.corpus_dir, generated_at="test-time")

    def test_valid_record(self):
        report = self.run_validation([make_record()])
        result = report["records"][0]

        self.assertTrue(result["source_grounding_passed"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["intervention"], "treatment")
        self.assertEqual(report["counts"]["source_grounding_passed"], 1)

    def test_missing_paper(self):
        report = self.run_validation([make_record(pmid="999")])

        self.assertFalse(report["records"][0]["source_grounding_passed"])
        self.assertEqual(report["records"][0]["errors"][0]["code"], "MISSING_PAPER")

    def test_missing_passage(self):
        report = self.run_validation([make_record(passage_id="PMID111:missing")])

        codes = [item["code"] for item in report["records"][0]["errors"]]

        self.assertIn("MISSING_PASSAGE", codes)

    def test_passage_belonging_to_different_pmid(self):
        report = self.run_validation([make_record(passage_id="PMID222:abstract1")])
        errors = report["records"][0]["errors"]

        self.assertEqual(errors[0]["code"], "PASSAGE_PAPER_MISMATCH")
        self.assertIn("not PMID 111", errors[0]["message"])

    def test_quote_not_found(self):
        report = self.run_validation([make_record(supporting_text="This sentence is absent.")])
        codes = [item["code"] for item in report["records"][0]["errors"]]

        self.assertIn("QUOTE_NOT_FOUND", codes)

    def test_stitched_figure_caption_quote_fails(self):
        stitched_quote = "Summary sentence. (B): Panel B reports ERK activation at 30 minutes."
        report = self.run_validation([make_record(
            pmid="333",
            passage_id="PMC333:p1",
            supporting_text=stitched_quote,
        )])
        codes = [item["code"] for item in report["records"][0]["errors"]]

        self.assertIn("QUOTE_NOT_FOUND", codes)

    def test_contiguous_figure_caption_quote_passes(self):
        contiguous_quote = "Summary sentence. (A): Panel A reports cAMP levels. Intervening statistics are shown. (B): Panel B reports ERK activation at 30 minutes."
        report = self.run_validation([make_record(
            pmid="333",
            passage_id="PMC333:p1",
            supporting_text=contiguous_quote,
        )])

        self.assertTrue(report["records"][0]["source_grounding_passed"])

    def test_whitespace_normalized_quote_match(self):
        report = self.run_validation([make_record(
            passage_id="PMID111:abstract2",
            supporting_text="Line one Line two with irregular spacing.",
        )])

        self.assertTrue(report["records"][0]["source_grounding_passed"])

    def test_invalid_outcome_label(self):
        report = self.run_validation([make_record(outcome_label="positive")])
        codes = [item["code"] for item in report["records"][0]["errors"]]

        self.assertIn("INVALID_OUTCOME_LABEL", codes)

    def test_duplicate_record_id(self):
        report = self.run_validation([
            make_record(record_id="dup-01"),
            make_record(record_id="dup-01", passage_id="PMID111:abstract2", supporting_text="Line one Line two"),
        ])
        codes_by_record = [[item["code"] for item in result["errors"]] for result in report["records"]]

        self.assertIn("DUPLICATE_RECORD_ID", codes_by_record[0])
        self.assertIn("DUPLICATE_RECORD_ID", codes_by_record[1])

    def test_missing_optional_scientific_fields_warns_but_passes(self):
        record = make_record()
        for field in ["endpoint", "biological_model", "intervention", "finding", "conditions", "publication_date"]:
            del record[field]

        report = self.run_validation([record])
        result = report["records"][0]

        self.assertTrue(result["source_grounding_passed"])
        self.assertEqual(len(result["warnings"]), 5)
        self.assertTrue(all(item["code"] == "MISSING_OPTIONAL_FIELD" for item in result["warnings"]))
        self.assertNotIn("intervention", result)

    def test_inputs_remain_unchanged(self):
        records_document = {"records": [make_record()]}
        before = copy.deepcopy(records_document)

        validate_records(records_document, self.corpus_dir, generated_at="test-time")

        self.assertEqual(records_document, before)


if __name__ == "__main__":
    unittest.main()
